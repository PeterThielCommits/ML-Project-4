#include "engine.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace l3mm {

Engine::Engine(std::vector<Event> events, Integer latency_ns, Integer quote_size,
               Integer inventory_limit, double maker_fee, std::size_t start_index)
    : events_(std::move(events)),
      latency_ns_(latency_ns),
      quote_size_(quote_size),
      inventory_limit_(inventory_limit),
      maker_fee_(maker_fee) {
    if (events_.empty()) {
        throw std::invalid_argument("event tape is empty");
    }
    if (latency_ns_ < 0 || quote_size_ <= 0 || inventory_limit_ <= 0 ||
        inventory_limit_ > std::numeric_limits<Integer>::max() / 2 ||
        !std::isfinite(maker_fee_)) {
        throw std::invalid_argument("invalid latency, quote size, position limit or maker fee");
    }

    Integer previous = 0;
    for (const auto& event : events_) {
        if (event.timestamp < previous) {
            throw std::invalid_argument("timestamps must be nonnegative and nondecreasing");
        }
        previous = event.timestamp;
    }
    reset(start_index);
}

void Engine::reset(std::size_t start_index) {
    const std::scoped_lock lock(mutex_);
    if (start_index > events_.size()) {
        throw std::invalid_argument("start index exceeds the event tape");
    }
    for (auto& levels : levels_) {
        levels.clear();
    }
    orders_.clear();
    quotes_ = {};
    requests_.clear();
    last_submission_ = 0;
    state_ = {};
    replay_to(start_index);
}

void Engine::advance_to(std::size_t target) {
    const std::scoped_lock lock(mutex_);
    if (target < state_.index || target > events_.size()) {
        throw std::invalid_argument("target index is outside the forward replay range");
    }
    replay_to(target);
}

void Engine::replay_to(std::size_t target) {
    while (state_.index < target) {
        const auto& event = events_[state_.index];
        drain_arrivals(event.timestamp, false);
        apply(event);
        state_.timestamp = event.timestamp;
        ++state_.index;
    }
    drain_after_tie();
}

void Engine::quote(std::optional<Integer> bid, std::optional<Integer> ask,
                   std::optional<Integer> submitted_at) {
    if ((bid && *bid <= 0) || (ask && *ask <= 0) || (bid && ask && *bid >= *ask)) {
        throw std::invalid_argument("quote prices must be positive with bid below ask");
    }
    const std::scoped_lock lock(mutex_);
    const auto time = submitted_at.value_or(state_.timestamp);
    if (time < state_.timestamp || time < last_submission_ ||
        (state_.index < events_.size() && time > events_[state_.index].timestamp)) {
        throw std::invalid_argument("submission timestamp is outside the current replay interval");
    }
    if (latency_ns_ > std::numeric_limits<Integer>::max() - time) {
        throw std::invalid_argument("quote arrival exceeds the clock range");
    }
    requests_.push_back({time + latency_ns_, bid, ask});
    last_submission_ = time;
    drain_after_tie();
}

State Engine::state() const {
    const std::scoped_lock lock(mutex_);
    auto snapshot = state_;
    snapshot.bid = touch(Side::bid);
    snapshot.ask = touch(Side::ask);
    snapshot.bid_size = level_size(Side::bid, snapshot.bid);
    snapshot.ask_size = level_size(Side::ask, snapshot.ask);
    if (const auto& bid = quotes_[side_index(Side::bid)]) {
        snapshot.active_bid = bid->price;
        snapshot.active_bid_size = bid->remaining;
        snapshot.bid_queue = bid->ahead;
    }
    if (const auto& ask = quotes_[side_index(Side::ask)]) {
        snapshot.active_ask = ask->price;
        snapshot.active_ask_size = ask->remaining;
        snapshot.ask_queue = ask->ahead;
    }
    return snapshot;
}

std::optional<double> Engine::liquidation_value() const {
    const std::scoped_lock lock(mutex_);
    Integer remaining = state_.inventory;
    if (remaining == 0) {
        return 0.0;
    }

    const auto proceeds = [](auto begin, auto end, Integer quantity) -> std::optional<double> {
        double value = 0.0;
        for (auto level = begin; level != end && quantity > 0; ++level) {
            const auto traded = std::min(quantity, level->second);
            value += static_cast<double>(traded) * static_cast<double>(level->first);
            quantity -= traded;
        }
        if (quantity > 0) {
            return std::nullopt;
        }
        return value;
    };

    if (remaining > 0) {
        const auto& bids = levels_[side_index(Side::bid)];
        return proceeds(bids.rbegin(), bids.rend(), remaining);
    }
    const auto& asks = levels_[side_index(Side::ask)];
    const auto cost = proceeds(asks.begin(), asks.end(), -remaining);
    if (cost) {
        return -*cost;
    }
    return std::nullopt;
}

void Engine::apply(const Event& event) {
    if (event.kind == Kind::add) {
        validate_add(event.order_id, event.side, event.price, event.quantity);
        add(event.order_id, event.side, event.price, event.quantity);
        return;
    }

    auto order = orders_.find(event.order_id);
    if (order == orders_.end()) {
        bad_event("unknown live order reference");
    }
    switch (event.kind) {
    case Kind::cancel:
    case Kind::execute:
        if (event.quantity <= 0 || event.quantity > order->second.quantity) {
            bad_event("event quantity exceeds its live order or is nonpositive");
        }
        if (event.kind == Kind::execute) {
            infer_fill(order->second, event.quantity);
        }
        reduce(order, event.quantity);
        break;
    case Kind::erase:
        reduce(order, order->second.quantity);
        break;
    case Kind::replace: {
        const auto old = order->second;
        const auto removed_at_price = old.price == event.price ? old.quantity : 0;
        validate_add(event.replacement_id, old.side, event.price, event.quantity, removed_at_price);
        reduce(order, old.quantity);
        add(event.replacement_id, old.side, event.price, event.quantity);
        break;
    }
    default:
        bad_event("unknown event kind");
    }
}

void Engine::validate_add(Integer id, Side side, Integer price, Integer quantity,
                          Integer removed_at_price) const {
    if (id <= 0 || price <= 0 || quantity <= 0 || (side != Side::bid && side != Side::ask)) {
        bad_event("add or replace has an invalid reference, side, price or quantity");
    }
    if (orders_.contains(id)) {
        bad_event("duplicate live order reference");
    }
    const auto existing_size = level_size(side, price) - removed_at_price;
    if (quantity > std::numeric_limits<Integer>::max() - existing_size) {
        bad_event("price level is too large");
    }
}

void Engine::add(Integer id, Side side, Integer price, Integer quantity) {
    orders_.emplace(id, Order{side, price, quantity, state_.index});
    levels_[side_index(side)][price] += quantity;
}

void Engine::reduce(Orders::iterator entry, Integer quantity) {
    auto& order = entry->second;
    auto& book = levels_[side_index(order.side)];
    const auto level = book.find(order.price);
    auto& quote = quotes_[side_index(order.side)];
    if (quote && quote->price == order.price && order.priority < quote->priority) {
        quote->ahead -= quantity;
    }
    level->second -= quantity;
    if (level->second == 0) {
        book.erase(level);
    }
    order.quantity -= quantity;
    if (order.quantity == 0) {
        orders_.erase(entry);
    }
}

void Engine::infer_fill(const Order& order, Integer quantity) {
    auto& quote = quotes_[side_index(order.side)];
    if (!quote || quote->ahead != 0 || order.price != touch(order.side)) {
        return;
    }
    const bool better_price = order.side == Side::bid ? quote->price > order.price
                                                     : quote->price < order.price;
    const bool ahead_in_queue = quote->price == order.price && quote->priority <= order.priority;
    if (!better_price && !ahead_in_queue) {
        return;
    }

    const Integer filled = std::min({quote->remaining, quantity, capacity(order.side)});
    if (filled == 0) {
        return;
    }
    const Integer position_change = order.side == Side::bid ? filled : -filled;
    const auto volume = static_cast<std::uint64_t>(filled);
    const double fee = maker_fee_ * static_cast<double>(filled);
    const double fees = state_.fees + fee;
    const double notional = static_cast<double>(position_change) * static_cast<double>(quote->price);
    const double cash = state_.cash - notional - fee;
    if (volume > std::numeric_limits<std::uint64_t>::max() - state_.volume ||
        !std::isfinite(cash) || !std::isfinite(fees)) {
        bad_event("fill exceeds the accounting range");
    }

    state_.cash = cash;
    state_.fees = fees;
    state_.volume += volume;
    ++state_.fills;
    state_.inventory += position_change;
    quote->remaining -= filled;
    if (quote->remaining == 0 || capacity(order.side) == 0) {
        quote.reset();
    }
}

void Engine::drain_arrivals(Integer time, bool inclusive) {
    while (!requests_.empty()) {
        const auto& next = requests_.front();
        if (next.arrival > time || (next.arrival == time && !inclusive)) {
            break;
        }
        activate(next);
        requests_.pop_front();
    }
}

void Engine::drain_after_tie() {
    if (state_.index == events_.size() || events_[state_.index].timestamp > state_.timestamp) {
        drain_arrivals(state_.timestamp, true);
    }
}

void Engine::activate(const Request& request) {
    // Remove changed orders before posting either side of the new quote.
    const std::array wanted{request.bid, request.ask};
    for (std::size_t index = 0; index < wanted.size(); ++index) {
        auto& quote = quotes_[index];
        if (quote && wanted[index] != quote->price) {
            quote.reset();
        }
    }
    if (request.bid && !quotes_[side_index(Side::bid)]) {
        post(Side::bid, *request.bid);
    }
    if (request.ask && !quotes_[side_index(Side::ask)]) {
        post(Side::ask, *request.ask);
    }
}

void Engine::post(Side side, Integer price) {
    const bool is_bid = side == Side::bid;
    const auto opposite = touch(is_bid ? Side::ask : Side::bid);
    const bool marketable = opposite != 0 && (is_bid ? price >= opposite : price <= opposite);
    if (marketable || capacity(side) == 0) {
        ++state_.rejected;
        return;
    }
    quotes_[side_index(side)] = Quote{price, quote_size_, level_size(side, price), state_.index};
}

Integer Engine::capacity(Side side) const {
    return inventory_limit_ + (side == Side::bid ? -state_.inventory : state_.inventory);
}

Integer Engine::touch(Side side) const {
    const auto& levels = levels_[side_index(side)];
    if (levels.empty()) {
        return 0;
    }
    return side == Side::bid ? levels.rbegin()->first : levels.begin()->first;
}

Integer Engine::level_size(Side side, Integer price) const {
    const auto& levels = levels_[side_index(side)];
    const auto level = levels.find(price);
    return level == levels.end() ? 0 : level->second;
}

std::size_t Engine::side_index(Side side) {
    return side == Side::bid ? 0 : 1;
}

void Engine::bad_event(const char* reason) const {
    throw std::invalid_argument("event row " + std::to_string(state_.index) + ": " + reason);
}

}  // namespace l3mm
