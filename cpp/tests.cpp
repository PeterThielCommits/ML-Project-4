#include "engine.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using l3mm::Engine;
using l3mm::Event;
using l3mm::Kind;
using l3mm::Side;

void check(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

template <typename Function>
void rejects(Function action, std::string_view message) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(std::string(message));
}

Event add(std::int64_t t, Side side, std::int64_t price, std::int64_t quantity,
          std::int64_t order) {
    return {t, Kind::add, side, price, quantity, order, 0};
}

Event update(std::int64_t t, Kind kind, std::int64_t order, std::int64_t quantity = 0) {
    return {t, kind, Side::none, 0, quantity, order, 0};
}

void fifo_cancellations_and_partial_fills() {
    Engine engine({
        add(1, Side::bid, 100, 8, 1),
        add(2, Side::ask, 102, 10, 2),
        add(3, Side::bid, 100, 4, 3),
        update(4, Kind::cancel, 3, 1),
        update(5, Kind::execute, 1, 2),
        update(6, Kind::cancel, 1, 1),
        update(7, Kind::erase, 1),
        update(8, Kind::execute, 3, 1),
        update(9, Kind::execute, 3, 2),
    }, 0, 4, 5, 0.25, 2);
    engine.quote(100, 102);
    check(engine.state().bid_queue == 8, "new orders join the displayed queue tail");
    engine.advance_to(4);
    check(engine.state().bid_queue == 8, "cancellations behind a quote preserve its queue");
    engine.advance_to(6);
    check(engine.state().bid_queue == 5, "executions and cancels reduce queue ahead");
    check(engine.state().fills == 0, "fills against older orders are not shadow fills");
    engine.advance_to(8);
    check(engine.state().bid_queue == 0, "deleting the remaining queue removes size ahead");
    check(engine.state().active_bid_size == 3, "a single share partially fills the quote");
    engine.quote(100, 102);
    check(engine.state().active_bid_size == 3, "same price requote preserves partial order");
    engine.advance_to(9);
    const auto state = engine.state();
    check(state.active_bid_size == 1 && state.inventory == 3, "remaining quote and position track fills");
    check(state.fills == 2 && state.volume == 3, "fill count and traded volume use different units");
    check(state.bid == 0 && state.bid_size == 0, "recorded liquidity is fully consumed");
    check(state.cash == -300.75 && state.fees == 0.75, "cash includes signed maker fees");
    check(!engine.liquidation_value(), "long position cannot close without bids");
}

void replace_loses_priority_and_preserves_side() {
    Engine engine({
        add(1, Side::bid, 100, 8, 1),
        add(2, Side::ask, 102, 10, 2),
        {3, Kind::replace, Side::none, 100, 9, 1, 3},
        update(4, Kind::execute, 3, 2),
        {5, Kind::replace, Side::none, 98, 7, 3, 4},
    }, 0, 4, 5, 0.0, 2);
    engine.quote(100, std::nullopt);
    engine.advance_to(3);
    check(engine.state().bid_size == 9, "replace sets its supplied share quantity");
    check(engine.state().bid_queue == 0, "replacement at same price loses queue priority");
    engine.advance_to(4);
    check(engine.state().inventory == 2, "the replacement executes behind the shadow bid");
    engine.advance_to(5);
    check(engine.state().bid == 98 && engine.state().bid_size == 7, "replace inherits original side");
}

void latency_and_ties() {
    const std::vector<Event> tape{
        add(1, Side::bid, 99, 10, 1),
        add(2, Side::ask, 103, 10, 2),
        update(3, Kind::execute, 1, 1),
        update(4, Kind::execute, 1, 1),
        update(4, Kind::execute, 1, 1),
        update(5, Kind::execute, 1, 1),
        update(6, Kind::execute, 1, 1),
        update(7, Kind::execute, 1, 1),
    };
    Engine engine(tape, 2, 5, 10, 0.0, 2);
    engine.quote(100, std::nullopt);
    engine.advance_to(4);
    check(engine.state().active_bid == 0, "all events in a timestamp tie precede the arrival");
    engine.advance_to(5);
    check(engine.state().active_bid == 100 && engine.state().inventory == 0, "arrival applies after tie");
    engine.advance_to(6);
    check(engine.state().inventory == 1, "inside quote fills on worse touch execution");
    engine.quote(std::nullopt, std::nullopt);
    engine.advance_to(8);
    check(engine.state().inventory == 3 && engine.state().active_bid == 0, "cancel is also delayed through its tie");

    Engine zero(tape, 0, 5, 10, 0.0, 4);
    zero.quote(100, std::nullopt);
    check(zero.state().active_bid == 0, "zero latency uses feed-first tie ordering");
    zero.advance_to(6);
    check(zero.state().inventory == 1, "zero latency order fills after the tie");
}

void price_priority_and_post_only() {
    Engine engine({
        add(1, Side::bid, 99, 9, 1),
        add(2, Side::bid, 101, 5, 3),
        add(3, Side::ask, 103, 10, 2),
        update(4, Kind::execute, 1, 1),
        update(5, Kind::execute, 3, 5),
        update(6, Kind::execute, 1, 2),
    }, 0, 5, 10, 0.0, 3);
    engine.quote(103, std::nullopt);
    check(engine.state().rejected == 1 && engine.state().active_bid == 0, "marketable post-only order is rejected");
    rejects([&] { engine.quote(103, 102); }, "crossed quote pair should be rejected");
    engine.quote(100, 102);
    engine.advance_to(4);
    check(engine.state().inventory == 0, "non-touch print cannot imply an aggressor sweep");
    engine.advance_to(5);
    check(engine.state().inventory == 0, "executions at superior historical price give no fill");
    engine.advance_to(6);
    check(engine.state().inventory == 2, "executions at inferior historical touch give a fill");
}

void inventory_limit_and_liquidation_depth() {
    Engine engine({
        add(1, Side::bid, 98, 4, 1),
        add(2, Side::bid, 97, 10, 5),
        add(3, Side::ask, 103, 4, 2),
        add(4, Side::ask, 104, 10, 4),
        update(5, Kind::execute, 2, 4),
        update(6, Kind::execute, 4, 5),
        update(7, Kind::execute, 1, 3),
        update(8, Kind::execute, 1, 1),
    }, 0, 8, 5, -0.5, 4);
    engine.quote(std::nullopt, 102);
    engine.advance_to(5);
    check(engine.state().inventory == -4 && engine.state().active_ask_size == 4, "partial short fill");
    check(engine.liquidation_value() == -416.0, "short liquidation buys at recorded asks");
    engine.advance_to(6);
    check(engine.state().inventory == -5 && engine.state().active_ask == 0, "ask cannot exceed short cap");
    check(engine.state().cash == 512.5 && engine.state().fees == -2.5, "maker rebate credits cash");
    engine.quote(std::nullopt, 102);
    check(engine.state().rejected == 1, "orders bound to increase inventory beyond limit are rejected");
    engine.quote(100, std::nullopt);
    engine.advance_to(7);
    check(engine.state().inventory == -2, "opposite fills reduce a capped position");
    engine.advance_to(8);
    check(engine.state().inventory == -1, "remaining opposite order can fill");
    engine.reset(5);
    const auto reset = engine.state();
    check(reset.inventory == 0 && reset.cash == 0.0 && reset.active_bid == 0, "reset clears trading state");
    check(reset.ask == 104 && reset.bid == 98 && reset.index == 5, "reset rebuilds displayed prefix");
    check(engine.liquidation_value() == 0.0, "flat liquidation never needs displayed depth");

    Engine deep({
        add(1, Side::bid, 101, 12, 1),
        add(2, Side::bid, 98, 3, 2),
        add(3, Side::bid, 97, 9, 3),
        add(4, Side::ask, 103, 15, 4),
        update(5, Kind::execute, 1, 11),
    }, 0, 5, 8, 0.0, 4);
    deep.quote(102, std::nullopt);
    deep.advance_to(5);
    check(deep.liquidation_value() == 492.0, "liquidation walks every required recorded bid level");
}

void malformed_feed_is_rejected() {
    rejects([] { Engine empty({}); }, "empty tape should be rejected");
    rejects([] {
        Engine time({
            add(2, Side::bid, 100, 8, 1),
            add(1, Side::ask, 102, 10, 2),
        });
    }, "decreasing timestamps should be rejected");
    Engine bad({
        add(1, Side::bid, 100, 5, 1),
        update(2, Kind::execute, 1, 6),
    });
    rejects([&] { bad.advance_to(2); }, "over-consumption should be rejected");
    check(bad.state().index == 1 && bad.state().bid_size == 5, "invalid execution preserves last valid event");
    rejects([&] { bad.advance_to(0); }, "cursor cannot run backward without reset");
    rejects([&] { bad.advance_to(9); }, "cursor cannot pass the tape length");
    rejects([&] { bad.quote(0, std::nullopt); }, "zero quote price should be rejected");
    Engine duplicate({
        add(1, Side::bid, 100, 5, 1),
        add(2, Side::bid, 99, 6, 1),
    });
    rejects([&] { duplicate.advance_to(2); }, "duplicate live order reference should be rejected");
    Engine unknown({
        add(1, Side::bid, 100, 5, 1),
        update(2, Kind::cancel, 44, 1),
    });
    rejects([&] { unknown.advance_to(2); }, "cancel for an unknown order should be rejected");
}

}  // namespace

int main() {
    try {
        fifo_cancellations_and_partial_fills();
        replace_loses_priority_and_preserves_side();
        latency_and_ties();
        price_priority_and_post_only();
        inventory_limit_and_liquidation_depth();
        malformed_feed_is_rejected();
        std::cout << "Native replay scenarios passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
