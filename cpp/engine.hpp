#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

namespace l3mm {

using Integer = std::int64_t;

enum class Kind : Integer { add, cancel, erase, execute, replace };
enum class Side : Integer { ask = -1, none = 0, bid = 1 };

struct Event {
    Integer timestamp;
    Kind kind;
    Side side;
    Integer price;
    Integer quantity;
    Integer order_id;
    Integer replacement_id;
};

struct State {
    std::size_t index{};
    Integer timestamp{};
    Integer bid{};
    Integer ask{};
    Integer bid_size{};
    Integer ask_size{};
    Integer bid_queue{};
    Integer ask_queue{};
    Integer inventory{};
    double cash{};
    std::uint64_t fills{};
    std::uint64_t volume{};
    std::uint64_t rejected{};
    Integer active_bid{};
    Integer active_ask{};
    Integer active_bid_size{};
    Integer active_ask_size{};
    double fees{};
};

class Engine {
public:
    explicit Engine(std::vector<Event> events, Integer latency_ns = 0,
                    Integer quote_size = 1, Integer inventory_limit = 10,
                    double maker_fee = 0.0, std::size_t start_index = 0);

    void advance_to(std::size_t target);
    void quote(std::optional<Integer> bid, std::optional<Integer> ask,
               std::optional<Integer> submitted_at = std::nullopt);
    void reset(std::size_t start_index = 0);
    [[nodiscard]] State state() const;
    [[nodiscard]] std::optional<double> liquidation_value() const;

private:
    struct Order {
        Side side;
        Integer price;
        Integer quantity;
        std::size_t priority;
    };

    struct Quote {
        Integer price;
        Integer remaining;
        Integer ahead;
        std::size_t priority;
    };

    struct Request {
        Integer arrival;
        std::optional<Integer> bid;
        std::optional<Integer> ask;
    };

    using Levels = std::map<Integer, Integer>;
    using Orders = std::unordered_map<Integer, Order>;

    void replay_to(std::size_t target);
    void apply(const Event& event);
    void validate_add(Integer id, Side side, Integer price, Integer quantity,
                      Integer removed_at_price = 0) const;
    void add(Integer id, Side side, Integer price, Integer quantity);
    void reduce(Orders::iterator order, Integer quantity);
    void infer_fill(const Order& order, Integer quantity);
    void activate(const Request& request);
    void drain_arrivals(Integer time, bool inclusive);
    void drain_after_tie();
    void post(Side side, Integer price);
    [[nodiscard]] Integer capacity(Side side) const;
    [[nodiscard]] Integer touch(Side side) const;
    [[nodiscard]] Integer level_size(Side side, Integer price) const;

    static std::size_t side_index(Side side);
    [[noreturn]] void bad_event(const char* reason) const;

    const std::vector<Event> events_;
    const Integer latency_ns_;
    const Integer quote_size_;
    const Integer inventory_limit_;
    const double maker_fee_;
    mutable std::mutex mutex_;
    std::array<Levels, 2> levels_;
    Orders orders_;
    std::array<std::optional<Quote>, 2> quotes_;
    std::deque<Request> requests_;
    Integer last_submission_{};
    State state_;
};

}  // namespace l3mm
