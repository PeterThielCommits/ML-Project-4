#include "engine.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using l3mm::Engine;
using l3mm::Event;
using l3mm::Integer;
using l3mm::Kind;
using l3mm::Side;

constexpr std::size_t prefix_size = 2;
constexpr std::size_t batch_size = 256;

std::size_t positive_size(std::string_view value, std::string_view name) {
    std::size_t count = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), count);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || count == 0) {
        throw std::invalid_argument(std::string(name) + " must be a positive integer");
    }
    return count;
}

std::vector<Event> make_tape(std::size_t count) {
    if (count % 4 != 0 || count > static_cast<std::size_t>(std::numeric_limits<Integer>::max()) / 2) {
        throw std::invalid_argument("event count must be a multiple of four within the clock range");
    }
    std::vector<Event> tape;
    tape.reserve(count + prefix_size);
    tape.push_back({0, Kind::add, Side::bid, 9998, 1000, 1, 0});
    tape.push_back({0, Kind::add, Side::ask, 10003, 1000, 2, 0});
    for (std::size_t offset = 0; offset < count; offset += 4) {
        const auto group = offset / 4;
        const auto side = group % 2 == 0 ? Side::bid : Side::ask;
        const Integer gap = group % 3 == 0 ? 0 : 1;
        const Integer price = side == Side::bid ? 10000 - gap : 10001 + gap;
        const auto time = static_cast<Integer>(offset + 1);
        const auto id = static_cast<Integer>(offset + 3);
        tape.push_back({time, Kind::add, side, price, 25, id, 0});
        tape.push_back({time + 1, Kind::cancel, Side::none, 0, 1, id, 0});
        tape.push_back({time + 2, Kind::replace, Side::none, price, 30, id, id + 1});
        tape.push_back({time + 3, Kind::execute, Side::none, 0, 30, id + 1, 0});
    }
    return tape;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 3) {
            throw std::invalid_argument("usage: steppe_benchmark [events=1000000] [trials=7]");
        }
        const auto count = argc > 1 ? positive_size(argv[1], "event count") : 1'000'000;
        const auto trials = argc > 2 ? positive_size(argv[2], "trial count") : 7;
        Engine engine(make_tape(count), 0, 2048, 200, 0.05, prefix_size);
        std::vector<double> rates;
        rates.reserve(trials);
        for (std::size_t trial = 0; trial < trials; ++trial) {
            engine.reset(prefix_size);
            const auto start = std::chrono::steady_clock::now();
            for (std::size_t cursor = 0; cursor < count; cursor += batch_size) {
                engine.quote(10000, 10001);
                engine.advance_to(prefix_size + std::min(cursor + batch_size, count));
            }
            const auto elapsed = std::chrono::steady_clock::now() - start;
            rates.push_back(static_cast<double>(count) / std::chrono::duration<double>(elapsed).count());
        }

        std::sort(rates.begin(), rates.end());
        const auto midpoint = rates.size() / 2;
        const double median = rates.size() % 2 == 0
            ? (rates[midpoint - 1] + rates[midpoint]) / 2
            : rates[midpoint];
        const auto state = engine.state();
        std::cout << std::fixed << std::setprecision(0)
                  << "events=" << count << " trials=" << trials << " batch=" << batch_size
                  << " min_events_per_s=" << rates.front() << " median_events_per_s=" << median
                  << " max_events_per_s=" << rates.back()
                  << " fills=" << state.fills << " volume=" << state.volume << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
