#include "engine.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

using l3mm::Engine;
using l3mm::Event;
using l3mm::Integer;
using l3mm::Kind;
using l3mm::Side;
using l3mm::State;

using Tape = py::array_t<Integer, py::array::c_style>;
constexpr py::ssize_t columns = 7;

std::vector<Event> read_tape(const Tape& source) {
    if (source.ndim() != 2 || source.shape(1) != columns) {
        throw std::invalid_argument("events must have shape (N, 7)");
    }
    std::vector<Event> events;
    events.reserve(static_cast<std::size_t>(source.shape(0)));
    // A C-contiguous ndarray can still start at an unaligned offset.
    const auto* bytes = reinterpret_cast<const unsigned char*>(source.data());
    for (py::ssize_t index = 0; index < source.shape(0); ++index) {
        std::array<Integer, columns> row;
        std::memcpy(row.data(), bytes, sizeof(row));
        bytes += sizeof(row);
        events.push_back({
            row[0], static_cast<Kind>(row[1]), static_cast<Side>(row[2]),
            row[3], row[4], row[5], row[6],
        });
    }
    return events;
}

py::dict snapshot(const State& value) {
    using namespace py::literals;
    return py::dict(
        "index"_a = value.index,
        "timestamp"_a = value.timestamp,
        "bid"_a = value.bid,
        "ask"_a = value.ask,
        "bid_size"_a = value.bid_size,
        "ask_size"_a = value.ask_size,
        "bid_queue"_a = value.bid_queue,
        "ask_queue"_a = value.ask_queue,
        "inventory"_a = value.inventory,
        "cash"_a = value.cash,
        "fills"_a = value.fills,
        "volume"_a = value.volume,
        "rejected"_a = value.rejected,
        "active_bid"_a = value.active_bid,
        "active_ask"_a = value.active_ask,
        "active_bid_size"_a = value.active_bid_size,
        "active_ask_size"_a = value.active_ask_size,
        "fees"_a = value.fees
    );
}

}  // namespace

PYBIND11_MODULE(_native, module) {
    module.doc() = "C++20 historical Level 3 replay and shadow quoting";
    py::class_<Engine>(module, "Engine")
        .def(py::init([](const Tape& tape, Integer latency_ns, Integer quote_size,
                         Integer inventory_limit, double maker_fee, std::size_t start_index) {
            auto events = read_tape(tape);
            const py::gil_scoped_release release;
            return std::make_unique<Engine>(std::move(events), latency_ns, quote_size,
                                            inventory_limit, maker_fee, start_index);
        }), py::arg("events").noconvert(), py::arg("latency_ns") = 0,
             py::arg("quote_size") = 1, py::arg("inventory_limit") = 10,
             py::arg("maker_fee") = 0.0, py::arg("start_index") = 0)
        .def("advance_to", &Engine::advance_to, py::arg("index"),
             py::call_guard<py::gil_scoped_release>(),
             "Replay up to the exclusive event index.")
        .def("quote", &Engine::quote, py::arg("bid"), py::arg("ask"),
             py::arg("submitted_at") = std::nullopt,
             py::call_guard<py::gil_scoped_release>(),
             "Submit a delayed desired bid and ask. None cancels that side.")
        .def("reset", &Engine::reset, py::arg("start_index") = 0,
             py::call_guard<py::gil_scoped_release>(),
             "Clear the trader and rebuild the historical prefix.")
        .def("state", [](const Engine& engine) {
            const auto value = [&engine] {
                const py::gil_scoped_release release;
                return engine.state();
            }();
            return snapshot(value);
        }, "Return prices, quantities, queue ahead and trading ledger.")
        .def("liquidation_value", &Engine::liquidation_value,
             py::call_guard<py::gil_scoped_release>(),
             "Return signed gross liquidation proceeds, or None for insufficient displayed depth.");
}
