#pragma once

#include "simulation.h"

namespace mario {

constexpr int chunk = 10;

inline bool pipe_entrance(const MarioSingleEnv &env) {
    const auto *r = env.ram_data();
    if (env.player_state() != 8 || r[0x1d]) return false;
    int row = r[0xce] / 16;
    if (row >= 13) return false;
    // The map wraps after two pages, including when a maze sends x below zero.
    int col = ((env.x_pos() + 8) / 16) % 32;
    int tile = r[0x500 + (col / 16) * 208 + row * 16 + col % 16];
    return tile == 0x10 || tile == 0x11;
}

class Proposal {
    py::object policy, rng;
    py::function burst;
    int steps = 0, action = 0, repeat = 0;

  public:
    Proposal(py::object policy, py::object rng, py::function burst)
        : policy(std::move(policy)), rng(std::move(rng)), burst(std::move(burst)) {}

    std::optional<int> operator()(MarioSingleEnv &env, const std::string &actions) {
        if (steps++ == chunk) return std::nullopt;
        if (!policy.is_none()) return policy(env.ram_buffer(), py::bytes(actions)).cast<int>();
        if (!repeat) {
            auto move = burst(env.ram_buffer(), rng, actions.empty() ? 0 : int(actions.back())).cast<py::tuple>();
            action = move[0].cast<int>();
            repeat = move[1].cast<int>();
        }
        --repeat;
        if (pipe_entrance(env) && rng.attr("random")().cast<double>() < 0.8) action = 7;
        if (env.player_state() != 8) action = 0;
        return action;
    }
};

// Route-specific heuristics yield a button only after the previous input has run.
// Prefetching the next button would read stale RAM and consume a draw on death.
class RouteInputs {
    py::iterator stream;

  public:
    explicit RouteInputs(py::iterator inputs) : stream(std::move(inputs)) {}

    std::optional<int> operator()(MarioSingleEnv &, const std::string &) {
        auto move = py::reinterpret_steal<py::object>(PyIter_Next(stream.ptr()));
        if (move) return move.cast<int>();
        if (PyErr_Occurred()) throw py::error_already_set();
        return std::nullopt;
    }
};

} // namespace mario
