#pragma once

#include <optional>
#include <string>

#include "../mario_single_env.h"

namespace mario {

constexpr int frame_skip = 4;
constexpr std::array<uint8_t, 8> buttons = {0, 128, 129, 130, 131, 1, 64, 32};

inline bool terminal(const MarioSingleEnv &env) {
    return env.flag_get() || env.is_dead() || env.is_dying();
}

inline bool advance(MarioSingleEnv &env, int action, bool render) {
    auto pad = buttons.at(action);
    // Flag and death can be transient within a single four-frame decision.
    for (int i = 0; i < frame_skip; ++i) {
        if (render) env.emulate_frame_render(pad);
        else env.emulate_frame(pad);
        if (terminal(env)) return true;
    }
    return false;
}

struct Position {
    py::object snap;
    py::bytes actions;
    int edge;
    bool done, won;

    Position(py::object snapshot, int edge)
        : snap(std::move(snapshot)), actions(snap.attr("actions").cast<py::bytes>()), edge(edge),
          done(snap.attr("done").cast<bool>()), won(snap.attr("won").cast<bool>()) {}

    int length() const { return PyBytes_GET_SIZE(actions.ptr()); }
};

class Simulator {
    MarioSingleEnv &env;
    py::tuple level;
    int world, stage;
    py::function take, segment, finish;
    std::string ram;

  public:
    Position root;

    Simulator(MarioSingleEnv &env, const py::object &trace, const py::object &anchor)
        : env(env), level(trace.attr("level")), world(level[0].cast<int>()), stage(level[1].cast<int>()),
          take(anchor.attr("take")), segment(trace.attr("segment")), finish(trace.attr("finish")),
          root(anchor, trace.attr("root")(anchor).cast<int>()) {}

    template <class Controls> Position expand(const Position &start, Controls next) {
        env.load_state(start.snap.attr("state").cast<py::array_t<uint8_t, py::array::c_style>>());
        auto actions = start.actions.cast<std::string>();
        ram.clear();
        while (auto action = next(env, actions)) {
            ram.append(reinterpret_cast<const char *>(env.ram_data()), NES_RAM_SIZE);
            actions.push_back(char(*action));
            if (advance(env, *action, false) || env.world() != world || env.stage() != stage) break;
        }
        auto offset = start.length();
        if (actions.size() == size_t(offset)) throw std::invalid_argument("Empty search edge");
        auto suffix = py::bytes(actions.data() + offset, actions.size() - offset);
        int edge = segment(start.edge, start.snap, suffix, py::bytes(ram)).cast<int>();
        return Position(take(py::cast(&env, py::return_value_policy::reference), py::bytes(actions), level), edge);
    }

    void record(const Position &end, double score) const {
        finish(end.edge, root.snap, end.snap, score);
    }
};

} // namespace mario
