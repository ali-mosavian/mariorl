#pragma once

#include <array>
#include <memory>

#include "../mario_single_env.h"
#include "cache.h"

namespace bike {

using Observation = py::array_t<uint8_t, py::array::c_style>;
using StepRef = std::shared_ptr<const struct Step>;

struct Actions {
    const uint8_t *pads;
    const double *penalties;

    const uint8_t *controls(int pad, int steer) const { return pads + ((pad - 1) * width + steer) * period; }
};

template <class Observe> int play_inputs(MarioSingleEnv &sim, const uint8_t *pads, int length, Observe observe) {
    auto *r = sim.ram_data();
    int frames = 0;
    while (frames < length) {
        sim.emulate_frame(pads[frames++]);
        observe(r);
        if (r[0x52]) break;
    }
    return frames;
}

struct Step {
    py::bytes state;
    std::array<uint8_t, NES_RAM_SIZE> ram;
    int frames = 0, drops = 0, rank = 0;
    bool clean = true;

    bool done() const { return ram[0x52] != 0; }

    py::tuple pack() const {
        Observation copy(NES_RAM_SIZE);
        std::memcpy(copy.mutable_data(), ram.data(), ram.size());
        py::object next = py::none();
        if (!done()) next = state;
        return py::make_tuple(next, copy, frames, clean, drops);
    }
};

inline void run(MarioSingleEnv &sim, const py::bytes &state, const uint8_t *pads, int length, int slowdown, Step &out) {
    sim.load_search_state(state);
    const auto *r = sim.ram_data();
    int previous = velocity(r);
    out.frames = play_inputs(sim, pads, length, [&](const uint8_t *r) {
        int current = velocity(r);
        if (!r[0x52] && previous - current >= slowdown) ++out.drops;
        if (r[0x98] || r[0x9c] || r[0x3e0]) out.clean = false;
        previous = current;
    });
    out.clean &= !out.drops;
    std::memcpy(out.ram.data(), r, out.ram.size());
    if (!out.done()) out.state = sim.search_state();
}

struct Move {
    StepRef last;
    int frames = 0, drops = 0;
    bool clean = true;

    Progress score(double penalty, int remaining, int scroll) const {
        auto result = score_move(last->ram.data(), penalty, remaining, scroll, frames);
        result.gain -= drop_cost * drops;
        return result;
    }
};

class Simulator {
    py::object owner;
    MarioSingleEnv *native;
    int slowdown;
    py::function finish, fallback;
    PrefixCache<StepRef> cache;

    StepRef step(const py::bytes &state, const uint8_t *pads) {
        auto out = std::make_shared<Step>();
        if (native && PyBytes_GET_SIZE(state.ptr()) && !PyBytes_AS_STRING(state.ptr())[0]) {
            run(*native, state, pads, hold, slowdown, *out);
            if (out->done()) out->rank = finish(owner).cast<int>();
        } else {
            // Tagged FCS snapshots and instrumented consoles use the same search.
            auto s = fallback(owner, state, py::bytes(reinterpret_cast<const char *>(pads), hold));
            auto ram = s.attr("ram").cast<Observation>();
            if (ram.size() != NES_RAM_SIZE) throw std::invalid_argument("Incomplete NES RAM");
            std::memcpy(out->ram.data(), ram.data(), NES_RAM_SIZE);
            out->frames = s.attr("frames").cast<int>();
            out->clean = s.attr("clean").cast<bool>();
            out->drops = s.attr("drops").cast<int>();
            out->rank = s.attr("rank").cast<int>();
            if (!out->done()) out->state = s.attr("state").cast<py::bytes>();
        }
        return out;
    }

  public:
    Simulator(py::object sim, int slowdown, py::function finish, py::function fallback)
        : owner(std::move(sim)),
          native(py::isinstance<MarioSingleEnv>(owner) ? owner.cast<MarioSingleEnv *>() : nullptr), slowdown(slowdown),
          finish(std::move(finish)), fallback(std::move(fallback)) {
        if (slowdown < 1) throw std::invalid_argument("Invalid slowdown threshold");
    }

    bool reuse_clean(MarioSingleEnv &live, const uint8_t *pads) const {
        if (!native) return false;
        auto initial = live.search_state();
        if (PyBytes_GET_SIZE(initial.ptr()) == 0 || PyBytes_AS_STRING(initial.ptr())[0]) return false;
        StepRef last;
        // A non-quiet segment needs the original per-frame crash, heat or finish accounting.
        // Leave the live console untouched unless the entire input matched.
        for (int i = 0; i < period; i += hold) {
            last = cache.find(i ? last->state : initial, pads + i);
            if (!last || !last->clean || last->done() || last->frames != hold) return false;
        }
        live.load_search_state(last->state);
        return true;
    }

    Move advance(const py::bytes &state, const uint8_t *pads) {
        Move move;
        for (int i = 0; i < period; i += hold) {
            const auto &start = i ? move.last->state : state;
            move.last = cache.get(start, pads + i, [&] { return step(start, pads + i); });
            move.frames += move.last->frames;
            move.drops += move.last->drops;
            move.clean &= move.last->clean;
            if (move.last->done()) break;
        }
        return move;
    }
};

} // namespace bike
