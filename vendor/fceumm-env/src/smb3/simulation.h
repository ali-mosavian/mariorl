#pragma once

#include "proposals.h"

namespace smb3 {

class Simulator {
    MarioSingleEnv &env;
    const bool render;
    py::object policy;

  public:
    Simulator(MarioSingleEnv &env, bool render, const py::object &actor)
        : env(env), render(render), policy(actor.is_none() ? py::none() : actor.attr("action").cast<py::object>()) {}

    bool guided() const { return !policy.is_none(); }

    Segment advance(Proposals &moves, int slot, const py::array_t<uint8_t, py::array::c_style> &root,
                    uint8_t previous) {
        auto move = moves.take(slot);
        Segment result{};
        if (move.prefix) {
            env.load_search_state(move.prefix->state);
            result = move.prefix->segment;
            previous = result.pads[result.frames - 1];
        } else {
            env.load_state(root);
        }
        while (result.decisions < chunk && result.end == Signal::play) {
            auto &sample = result.samples[result.decisions];
            sample.observation = observe(env, previous);
            sample.pad = move.buttons ? (*move.buttons)[result.decisions]
                                      : policy(sample.observation.bytes()).cast<uint8_t>();
            if (!render) moves.share(env, result, sample.pad);
            sample.frames = 0;
            do {
                result.pads[result.frames++] = sample.pad;
                if (render) env.emulate_frame_render(sample.pad);
                else env.emulate_frame(sample.pad);
                ++sample.frames;
                result.end = signal(env);
            } while (result.end == Signal::play && sample.frames < frame_skip);
            previous = sample.pad;
            ++result.decisions;
        }
        if (!render) moves.share(env, result, std::nullopt);
        return result;
    }
};

} // namespace smb3
