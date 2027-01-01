#pragma once

#include <algorithm>

#include "proposals.h"
#include "transitions.h"

namespace smb3 {

class Simulator {
    MarioSingleEnv &env;
    const bool render;
    py::object policy;

    Signal step(Sample &sample, Cursor &cursor) {
        if (cursor) {
            if (auto match = cursor->find(sample.pad)) {
                cursor = std::move(match);
                env.load_search_state(cursor->state);
                sample.frames = cursor->frames;
                return cursor->end;
            }
        }
        Signal end;
        sample.frames = 0;
        do {
            if (render) env.emulate_frame_render(sample.pad);
            else env.emulate_frame(sample.pad);
            ++sample.frames;
            end = signal(env);
        } while (end == Signal::play && sample.frames < frame_skip);
        if (cursor) cursor = cursor->append(env.search_state(), sample.pad, sample.frames, end);
        return end;
    }

  public:
    Simulator(MarioSingleEnv &env, bool render, const py::object &actor)
        : env(env), render(render), policy(actor.is_none() ? py::none() : actor.attr("action").cast<py::object>()) {}

    bool guided() const { return !policy.is_none(); }

    Segment advance(const Proposal &move, const Snapshot &root, uint8_t previous, Cursor &cursor) {
        if (cursor && cursor->frames)
            env.load_search_state(cursor->state);
        else
            env.load_state(root);
        Segment result{};
        while (result.decisions < chunk && result.end == Signal::play) {
            auto &sample = result.samples[result.decisions];
            sample.observation = observe(env, previous);
            sample.pad = move ? (*move)[result.decisions] : policy(sample.observation.bytes()).cast<uint8_t>();
            result.end = step(sample, cursor);
            std::fill_n(result.pads.begin() + result.frames, sample.frames, sample.pad);
            result.frames += sample.frames;
            previous = sample.pad;
            ++result.decisions;
        }
        return result;
    }
};

} // namespace smb3
