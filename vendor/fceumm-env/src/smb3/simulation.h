#pragma once

#include "observation.h"

namespace smb3 {

constexpr int chunk = 6;

struct Sample {
    Observation observation;
    uint8_t pad, frames;
};
static_assert(sizeof(Sample) == sizeof(Observation) + 2);

struct Segment {
    std::array<Sample, chunk> samples;
    std::array<uint8_t, chunk * frame_skip> pads;
    int decisions = 0, frames = 0;
    Signal end = Signal::play;

    py::bytes data() const {
        return py::bytes(reinterpret_cast<const char *>(samples.data()), decisions * sizeof(Sample));
    }

    py::bytes controls() const { return py::bytes(reinterpret_cast<const char *>(pads.data()), frames); }
};

class Simulator {
    MarioSingleEnv &env;
    const bool render;
    py::object policy;

  public:
    Simulator(MarioSingleEnv &env, bool render, const py::object &actor)
        : env(env), render(render), policy(actor.is_none() ? py::none() : actor.attr("action").cast<py::object>()) {}

    bool guided() const { return !policy.is_none(); }

    Segment advance(const py::bytes &proposal, uint8_t previous) {
        const auto n = PyBytes_GET_SIZE(proposal.ptr());
        if (n != chunk && (n || !guided())) throw std::invalid_argument("Invalid controller sequence");
        const auto *sequence = reinterpret_cast<const uint8_t *>(PyBytes_AS_STRING(proposal.ptr()));
        Segment result;
        while (result.decisions < chunk && result.end == Signal::play) {
            auto &sample = result.samples[result.decisions];
            sample.observation = observe(env, previous);
            sample.pad = n ? sequence[result.decisions] : policy(sample.observation.bytes()).cast<uint8_t>();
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
        return result;
    }
};

} // namespace smb3
