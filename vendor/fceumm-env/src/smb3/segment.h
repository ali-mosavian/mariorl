#pragma once

#include <array>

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

} // namespace smb3
