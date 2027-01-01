#pragma once

#include "tree.h"

namespace bike {

// Keep the original .npz record layout, including unaligned float fields.
#pragma pack(push, 1)
template <int Horizon> struct Trace {
    uint8_t inputs[Horizon][2];
    float score, value, utility;
    bool clean_first;

    void assign(const Path &path, double estimate, const Evaluation &evaluation) {
        const auto &leaf = path.leaf();
        score = float(evaluation.score);
        value = float(estimate);
        utility = float(evaluation.utility);
        clean_first = leaf.outcome == Outcome::first && leaf.clean;
        for (int j = 0; j < path.length; ++j) {
            inputs[j][0] = path.nodes[j + 1]->pad;
            inputs[j][1] = path.nodes[j + 1]->steer;
        }
    }
};
#pragma pack(pop)

using ShortTrace = Trace<2>;
using FullTrace = Trace<depth>;

template <class T> py::array_t<T> filled(std::initializer_list<py::ssize_t> shape, T value = {}) {
    py::array_t<T> array(shape);
    std::fill_n(array.mutable_data(), array.size(), value);
    return array;
}

struct Ledger {
    const int horizon;
    int size = 0;
    Observation states;
    py::array_t<uint8_t> outcomes, ranks, visits;
    py::array trace;
    py::array_t<int32_t> indices;
    py::array_t<float> values;

    Ledger(int n, int horizon)
        : horizon(horizon), states({n * max_states, NES_RAM_SIZE}), outcomes(filled<uint8_t>({n, simulations})),
          ranks(filled<uint8_t>({n, simulations})), visits(filled<uint8_t>({n, width})),
          indices(filled<int32_t>({n, simulations, horizon}, -1)),
          values(filled<float>({n, simulations, horizon})) {
        if (horizon == depth) trace = filled<FullTrace>({n, simulations});
        else trace = filled<ShortTrace>({n, simulations});
    }

    void record(int step, int trial, const Path &path, double value, const Evaluation &evaluation) {
        const auto &leaf = path.leaf();
        *outcomes.mutable_data(step, trial) = uint8_t(leaf.outcome);
        *ranks.mutable_data(step, trial) = leaf.position->rank;
        auto *row = trace.mutable_data(step, trial);
        if (horizon == depth) static_cast<FullTrace *>(row)->assign(path, value, evaluation);
        else static_cast<ShortTrace *>(row)->assign(path, value, evaluation);
        for (int j = 0; j < path.length; ++j) {
            auto &parent = *path.nodes[j];
            if (parent.index < 0) {
                parent.index = size++;
                std::memcpy(states.mutable_data(parent.index), parent.ram(), NES_RAM_SIZE);
            }
            *indices.mutable_data(step, trial, j) = parent.index;
            // Learn measured progress, never the head's own bonus.
            *values.mutable_data(step, trial, j) = float(evaluation.score - parent.reward);
        }
    }
};

} // namespace bike
