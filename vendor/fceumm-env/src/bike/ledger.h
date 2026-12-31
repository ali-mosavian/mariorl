#pragma once

#include "tree.h"

namespace bike {

// Keep the original .npz record layout, including unaligned float fields.
#pragma pack(push, 1)
struct Trace {
    uint8_t inputs[depth][2];
    float score, value, utility;
    bool clean_first;
};
#pragma pack(pop)

template <class T> py::array_t<T> filled(std::initializer_list<py::ssize_t> shape, T value = {}) {
    py::array_t<T> array(shape);
    std::fill_n(array.mutable_data(), array.size(), value);
    return array;
}

struct Ledger {
    int size = 0;
    Observation states;
    py::array_t<uint8_t> outcomes, ranks, visits;
    py::array_t<Trace> trace;
    py::array_t<int32_t> indices;
    py::array_t<float> values;

    explicit Ledger(int n)
        : states({n * max_states, NES_RAM_SIZE}), outcomes(filled<uint8_t>({n, simulations})),
          ranks(filled<uint8_t>({n, simulations})), visits(filled<uint8_t>({n, width})),
          trace(filled<Trace>({n, simulations})), indices(filled<int32_t>({n, simulations, depth}, -1)),
          values(filled<float>({n, simulations, depth})) {}

    void record(int step, int trial, const Path &path, double value, const Evaluation &evaluation) {
        const auto &leaf = path.leaf();
        *outcomes.mutable_data(step, trial) = uint8_t(leaf.outcome);
        *ranks.mutable_data(step, trial) = leaf.position->rank;
        auto &row = *trace.mutable_data(step, trial);
        row.score = float(evaluation.score);
        row.value = float(value);
        row.utility = float(evaluation.utility);
        row.clean_first = leaf.outcome == Outcome::first && leaf.clean;
        for (int j = 0; j < path.length; ++j) {
            auto &parent = *path.nodes[j];
            if (parent.index < 0) {
                parent.index = size++;
                std::memcpy(states.mutable_data(parent.index), parent.ram(), NES_RAM_SIZE);
            }
            row.inputs[j][0] = path.nodes[j + 1]->pad;
            row.inputs[j][1] = path.nodes[j + 1]->steer;
            *indices.mutable_data(step, trial, j) = parent.index;
            // Learn measured progress, never the head's own bonus.
            *values.mutable_data(step, trial, j) = float(evaluation.score - parent.reward);
        }
    }
};

} // namespace bike
