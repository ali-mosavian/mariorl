#pragma once
#include "matvec.h"
#include <cstdint>
#include <vector>

#if defined(__AVX512F__)
namespace inference {
class ReluEncoder {
    struct Stage {
        Matvec dot;
        Floats output;
    };

    std::vector<Stage> layers;
    Floats scale, input;

  public:
    ReluEncoder(const py::tuple &weights, const Floats &scale) : scale(scale) {
        if (scale.size() != 256 || weights.empty()) throw std::invalid_argument("Expected byte scale and dense layers");
        layers.reserve(weights.size());
        for (auto item : weights) {
            const auto &dot = item.cast<const Matvec &>();
            if (layers.empty())
                input = Floats(dot.inputs());
            else if (layers.back().dot.outputs() != dot.inputs())
                throw std::invalid_argument("Incompatible dense layers");
            layers.push_back({dot, Floats(dot.outputs())});
        }
    }

    const Floats &output() const { return layers.back().output; }

    void run(const py::bytes &obs) {
        if (PyBytes_GET_SIZE(obs.ptr()) != input.size()) throw std::invalid_argument("Wrong observation length");
        const auto *state = reinterpret_cast<const uint8_t *>(PyBytes_AS_STRING(obs.ptr()));
        const float *lookup = scale.data();
        float *data = input.mutable_data();
        for (py::ssize_t i = 0; i < input.size(); ++i) data[i] = lookup[state[i]];
        const Floats *x = &input;
        for (auto &[dot, out] : layers) {
            dot.run(*x, out);
            float *y = out.mutable_data();
            for (py::ssize_t i = 0, n = out.size(); i < n; ++i)
                if (y[i] < 0.f) y[i] = 0.f;
            x = &out;
        }
    }
};

inline void bind_encoder(py::module_ &m) {
    py::class_<ReluEncoder>(m, "ReluEncoder")
        .def(py::init<const py::tuple &, const Floats &>(), py::arg("weights"), py::arg("scale").noconvert())
        .def_property_readonly("output", &ReluEncoder::output)
        .def("run", &ReluEncoder::run, py::arg("observation").noconvert());
}
} // namespace inference
#endif
