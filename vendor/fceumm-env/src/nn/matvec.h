#pragma once
#include <pybind11/numpy.h>
#include <cstddef>
#include <stdexcept>

#if defined(__AVX512F__)
#include <immintrin.h>
namespace inference {
namespace py = pybind11;
using Floats = py::array_t<float, py::array::c_style>;

// Pack adjacent outputs together so each SIMD lane preserves the scalar
// accumulation order. The first product and final tail are folded separately.
class Matvec {
    static constexpr int block = 32;
    py::ssize_t rows, cols;
    Floats packed, bias;

  public:
    static constexpr int width() { return block; }
    py::ssize_t inputs() const { return cols; }
    py::ssize_t outputs() const { return rows; }

    Matvec(const Floats &weight, const Floats &offset) : packed(weight), bias(offset) {
        if (weight.ndim() != 3 || weight.shape(2) != block || !weight.shape(0) || !weight.shape(1) ||
            weight.shape(0) * block != offset.size())
            throw std::invalid_argument("Expected dense weights packed by output block");
        rows = offset.size();
        cols = weight.shape(1);
    }

    void run(const Floats &input, Floats &output) const {
        if (input.size() != cols || output.size() != rows) throw std::invalid_argument("Wrong vector length");
        const auto *x = input.data();
        float *y = output.mutable_data();
        for (py::ssize_t i = 0; i < rows; i += block) {
            const float *w = packed.data() + i * cols;
            __m512 a[4] = {}, b[4] = {};
            a[0] = _mm512_mul_ps(_mm512_set1_ps(x[0]), _mm512_loadu_ps(w));
            b[0] = _mm512_mul_ps(_mm512_set1_ps(x[0]), _mm512_loadu_ps(w + 16));
            py::ssize_t j = 1;
            for (; j + 3 < cols; j += 4) {
                for (int t = 0; t < 4; ++t) {
                    const auto value = _mm512_set1_ps(x[j + t]);
                    const auto *v = w + (j + t) * block;
                    a[t] = _mm512_add_ps(a[t], _mm512_mul_ps(value, _mm512_loadu_ps(v)));
                    b[t] = _mm512_add_ps(b[t], _mm512_mul_ps(value, _mm512_loadu_ps(v + 16)));
                }
            }
            __m512 s = _mm512_add_ps(_mm512_add_ps(a[0], a[2]), _mm512_add_ps(a[1], a[3]));
            __m512 u = _mm512_add_ps(_mm512_add_ps(b[0], b[2]), _mm512_add_ps(b[1], b[3]));
            for (; j < cols; ++j) {
                const auto value = _mm512_set1_ps(x[j]);
                const auto *v = w + j * block;
                s = _mm512_add_ps(s, _mm512_mul_ps(value, _mm512_loadu_ps(v)));
                u = _mm512_add_ps(u, _mm512_mul_ps(value, _mm512_loadu_ps(v + 16)));
            }
            _mm512_storeu_ps(y + i, _mm512_add_ps(s, _mm512_loadu_ps(bias.data() + i)));
            _mm512_storeu_ps(y + i + 16, _mm512_add_ps(u, _mm512_loadu_ps(bias.data() + i + 16)));
        }
    }
};

inline void bind(py::module_ &m) {
    py::class_<Matvec>(m, "Matvec")
        .def_property_readonly_static("block", [](py::object) { return Matvec::width(); })
        .def(py::init<const Floats &, const Floats &>(), py::arg("weight").noconvert(), py::arg("bias").noconvert())
        .def("run", &Matvec::run, py::arg("input").noconvert(), py::arg("output").noconvert());
}
} // namespace inference
#endif
