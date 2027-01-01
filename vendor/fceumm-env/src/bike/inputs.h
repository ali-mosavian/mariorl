#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace bike {
namespace py = pybind11;
using Byte = std::uint8_t;
using Ram = py::array_t<Byte, py::array::c_style>;
using Rival = std::array<float, 13>;
constexpr int rivals = 3, rider_features = 37;
constexpr int features_per_row = rider_features + rivals * std::tuple_size_v<Rival>;
constexpr int lanes = 3, columns = 24;

static void traffic(const Byte *r, float *out) {
    Rival values[rivals];
    int keys[rivals];
    for (int i = 1; i <= rivals; ++i) {
        auto delta = [&](int p) { return r[p + i] - r[p]; };
        const float dx = delta(0x80);
        const float dy = delta(0x8c);
        const float db = delta(0xb8);
        const float dv = delta(0x94) + delta(0x90) / 256.f;
        const float active = r[0xa8 + i] && (r[0x84 + i] & 1) && dx > -24 && dx < 128;
        const float lane = !delta(0x70) && r[0x70 + i];
        const float crash = r[0x98 + i] > 0;
        const float pitch = static_cast<std::int8_t>(r[0xdc + i]);
        const float sign = (dx > 0) - (dx < 0);
        const int distance = active ? int(std::abs(dx) + std::abs(db)) : 512;
        int j = i - 1;
        while (j > 0 && distance < keys[j - 1]) {
            keys[j] = keys[j - 1];
            values[j] = values[j - 1];
            --j;
        }
        keys[j] = distance;
        values[j] = {active,
                     lane,
                     dx / 48,
                     dy / 32,
                     db / 15,
                     dv / 2,
                     r[0xb0 + i] / 2.f,
                     pitch,
                     crash,
                     1 / (1 + std::abs(dx) / 16),
                     1 / (1 + std::abs(dy) / 16),
                     1 / (1 + std::abs(db) / 8),
                     sign * dv / 2};
        for (auto &v : values[j]) v *= active;
    }
    for (const auto &row : values) out = std::copy(row.begin(), row.end(), out);
}

static void rider(const Byte *r, float *x) {
    auto h = [&](int address) { return float(r[address]); };
    const float pitch = h(0xac);
    const float air = r[0xb0] > 0;
    const float ramp = h(0x58);
    const float level = static_cast<std::int8_t>(r[0xbc]);
    const float alt = h(0x3f1) - h(0x8c) - h(0xb8);
    const float v = h(0x384) - h(0x37c) + (h(0x380) - h(0x378)) / 256;
    const float speed = h(0x94) + h(0x90) / 256;
    const std::array<float, rider_features> f{h(0x94) - 3,
                                              (h(0x3b6) - 23) / 6,
                                              air,
                                              (pitch - 6) / 2,
                                              (h(0x368) - 6) / 3,
                                              (h(0x368) - pitch) / 4,
                                              h(0x26) / 5,
                                              h(0x2a) / 5,
                                              h(0x388) / 3,
                                              h(0x374) / 6,
                                              (speed - 3) * 2,
                                              h(0x64) / 8,
                                              h(0x394) / 256,
                                              air * v / 3,
                                              (alt - level) / 24,
                                              alt / 36,
                                              level / 24,
                                              h(0x364),
                                              h(0xd4) / 4,
                                              h(0xc4) / 20,
                                              ramp / 16,
                                              (ramp > 0) * h(0xc8) / 64,
                                              h(0xcc) / 6,
                                              h(0x36c) / 2,
                                              h(0xa4) / 3,
                                              h(0xb8) / 32,
                                              (r[0x12] % 8) / 8.f,
                                              float(static_cast<std::int8_t>(r[0xdc])),
                                              h(0x9c) / 5,
                                              float(r[0x98] > 0),
                                              h(0x4c) / 4,
                                              h(0x6c) / 128,
                                              h(0xe4) / 48,
                                              h(0x3f2),
                                              h(0x46),
                                              float(r[0x41] == 5),
                                              float((r[0x3f] >> 4) & 1)};
    std::copy(f.begin(), f.end(), x);
}

static void road(const Byte *r, std::int64_t *out) {
    // The track wraps at 64 columns. All three shades of flat dirt share physics.
    const int first = r[0x360] - lanes / 2;
    for (int lane = first; lane < first + lanes; ++lane) {
        const auto row = r + 0x400 + 64 * std::clamp(lane, 0, 5);
        for (int i = -1; i < columns - 1; ++i) {
            const auto v = row[(r[0xe0] + i) & 63];
            *out++ = v >= 0x3b && v <= 0x3d ? 0x3b : v;
        }
    }
}

static py::tuple inputs(const Ram &states, bool course) {
    if (states.ndim() != 2 || states.shape(1) != 2048)
        throw std::invalid_argument("Expected a batch of complete NES RAM observations");
    const auto n = states.shape(0);
    py::array_t<float> features({n, py::ssize_t(features_per_row + course)});
    py::array_t<int64_t> tiles({n, py::ssize_t(lanes), py::ssize_t(columns)});
    py::array_t<float> context({n, py::ssize_t(6)});
    for (py::ssize_t i = 0; i < n; ++i) {
        const auto *r = states.data(i);
        auto *x = features.mutable_data(i);
        rider(r, x);
        traffic(r, x + rider_features);
        for (int j = 0; j < features_per_row; ++j) x[j] = std::clamp(x[j], -3.f, 3.f);
        if (course) x[features_per_row] = r[0x43];
        road(r, tiles.mutable_data(i));
        auto *c = context.mutable_data(i);
        // Clock and lap progress are for the value and outcome predictions only.
        c[0] = r[0x43] / 4.f;
        c[1] = r[0x46];
        c[2] = r[0x57] / 2.f;
        c[3] = r[0x3bc];
        c[4] = r[0x68] / 2.f;
        c[5] = r[0x69] / 60.f;
    }
    return py::make_tuple(features, tiles, context);
}
} // namespace bike
