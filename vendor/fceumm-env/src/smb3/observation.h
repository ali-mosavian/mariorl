#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

#include "game.h"

namespace smb3 {

using Player = std::array<uint8_t, 40>;
using Item = std::array<uint8_t, 8>;
constexpr int rows = 10, columns = 12, objects = 5;
using View = std::array<uint8_t, rows * columns>;

struct Observation {
    Player player;
    std::array<Item, objects> nearby;
    View terrain;

    py::bytes bytes() const { return py::bytes(reinterpret_cast<const char *>(this), sizeof(*this)); }
};
static_assert(sizeof(Observation) == sizeof(Player) + objects * sizeof(Item) + sizeof(View));

inline uint8_t centered(int value) {
    return std::clamp(128 + value, 0, 255);
}

inline uint8_t flag(int value) {
    return value ? 255 : 0;
}

inline uint8_t scale(int value, int unit) {
    return std::min(255, unit * value);
}

inline Player player(const uint8_t *r, Point p, uint8_t previous) {
    return {
        scale(p.x >> 4, 1), uint8_t(p.x), uint8_t((p.x & 15) * 16),
        scale(p.y >> 1, 1), uint8_t((p.y & 15) * 16),
        centered(2 * int8_t(r[0xbd])), centered(int8_t(r[0xcf])), flag(r[0xd8]),
        r[0xab], r[0xb4], r[0x3dd], scale(r[0xed], 32),
        flag(r[0x580]), flag(r[0x58c]), flag(r[0x3de]), scale(r[0x70a], 8),
        scale(r[0x22], 16), flag(r[0x552]), r[0x74d], r[0x75f],
        scale(r[0x5f1], 4), scale(r[0x5f0], 16), flag(r[0x41f]), flag(r[0x56d]),
        flag(r[0x6a4]), flag(r[0x729] == encounter), scale(r[wand], 32),
        r[0x602], r[0x603], r[0x604], r[0x605], r[0x606], r[0x15], r[0xfc],
        flag(previous & 1), flag(previous & 2), flag(previous & 16), flag(previous & 32),
        flag(previous & 64), flag(previous & 128),
    };
}

inline void nearby(const uint8_t *r, Point p, std::array<Item, objects> &out) {
    std::array<std::pair<int, Item>, 8> candidates;
    int count = 0;
    for (int i = 0; i < 8; ++i) {
        if (!r[state + i]) continue;
        auto at = object(r, i);
        int dx = at.x - p.x, dy = at.y - p.y;
        if (std::abs(dx) > 224 || std::abs(dy) > 200) continue;
        Item item = {centered(dx), centered(dy), centered(2 * int8_t(r[0xbe + i])),
                     centered(2 * int8_t(r[0xd0 + i])), r[id + i], scale(r[state + i], 32),
                     r[0x518 + i], r[0x520 + i]};
        candidates[count++] = {dx * dx + dy * dy, item};
    }
    // Equidistant objects were ordered lexicographically by their encoded bytes.
    std::partial_sort(candidates.begin(), candidates.begin() + std::min(count, objects), candidates.begin() + count);
    for (int i = 0; i < objects; ++i) {
        if (i < count) out[i] = candidates[i].second;
        else out[i].fill(128);
    }
}

inline void terrain(const CartridgeRam &bank, Point p, int last_page, View &out) {
    constexpr int width = 16, height = 27;
    int i = 0;
    for (int y = p.y / 16 - 6; y < p.y / 16 - 6 + rows; ++y) {
        for (int x = p.x / 16 - 2; x < p.x / 16 - 2 + columns; ++x) {
            int page = x / width;
            int tile = 0;
            if (x >= 0 && page < 15 && page <= last_page && y >= 0 && y < height)
                tile = bank[(page * height + y) * width + x % width];
            // Floor and wall thresholds differ per quadrant, including tile zero outside the room.
            int threshold = 0x1e94 + (tile >> 6);
            out[i++] = 85 * (tile >= bank[threshold]) + 170 * (tile >= bank[threshold + 4]);
        }
    }
}

inline Observation observe(const MarioSingleEnv &env, uint8_t previous) {
    const auto *r = env.ram_data();
    auto p = position(r);
    Observation result;
    result.player = player(r, p, previous);
    nearby(r, p, result.nearby);
    terrain(env.mapped_ram(), p, r[0x22], result.terrain);
    return result;
}

} // namespace smb3
