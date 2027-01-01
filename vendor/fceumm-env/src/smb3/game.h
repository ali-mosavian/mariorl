#pragma once

#include "../mario_single_env.h"

namespace smb3 {

constexpr int frame_skip = 4;
constexpr int encounter = 15, wand = 0x7bd;
constexpr int chest = 0x52, orb = 0x4a, state = 0x661, id = 0x671;

struct Point {
    int x, y;
};

inline int word(const uint8_t *r, int lo, int hi) {
    return r[lo] | (r[hi] << 8);
}

inline Point position(const uint8_t *r) {
    return {word(r, 0x90, 0x75), word(r, 0xa2, 0x87)};
}

inline Point object(const uint8_t *r, int i) {
    return {word(r, 0x91 + i, 0x76 + i), word(r, 0xa3 + i, 0x88 + i)};
}

inline int target(const uint8_t *r, const CartridgeRam &bank) {
    // Multi-hit actors own the hit counters in cartridge RAM. Their slot can turn into a pickup.
    const bool arena = r[0x729] == encounter && r[0x22] == 0;
    for (int i = 0; i < 5; ++i)
        if (r[state + i] == 2 && (bank[0x1cf6 + i] || arena)) return i;
    return -1;
}

enum class Signal { play, death, exit };

inline Signal signal(const MarioSingleEnv &env) {
    const auto *r = env.ram_data();
    if (r[0xf1] || (r[0x14] && r[0x713])) return Signal::death;
    if (r[0x14]) return Signal::exit;
    if (!r[0x5f3]) return Signal::play;
    // The third card can start the bonus sequence without setting the run-off timer.
    if ((r[0x729] == encounter && r[0x5f3] == 2) || r[wand] >= 3 || (env.mapped_ram()[0x1974] & 0x80))
        return Signal::exit;
    for (int i = 0; i < 5; ++i)
        if (r[state + i] && r[id + i] == orb && r[0x9a + i]) return Signal::exit;
    return Signal::play;
}

} // namespace smb3
