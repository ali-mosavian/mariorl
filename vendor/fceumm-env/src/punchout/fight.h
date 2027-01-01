#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace punchout {

enum Button : uint8_t { A = 1, B = 2, Select = 4, Start = 8, Up = 16, Down = 32, Left = 64, Right = 128 };
constexpr int stride = 10;
using Input = std::array<uint8_t, stride>;

constexpr Input tap(uint8_t pad, int duration = 6) {
    Input sequence{};
    for (int i = 0; i < duration; ++i) sequence[i] = pad;
    return sequence;
}

constexpr std::array moves = {
    tap(0), tap(A), tap(B), tap(Up | A), tap(Up | B), tap(Left), tap(Right), tap(Down),
    Input{Down, Down, 0, 0, Down, Down, Down, Down, 0, 0}, tap(Start),
    Input{A, 0, B, 0, A, 0, B, 0, A, 0},
};
constexpr int width = moves.size();

enum class Outcome : uint8_t { playing, won, lost, interval };

struct Fight {
    int opponent, round, hp, rival, down, knocked, hearts, stars, seconds, count;
    Outcome outcome;
    bool started;

    static Outcome result(const uint8_t *ram) {
        // Attract mode runs real bouts with its own inputs and health bars.
        if (ram[4] != 0xff) return Outcome::interval;
        // Decisions, technical knockouts and knockouts are pairs. Odd results are losses.
        if (ram[0] >= 0xf9 && ram[0] <= 0xfe) return ram[0] & 1 ? Outcome::lost : Outcome::won;
        return ram[0] == 1 ? Outcome::playing : Outcome::interval;
    }

    explicit Fight(const uint8_t *r)
        : opponent(r[1]), round(std::min<int>(r[6], 3)), hp(r[0x391]), rival(r[0x398]), down(r[0x3d0]), knocked(r[0x3d1]),
          hearts(r[0x323] * 10 + r[0x324]), stars(r[0x342]), seconds(r[0x302] * 60 + r[0x304] * 10 + r[0x305]),
          count(r[5]), outcome(result(r)), started(outcome == Outcome::playing && r[0x300] == 1) {}

    bool done() const { return outcome == Outcome::won || outcome == Outcome::lost; }
    bool ready() const { return started && count != 1; }
};

inline double reward(const Fight &before, const Fight &after) {
    if (after.outcome == Outcome::won) return 300;
    if (after.outcome == Outcome::lost) return -300;
    if (after.outcome != Outcome::playing || before.round != after.round) return 0;
    // Refills after the count are not fresh hits. A knockdown is not a win.
    double attack = std::max(0, before.rival - after.rival) + 60 * (after.knocked - before.knocked);
    double damage = std::max(0, before.hp - after.hp) + 60 * (after.down - before.down);
    return attack - 1.6 * damage + 5.0 * (after.stars - before.stars) + 0.75 * (after.hearts - before.hearts);
}

struct Region {
    int first, end;
};

// Fight state, boxer animations, controller edges and the scoreboard.
constexpr std::array regions = {
    Region{1, 7}, Region{0x18, 0x20}, Region{0x40, 0xc0}, Region{0xd2, 0xda},
    Region{0x300, 0x308}, Region{0x321, 0x325}, Region{0x342, 0x348},
    Region{0x391, 0x39f}, Region{0x3c9, 0x3d3},
};

constexpr int features() {
    int size = 0;
    for (const auto &r : regions) size += r.end - r.first;
    return size;
}

using Observation = std::array<uint8_t, features()>;

inline Observation observe(const uint8_t *ram) {
    Observation state;
    auto cursor = state.begin();
    for (const auto &r : regions) cursor = std::copy(ram + r.first, ram + r.end, cursor);
    return state;
}

} // namespace punchout
