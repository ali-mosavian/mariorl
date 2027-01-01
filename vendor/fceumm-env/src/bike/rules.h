#pragma once

#include <cstdint>

namespace bike {

constexpr int period = 16, hold = 4;
constexpr int width = 9, depth = 3, simulations = 16, teacher_depth = 5;
static_assert(depth >= 2 && simulations >= width && period % hold == 0);
// The root and each opening occur once. Later visits can add one state
// per remaining depth, excluding the terminal leaf.
constexpr int max_states = 1 + width + (depth - 2) * simulations;
constexpr int coast = 23;
constexpr double exploration = 18;
constexpr double finish_speed = 3.25;
constexpr double drop_cost = 4;

// Stored in the training data. A finish is split by rank after the results screen.
enum class End : uint8_t { live, crash, overheat, finish };
enum class Outcome : uint8_t { cutoff, crash, overheat, first, lower };

inline int velocity(const uint8_t *r) {
    return 256 * r[0x94] + r[0x90];
}

inline int throttle(const uint8_t *r) {
    const int heat = r[0x3b6];
    return !r[0xb0] && heat < 30 && (heat < 25 || velocity(r) < 3 * 256) ? 2 : 1;
}

struct Progress {
    double gain;
    End end;

    Outcome outcome(int rank) const {
        if (end == End::finish) return rank == 1 ? Outcome::first : Outcome::lower;
        return Outcome(end);
    }
};

inline Progress score_move(const uint8_t *r, double penalty, int remaining, int scroll, int frames) {
    double distance = (r[0x12] - scroll) & 255;
    if (r[0x52]) return {distance + (remaining * period - frames) * finish_speed - penalty, End::finish};
    if (r[0x98] || r[0x9c]) return {distance - penalty - 110, End::crash};
    if (r[0x3e0]) return {distance - penalty - 110, End::overheat};
    return {distance - penalty, End::live};
}

inline double score(double reward, const uint8_t *ram, bool finished) {
    return reward + coast * (finished ? finish_speed : velocity(ram) / 256.);
}

struct Evaluation {
    double score;
    double utility;
};

struct Rewards {
    double scale, first, clean_first;

    Evaluation evaluate(Outcome end, double reward, const uint8_t *ram, bool clean, double value) const {
        bool finished = end == Outcome::first || end == Outcome::lower;
        double progress = score(reward, ram, finished);
        double utility = progress;
        switch (end) {
        case Outcome::cutoff:
            utility += scale * (value - 0.75);
            break;
        case Outcome::first:
            utility += 80 * (clean ? clean_first : first);
            break;
        case Outcome::lower:
            utility -= 25;
            break;
        default:
            break;
        }
        return {progress, utility};
    }
};

} // namespace bike
