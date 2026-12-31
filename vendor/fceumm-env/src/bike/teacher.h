#pragma once

#include <deque>

#include "../search/tree.h"
#include "simulation.h"

namespace bike {

struct Stroke {
    int pad, steer;
};

struct Ride {
    std::array<Stroke, teacher_depth> inputs;
    int length = 0;
    double reward = 0;
    End end = End::live;

    bool live() const { return end == End::live && length < teacher_depth; }

    void advance(MarioSingleEnv &env, Actions actions, int steer) {
        const auto *r = env.ram_data();
        int pad = throttle(r), scroll = r[0x12];
        int frames = play_inputs(env, actions.controls(pad, steer), period, [](const uint8_t *) {});
        auto result = score_move(r, actions.penalties[steer], teacher_depth - length, scroll, frames);
        inputs[length++] = {pad, steer};
        reward += result.gain;
        end = result.end;
    }
};

struct Trial : mcts::Branch<Trial, width> {
    py::bytes state;
    Ride ride;
};

// Expand one edge per visit. The neutral suffix estimates the new edge and is
// recorded for training, but it does not count towards future UCT selection.
template <class Choose, class Record>
Stroke teach(MarioSingleEnv &env, Actions actions, int budget, Choose choose, Record record) {
    if (budget <= 0) throw std::invalid_argument("Search needs a positive simulation budget");
    std::deque<Trial> tree(1);
    auto &root = tree.front();
    root.state = env.search_state();
    try {
        for (int i = 0; i < budget; ++i) {
            mcts::Path<Trial, teacher_depth> path;
            path.nodes[0] = &root;
            while (path.leaf().ride.live() && path.leaf().count == width) {
                auto &tip = path.leaf();
                path.append(*tip.children[tip.uct(exploration)]);
            }
            auto &parent = path.leaf();
            env.load_search_state(parent.state);
            Ride ride = parent.ride;
            if (ride.live()) {
                int steer = !path.length || !parent.count ? parent.count : parent.untried(choose);
                ride.advance(env, actions, steer);
                auto &child = tree.emplace_back();
                child.state = env.search_state();
                child.ride = ride;
                parent.attach(steer, child);
                path.append(child);
            }
            while (ride.live()) ride.advance(env, actions, 0);
            double result = score(ride.reward, env.ram_data(), ride.end == End::finish);
            record(ride, path.length, result);
            path.backup(result);
        }
    } catch (...) {
        env.load_search_state(root.state);
        throw;
    }
    env.load_search_state(root.state);
    int slot = root.best([](int, const Trial &child) { return child.peak; });
    return root.children[slot]->ride.inputs[0];
}

} // namespace bike
