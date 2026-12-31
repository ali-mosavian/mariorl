#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "simulation.h"

namespace bike {

struct Node {
    StepRef position;
    int index = -1, pad = 0, steer = 0, visits = 0, count = 0;
    bool clean = true;
    Outcome outcome = Outcome::cutoff;
    double reward = 0, total = 0, peak = -std::numeric_limits<double>::infinity();
    std::array<Node *, width> children{}, order{};

    const uint8_t *ram() const { return position->ram.data(); }

    void update(double utility) {
        ++visits;
        total += utility;
        peak = std::max(peak, utility);
    }

    template <class Choose> int select(Choose &choice, const double *prior = nullptr) const {
        if (!prior && count < std::min(width, 1 + int(std::ceil(std::sqrt(visits))))) {
            std::array<int, width> options;
            int n = 0;
            for (int i = 0; i < width; ++i)
                if (!children[i]) options[n++] = i;
            int steer = choice(options.data(), n);
            if (steer < 0 || steer >= width || children[steer]) throw std::invalid_argument("Invalid steering choice");
            return steer;
        }
        // Strict comparison and insertion order keep the original tie break.
        double bonus = prior ? 46 * std::sqrt(visits) : exploration * std::sqrt(std::log(visits));
        double best = -std::numeric_limits<double>::infinity();
        int steer = 0;
        for (int i = 0; i < count; ++i) {
            const auto &child = *order[i];
            double score = child.total / child.visits +
                           (prior ? bonus * prior[child.steer] / (1 + child.visits) : bonus / std::sqrt(child.visits));
            if (score > best) {
                best = score;
                steer = child.steer;
            }
        }
        return steer;
    }
};

struct Path {
    int length = 0;
    Node *nodes[depth + 1];
    Node &leaf() const { return *nodes[length]; }
};

struct Actions {
    const uint8_t *pads;
    const double *penalties;

    const uint8_t *controls(int pad, int steer) const { return pads + ((pad - 1) * width + steer) * period; }
};

class Tree {
    Simulator &sim;
    Actions actions;
    int horizon;
    std::array<Node, 1 + depth * simulations> nodes;
    int used = 1;

    Node &expand(Node &parent, int pad, int steer, int remaining) {
        auto &child = nodes.at(used++);
        parent.children[steer] = parent.order[parent.count++] = &child;
        auto move = sim.advance(parent.position->state, actions.controls(pad, steer));
        auto progress = move.score(actions.penalties[steer], remaining, parent.ram()[0x12]);
        child.position = move.last;
        child.pad = pad;
        child.steer = steer;
        child.clean = parent.clean && move.clean;
        child.reward = parent.reward + progress.gain;
        child.outcome = progress.outcome(move.last->rank);
        return child;
    }

    template <class Choose> void rollout(Path &path, int pad, int opening, bool matched, Choose &choose) {
        path.nodes[0] = &root();
        for (int j = 0; j < horizon && path.leaf().outcome == Outcome::cutoff; ++j) {
            Node &parent = path.leaf();
            int steer = opening;
            if (j) steer = matched || !parent.count ? 0 : parent.select(choose);
            Node *child = parent.children[steer];
            if (!child) child = &expand(parent, j ? throttle(parent.ram()) : pad, steer, horizon - j);
            path.nodes[++path.length] = child;
        }
    }

  public:
    Tree(Simulator &sim, Actions actions, StepRef start, bool clean, int horizon)
        : sim(sim), actions(actions), horizon(horizon) {
        root().position = std::move(start);
        root().clean = clean;
    }
    Node &root() { return nodes.front(); }

    template <class Choose, class Estimate, class Record>
    void run(int pad, const double *prior, const Rewards &rewards, Choose choose, Estimate estimate, Record record) {
        Path paths[simulations];
        // Evaluate all openings under matched neutral continuations, then
        // back up each subsequent visit before choosing the next one.
        for (int first = 0; first < simulations;) {
            int stop = first ? first + 1 : width;
            for (int i = first; i < stop; ++i) {
                int steer = first ? root().select(choose, prior) : i;
                rollout(paths[i], pad, steer, first == 0, choose);
            }
            double values[simulations] = {};
            estimate(paths, first, stop, values);
            for (int i = first; i < stop; ++i) {
                auto &path = paths[i];
                auto &leaf = path.leaf();
                auto result = rewards.evaluate(leaf.outcome, leaf.reward, leaf.ram(), leaf.clean, values[i]);
                record(i, path, values[i], result);
                for (int j = 0; j <= path.length; ++j) path.nodes[j]->update(result.utility);
            }
            first = stop;
        }
    }
};

} // namespace bike
