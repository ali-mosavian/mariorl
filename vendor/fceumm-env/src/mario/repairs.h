#pragma once

#include <deque>
#include <vector>

#include "../search/tree.h"
#include "proposals.h"

namespace mario {

struct Repair : mcts::Stats {
    Position position;
    Repair *parent;
    std::vector<Repair *> children;
    double progress;
    int stale = 0;

    Repair(Position position, Repair *parent, double progress)
        : position(std::move(position)), parent(parent), progress(progress) {}

    void backup(double score) {
        for (auto *node = this; node; node = node->parent)
            node->stale = node->update(score) ? 0 : node->stale + 1;
    }

    Repair *select(bool narrow) {
        auto *node = this;
        while (!node->children.empty()) {
            int width = int(std::log2(node->visits));
            int limit = narrow ? std::min(20, 1 + width) : std::min(48, 2 + width + int(std::sqrt(node->stale) / 4));
            if (int(node->children.size()) < limit) break;
            double log_n = std::log(node->visits);
            double high = -std::numeric_limits<double>::infinity();
            Repair *best = nullptr;
            for (auto *child : node->children) {
                if (child->position.done) continue;
                double ucb = child->mean() + 5.5 * std::sqrt(log_n / child->visits);
                double score = 0.8 * child->peak + 0.2 * ucb - (narrow ? 0.25 : 0.33) * std::log1p(child->stale);
                if (score > high) {
                    high = score;
                    best = child;
                }
            }
            if (!best) break;
            node = best;
        }
        return node;
    }
};

template <class Guide>
py::object grow(Simulator &sim, Guide &guide, bool narrow, int budget, int scale, double peak) {
    if (scale <= 0) throw std::invalid_argument("Invalid search score scale");
    std::deque<Repair> nodes;
    auto &root = nodes.emplace_back(sim.root, nullptr, guide.progress(sim.root));
    auto *best = &root;
    for (int i = 0; i < budget; ++i) {
        auto *node = root.select(narrow);
        for (int j = 0; j < 2; ++j) {
            auto end = sim.expand(node->position, guide.controls(node->position));
            double score = guide.progress(end);
            auto &child = nodes.emplace_back(std::move(end), node, score);
            node->children.push_back(&child);
            node = &child;
            double merit = guide.merit(child.position, score);
            if (merit > peak) {
                peak = merit;
                best = node;
            }
            if (child.position.done) break;
        }
        auto &end = node->position;
        double value = node->progress / scale;
        if (end.won) value = 600.;
        else if (end.done) value = node->parent->progress / scale - 0.85;
        node->backup(value);
        sim.record(end, value);
        if (end.won) return end.snap;
    }
    return best->position.snap;
}

} // namespace mario
