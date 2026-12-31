#pragma once

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace mcts {

struct Stats {
    int visits = 0;
    double total = 0, peak = -std::numeric_limits<double>::infinity();

    double mean() const { return total / visits; }

    bool update(double score) {
        ++visits;
        total += score;
        if (score <= peak) return false;
        peak = score;
        return true;
    }
};

// A proposal has a stable slot. Ties are settled by expansion order, not slot number.
template <class Node, int Width> struct Branch : Stats {
    int count = 0;
    std::array<Node *, Width> children{};
    std::array<int, Width> order{};

    void attach(int slot, Node &child) {
        if (children.at(slot)) throw std::logic_error("Duplicate expansion");
        children[slot] = &child;
        order[count++] = slot;
    }

    template <class Score> int best(Score score) const {
        if (!count) throw std::logic_error("Empty search node");
        int slot = order[0];
        auto high = score(slot, *children[slot]);
        for (int i = 1; i < count; ++i) {
            int k = order[i];
            auto value = score(k, *children[k]);
            if (value > high) {
                high = value;
                slot = k;
            }
        }
        return slot;
    }

    template <class Choose> int untried(Choose &choice) const {
        std::array<int, Width> options;
        int n = 0;
        for (int i = 0; i < Width; ++i)
            if (!children[i]) options[n++] = i;
        int slot = choice(options.data(), n);
        if (slot < 0 || slot >= Width || children[slot]) throw std::invalid_argument("Invalid search choice");
        return slot;
    }

    int uct(double scale) const {
        double bonus = scale * std::sqrt(std::log(visits));
        return best([&](int, const Node &child) { return child.mean() + bonus / std::sqrt(child.visits); });
    }

    int puct(double scale, const double *prior) const {
        double bonus = scale * std::sqrt(visits);
        return best([&](int k, const Node &child) { return child.mean() + bonus * prior[k] / (1 + child.visits); });
    }
};

template <class Node, int Depth> struct Path {
    int length = 0;
    std::array<Node *, Depth + 1> nodes{};

    Node &leaf() const { return *nodes[length]; }
    void append(Node &child) { nodes.at(++length) = &child; }

    void backup(double score) const {
        for (int i = 0; i <= length; ++i) nodes[i]->update(score);
    }
};

} // namespace mcts
