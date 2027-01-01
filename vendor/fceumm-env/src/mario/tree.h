#pragma once

#include <deque>
#include <set>
#include <utility>

#include "../search/tree.h"
#include "proposals.h"

namespace mario {

constexpr int width = 7, depth = 3, simulations = 16;

struct Node : mcts::Branch<Node, width> {
    Position position;
    // Rollout suffixes share emulator work but join the tree only on expansion.
    std::array<Node *, width> cache{};
    std::optional<double> evaluation;
    bool live = false;

    explicit Node(Position position) : position(std::move(position)) {}
};

struct Slots {
    std::array<int, depth> slots{};
    int length = 0;
    bool mixed = false;

    void push(int slot) {
        slots.at(length++) = slot;
        mixed |= slot != 0;
    }
};

struct Exploration {
    int policy = 0, random = 0, mixed = 0, evaluations = 0, backups = 0;

    py::dict counts(const Node &root) const {
        py::dict stats;
        auto count = [&](const char *key, int n) {
            if (n) stats[key] = n;
        };
        count("rollout_policy", policy);
        count("rollout_random", random);
        count("mixed_paths", mixed);
        count("pure_policy_paths", simulations - mixed);
        count("value_evaluations", evaluations);
        count("value_backups", backups);
        std::set<std::string> moves;
        std::set<char> openings;
        for (auto *child : root.children) {
            if (!child) continue;
            const auto &pos = child->position;
            auto offset = root.position.length();
            auto move = PyBytes_AS_STRING(pos.actions.ptr()) + offset;
            moves.emplace(move, pos.length() - offset);
            openings.insert(*move);
        }
        stats["plans"] = 1;
        stats["distinct_sequences"] = moves.size();
        stats["varied_first_button"] = int(openings.size() > 1);
        return stats;
    }
};

class Tree {
    Simulator &sim;
    std::deque<Node> nodes;
    const double *prior;
    bool guided;
    Exploration stats;
    Node *win = nullptr;
    bool mixed_win = false;

    template <class Game> Node &follow(Node &parent, Slots &path, int slot, Game &game) {
        path.push(slot);
        auto &child = parent.cache.at(slot);
        if (!child) child = &nodes.emplace_back(sim.expand(parent.position, game.controls(path)));
        return *child;
    }

    template <class Game> void simulate(Game &game) {
        Slots path;
        mcts::Path<Node, depth> selected;
        selected.nodes[0] = &nodes.front();
        while (path.length < depth && !selected.leaf().position.done) {
            auto &parent = selected.leaf();
            if (parent.count == width) {
                int slot = parent.puct(1.41, prior);
                path.push(slot);
                selected.append(*parent.children[slot]);
            } else {
                int slot = game.untried(parent);
                auto &child = follow(parent, path, slot, game);
                parent.attach(slot, child);
                selected.append(child);
                break;
            }
        }
        auto *end = &selected.leaf();
        while (path.length < depth && !end->position.done) {
            int slot = guided && !path.mixed ? 0 : game.sample();
            end = &follow(*end, path, slot, game);
            ++(slot ? stats.random : stats.policy);
        }
        if (game.use_value && !end->position.done) {
            stats.evaluations += !end->evaluation;
            ++stats.backups;
        }
        if (!end->evaluation) end->evaluation = game.score(end->position);
        sim.record(end->position, *end->evaluation);
        selected.backup(*end->evaluation);
        stats.mixed += path.mixed;
        if (!end->position.done) selected.nodes[1]->live = true;
        if (!end->position.won) return;
        auto key = [](bool mixed, Node *node) { return std::make_pair(mixed, node->position.length()); };
        if (!win || (guided && key(path.mixed, end) < key(mixed_win, win))) {
            win = end;
            mixed_win = path.mixed;
        }
    }

    template <class Game> Node *preview(Game &game) const {
        const auto &root = nodes.front();
        auto *first = root.children[0];
        auto *node = first;
        for (int i = 1; i < depth && node; ++i) node = node->cache[0];
        if (!node || node->position.done) return nullptr;
        if (game.waiting(first->position)) return first;
        for (node = first; node; node = node->cache[0])
            if (game.moving(node->position)) return first;
        return nullptr;
    }

  public:
    Tree(Simulator &sim, const double *prior, bool guided) : sim(sim), prior(prior), guided(guided) {
        nodes.emplace_back(sim.root);
    }

    template <class Game> py::object run(Game &game, int stalled) {
        for (int i = 0; i < simulations; ++i) simulate(game);
        auto &root = nodes.front();
        if (guided) game.record(stats.counts(root));
        if (win) return win->position.snap;
        if (guided)
            if (auto *safe = preview(game)) return safe->position.snap;

        auto key = [&](const Node &n) -> std::pair<double, double> {
            if (guided && stalled >= 2) return {n.mean(), n.visits};
            return {n.visits, n.mean()};
        };
        Node *best = nullptr;
        for (int i = 0; i < root.count; ++i) {
            auto *child = root.children[root.order[i]];
            if (child->live && (!best || key(*child) > key(*best))) best = child;
        }
        return best ? best->position.snap : py::none();
    }
};

} // namespace mario
