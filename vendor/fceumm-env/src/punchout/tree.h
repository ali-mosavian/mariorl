#pragma once

#include "../mario_single_env.h"
#include "../search/tree.h"
#include "fight.h"

#include <deque>
#include <random>

namespace punchout {

constexpr int max_depth = 20;

struct Node : mcts::Branch<Node, width> {
    int id, move, depth;
    Fight fight;
    py::bytes snapshot;
    Observation state;
    double score;

    Node(int id, int move, int depth, MarioSingleEnv &env, double score)
        : id(id), move(move), depth(depth), fight(env.ram_data()), snapshot(env.search_state()),
          state(observe(env.ram_data())), score(score) {}
};

struct Visit {
    int parent, child;
    double gain;
};

class Search {
    MarioSingleEnv &env;
    std::mt19937 rng;
    const int horizon;
    std::deque<Node> nodes;

    int pick(Node &node) {
        if (node.count == width) return node.uct(16.0);
        auto choose = [this](const int *options, int count) {
            return options[std::uniform_int_distribution<int>(0, count - 1)(rng)];
        };
        return node.untried(choose);
    }

    Node &expand(Node &parent, int action) {
        env.load_search_state(parent.snapshot);
        for (auto pad : moves[action]) {
            env.emulate_frame(pad);
            if (Fight::result(env.ram_data()) != Outcome::playing) break;
        }
        auto &child = nodes.emplace_back(int(nodes.size()), action, parent.depth + 1, env, parent.score);
        double gain = reward(parent.fight, child.fight);
        child.score += gain * std::pow(0.98, parent.depth);
        parent.attach(action, child);
        edges.push_back({parent.id, child.id, gain});
        return child;
    }

  public:
    using Path = mcts::Path<Node, max_depth>;
    std::vector<Visit> edges;
    std::vector<int> leaves;

    Search(MarioSingleEnv &env, int seed, int depth) : env(env), rng(seed), horizon(depth) {
        if (depth < 1 || depth > max_depth) throw std::invalid_argument("Invalid search depth");
        nodes.emplace_back(0, -1, 0, env, 0);
        if (!nodes.front().fight.ready()) throw std::invalid_argument("Search requires an active bout");
    }

    Path simulate() {
        Path path;
        path.nodes[0] = &nodes.front();
        while (path.length < horizon && path.leaf().fight.ready()) {
            auto &parent = path.leaf();
            int action = pick(parent);
            auto *next = parent.children[action];
            path.append(next ? *next : expand(parent, action));
        }
        leaves.push_back(path.leaf().id);
        path.backup(path.leaf().score);
        return path;
    }

    const Node &at(int id) const { return nodes.at(id); }
    void restore() { env.load_search_state(nodes.front().snapshot); }
};

} // namespace punchout
