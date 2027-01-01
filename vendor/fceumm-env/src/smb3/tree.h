#pragma once

#include <deque>
#include <vector>

#include "../search/tree.h"
#include "proposals.h"
#include "transitions.h"

namespace smb3 {

constexpr int depth = 3, simulations = 16;

struct Node : mcts::Branch<Node, width> {
    py::object position;
    Cursor cursor;
    Proposals proposals;
    bool terminal = false;

    int first_untried() const {
        for (int i = 0; i < width; ++i)
            if (!children[i]) return i;
        throw std::logic_error("Fully expanded search node");
    }
};

using Path = mcts::Path<Node, depth>;

struct Trial {
    Path path;
    double score;
    bool win, stalled;

    auto recovery_score() const { return std::make_pair(path.nodes[1]->mean(), score); }
};

struct Counts {
    int policy = 0, explore = 0;
    bool follow = false, repair = false;
};

class Tree {
    std::deque<Node> nodes;
    std::array<double, width> prior;
    Counts counts;
    bool guided;

    template <class Game> Trial simulate(Game &game, bool preview) {
        Trial trial{};
        auto &path = trial.path;
        path.nodes[0] = &nodes.front();
        bool rollout = false;
        while (path.length < depth && !path.leaf().terminal) {
            auto &parent = path.leaf();
            if (!parent.count) parent.proposals = game.propose(parent.position);
            int k;
            if (preview) k = 0;
            else if (rollout) k = game.sample();
            else if (parent.count < width) k = parent.first_untried();
            else k = parent.puct(1.4, prior.data());
            if (!parent.children.at(k)) {
                auto &child = nodes.emplace_back();
                game.expand(parent, k, child);
                parent.attach(k, child);
                rollout = true;
            }
            path.append(*parent.children[k]);
            if (guided) ++(k ? counts.explore : counts.policy);
        }
        game.evaluate(nodes.front().position, trial);
        path.backup(trial.score);
        return trial;
    }

  public:
    Tree(py::object root, bool guided, Cursor cursor) : nodes(1), guided(guided) {
        nodes.front().position = std::move(root);
        nodes.front().cursor = std::move(cursor);
        prior.fill((guided ? 0.5 : 1.) / width);
        if (guided) prior[0] += 0.5;
    }

    template <class Game> auto run(Game &game, int budget, bool repair_stall, bool rank_wins) {
        if (budget <= 0) throw std::invalid_argument("Search needs a positive simulation budget");
        std::vector<Trial> trials;
        int winner = -1;
        bool follow = false;
        for (int i = 0; i < budget; ++i) {
            bool preview = guided && i == 0;
            auto &trial = trials.emplace_back(simulate(game, preview));
            if (trial.win) {
                if (!rank_wins) return game.choose(trial, true, counts);
                if (winner < 0 || trial.score > trials[winner].score) winner = i;
            }
            if (preview) follow = !trial.path.leaf().terminal && !(repair_stall && trial.stalled);
        }
        if (winner >= 0) return game.choose(trials[winner], true, counts);
        if (follow) {
            counts.follow = true;
            return game.choose(trials.front(), false, counts);
        }
        // Root means keep changing until the last backup. A safe repair may
        // require the entire sequence before handing control back to the policy.
        const Trial *repair = nullptr, *best = &trials.front();
        for (const auto &trial : trials) {
            if (trial.score > best->score) best = &trial;
            if (guided && !trial.path.leaf().terminal && (!repair || trial.recovery_score() > repair->recovery_score()))
                repair = &trial;
        }
        counts.repair = repair != nullptr;
        return game.choose(repair ? *repair : *best, counts.repair, counts);
    }
};

} // namespace smb3
