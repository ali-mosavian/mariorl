#include "mario/repairs.h"
#include "mario/tree.h"

namespace mario {

static py::tuple indices(const int *slots, int n) {
    py::tuple result(n);
    for (int i = 0; i < n; ++i) result[i] = slots[i];
    return result;
}

class Planner {
    py::function draw, rng, burst, evaluate, motion, wait, update;
    py::object policy;

  public:
    const bool use_value;
    using Priors = py::array_t<double, py::array::c_style>;
    Priors priors;

    Planner(const py::object &rollouts, const py::object &trace, const py::function &burst)
        : draw(rollouts.attr("draw")), rng(rollouts.attr("rng")), burst(burst), evaluate(rollouts.attr("score")),
          motion(rollouts.attr("moving")), wait(rollouts.attr("waiting")), update(trace.attr("exploration").attr("update")),
          policy(rollouts.attr("policy")), use_value(rollouts.attr("use_value").cast<bool>()),
          priors(rollouts.attr("priors").cast<Priors>()) {
        if (priors.size() != width) throw std::invalid_argument("Invalid search priors");
        if (guided()) policy = policy.attr("action");
    }

    bool guided() const { return !policy.is_none(); }

    Proposal controls(const Slots &path) const {
        auto key = indices(path.slots.data(), path.length);
        return Proposal(path.slots[path.length - 1] ? py::none() : policy, rng(key), burst);
    }

    int untried(const Node &node) const { return draw(indices(node.order.data(), node.count)).cast<int>(); }
    int sample() const { return draw().cast<int>(); }
    bool moving(const Position &pos) const { return motion(pos.snap).cast<bool>(); }
    bool waiting(const Position &pos) const { return wait(pos.snap).cast<bool>(); }
    double score(const Position &pos) const { return evaluate(pos.snap).cast<double>(); }
    void record(const py::dict &counts) const { update(counts); }
};

struct Guide {
    py::function moves, score, rank;

    RouteInputs controls(const Position &pos) const { return RouteInputs(moves(pos.snap).cast<py::iterator>()); }
    double progress(const Position &pos) const { return score(pos.snap).cast<double>(); }
    double merit(const Position &pos, double value) const { return rank(pos.snap, value).cast<double>(); }
};

static py::object plan(MarioSingleEnv &env, const py::object &trace, const py::object &anchor,
                       const py::object &rollouts, const py::function &burst, int stalled) {
    Planner planner(rollouts, trace, burst);
    Simulator sim(env, trace, anchor);
    return Tree(sim, planner.priors.data(), planner.guided()).run(planner, stalled);
}

static py::object repair(MarioSingleEnv &env, const py::object &trace, const py::object &anchor,
                         const py::function &moves, const py::function &score, const py::function &rank,
                         bool narrow, int budget, int scale, double peak) {
    Guide guide{moves, score, rank};
    Simulator sim(env, trace, anchor);
    return grow(sim, guide, narrow, budget, scale, peak);
}

void bind(py::module_ &m) {
    auto module = m.def_submodule("mario");
    py::tuple controls(buttons.size());
    for (size_t i = 0; i < buttons.size(); ++i) controls[i] = buttons[i];
    module.attr("buttons") = controls;
    module.attr("frame_skip") = frame_skip;
    module.attr("chunk") = chunk;
    module.attr("width") = width;
    module.attr("depth") = depth;
    module.attr("simulations") = simulations;
    module.def("advance", &advance);
    module.def("terminal", &terminal);
    module.def("pipe_entrance", &pipe_entrance);
    module.def("plan", &plan);
    module.def("repair", &repair);
}

} // namespace mario
