#include "smb3/simulation.h"
#include "smb3/tree.h"
#include <pybind11/native_enum.h>

namespace smb3 {

static py::tuple point(Point p) {
    return py::make_tuple(p.x, p.y);
}

static py::tuple scene(const MarioSingleEnv &env) {
    const auto *r = env.ram_data();
    auto p = position(r);
    auto bank = env.mapped_ram();
    auto slot = target(r, bank);
    py::object goal = py::none();
    bool pickup = false;
    if (slot >= 0) {
        goal = point(object(r, slot));
        pickup = r[id + slot] == chest || r[id + slot] == orb || r[wand];
    }
    uint8_t room[] = {bank[0x1eb9], bank[0x1eba]};
    return py::make_tuple(p.x, p.y, word(r, 0xfd, 0x12), py::bytes(reinterpret_cast<char *>(room), sizeof(room)),
                          bool(r[0x580]), bool(r[0x58c] || r[0x3de]), !r[0xd8], (r[0x22] + 1) * 256, goal, pickup);
}

class Course {
    Simulator sim;
    Continuation &continuation;
    const int stride;
    py::function proposals, edge, visit, random, range;

  public:
    Course(MarioSingleEnv &env, bool render, const py::object &rollouts, Continuation &continuation)
        : sim(env, render, rollouts.attr("actor")), continuation(continuation),
          stride(rollouts.attr("stride").cast<int>()),
          proposals(rollouts.attr("proposals")), edge(rollouts.attr("edge")), visit(rollouts.attr("visit")),
          random(rollouts.attr("rng").attr("random")),
          range(rollouts.attr("rng").attr("randrange")) {}

    bool guided() const { return sim.guided(); }

    Proposals propose(const py::object &position) const {
        return decode_proposals(proposals(position).cast<py::list>(), guided());
    }

    int sample() const {
        if (guided() && random().cast<double>() < 0.65) return 0;
        return range(width).cast<int>();
    }

    void expand(Node &parent, int slot, Node &child) {
        auto &start = parent.position;
        auto root = start.attr("snapshot").cast<Snapshot>();
        child.cursor = parent.cursor;
        auto segment = sim.advance(parent.proposals.at(slot), root, start.attr("previous").cast<uint8_t>(), child.cursor);
        child.terminal = segment.end != Signal::play;
        child.position = edge(start, segment.data(), segment.controls(), segment.end);
    }

    void evaluate(const py::object &start, Trial &trial) const {
        auto result = visit(start, trial.path.leaf().position).cast<py::tuple>();
        trial.score = result[0].cast<double>();
        trial.win = result[1].cast<bool>();
        trial.stalled = result[2].cast<bool>();
    }

    py::tuple choose(const Trial &trial, bool entire, const Counts &counts) {
        py::dict stats;
        if (counts.policy) stats["policy"] = counts.policy;
        if (counts.explore) stats["explore"] = counts.explore;
        if (counts.follow) stats["follow"] = 1;
        if (counts.repair) stats["repairs"] = 1;
        const auto &path = trial.path;
        int n = entire ? path.length : std::clamp(stride, 1, path.length);
        const auto &chosen = *path.nodes[n];
        if (chosen.cursor) continuation.keep(chosen.cursor, chosen.position.attr("snapshot").cast<Snapshot>());
        py::tuple pads(n);
        for (int i = 0; i < n; ++i) pads[i] = path.nodes[i + 1]->position.attr("pads");
        return py::make_tuple(chosen.position, pads, !path.leaf().terminal || trial.win, stats);
    }
};

class Planner {
    MarioSingleEnv &env;
    Continuation continuation;

  public:
    explicit Planner(MarioSingleEnv &env) : env(env) {}

    py::tuple plan(bool render, const py::object &root, const py::object &rollouts, int budget, bool repair_stall) {
        Cursor start;
        if (!render)
            start = continuation.resume(root.attr("snapshot").cast<Snapshot>(), root.attr("previous").cast<uint8_t>());
        Course course(env, render, rollouts, continuation);
        const bool rank_wins = py::getattr(rollouts, "rank_wins", py::bool_(false)).cast<bool>();
        return Tree(root, course.guided(), std::move(start)).run(course, budget, repair_stall, rank_wins);
    }
};

void bind(py::module_ &m) {
    auto module = m.def_submodule("smb3");
    module.attr("frame_skip") = frame_skip;
    module.attr("encounter") = encounter;
    module.attr("chunk") = chunk;
    module.attr("width") = width;
    module.attr("depth") = depth;
    module.attr("simulations") = simulations;
    py::class_<Planner>(module, "Planner")
        .def(py::init<MarioSingleEnv &>(), py::keep_alive<1, 2>())
        .def("plan", &Planner::plan);
    module.attr("inputs") = int(sizeof(Observation));
    py::native_enum<Signal>(module, "Signal", "enum.IntEnum")
        .value("PLAY", Signal::play)
        .value("DEATH", Signal::death)
        .value("EXIT", Signal::exit)
        .finalize();
    module.def("signal", &signal);
    module.def("scene", &scene);
    module.def("position", [](const py::array_t<uint8_t, py::array::c_style> &ram) {
        if (ram.size() != NES_RAM_SIZE) throw std::invalid_argument("Incomplete NES RAM");
        return point(position(ram.data()));
    });
    module.def("observe", [](const MarioSingleEnv &env, uint8_t previous) { return observe(env, previous).bytes(); });
}

} // namespace smb3
