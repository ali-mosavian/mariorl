#include "bike/inputs.h"
#include "bike/ledger.h"
#include "bike/teacher.h"
#include <pybind11/native_enum.h>

namespace bike {

using Vector = py::array_t<double, py::array::c_style | py::array::forcecast>;

static const uint8_t *bytes(const py::bytes &s) {
    return reinterpret_cast<const uint8_t *>(PyBytes_AS_STRING(s.ptr()));
}

static const uint8_t *observation(const Observation &a) {
    if (a.size() != NES_RAM_SIZE) throw std::invalid_argument("Incomplete NES RAM");
    return a.data();
}

static py::tuple segment(MarioSingleEnv &sim, const py::bytes &state, const py::bytes &pads, int slowdown) {
    auto length = PyBytes_GET_SIZE(pads.ptr());
    if (!length || length > period || slowdown < 1) throw std::invalid_argument("Invalid steering segment");
    Step result;
    run(sim, state, bytes(pads), length, slowdown, result);
    return result.pack();
}

static py::tuple play(Simulator &sim, const py::bytes &state, const py::bytes &pads, double penalty, int remaining,
                      int scroll) {
    if (PyBytes_GET_SIZE(pads.ptr()) != period) throw std::invalid_argument("Expected one steering move");
    auto move = sim.advance(state, bytes(pads));
    auto progress = move.score(penalty, remaining, scroll);
    int rank = move.last->rank;
    return py::make_tuple(move.last->pack(), rank, progress.gain, int(progress.outcome(rank)), move.clean);
}

static void evaluate(const py::function &model, const Path *paths, int first, int stop, double *values) {
    int live = 0;
    for (int i = first; i < stop; ++i) live += paths[i].leaf().outcome == Outcome::cutoff;
    if (!live) return;
    Observation batch({live, NES_RAM_SIZE});
    int k = 0;
    for (int i = first; i < stop; ++i) {
        const auto &leaf = paths[i].leaf();
        if (leaf.outcome == Outcome::cutoff) std::memcpy(batch.mutable_data(k++), leaf.ram(), NES_RAM_SIZE);
    }
    py::list estimates = model(batch);
    if (int(estimates.size()) != live) throw std::runtime_error("Missing continuation values");
    k = 0;
    for (int i = first; i < stop; ++i)
        if (paths[i].leaf().outcome == Outcome::cutoff) values[i] = estimates[k++].cast<double>();
}

struct Choose {
    const py::function &choice;

    int operator()(const int *options, int n) const {
        py::list items;
        for (int i = 0; i < n; ++i) items.append(options[i]);
        return choice(items).cast<int>();
    }
};

static Actions controls(const py::bytes &pads, const Vector &penalties) {
    if (PyBytes_GET_SIZE(pads.ptr()) != 2 * width * period || penalties.size() != width)
        throw std::invalid_argument("Invalid steering input");
    return {bytes(pads), penalties.data()};
}

static py::tuple teacher(MarioSingleEnv &env, const py::bytes &pads, const Vector &penalties,
                         const py::function &choice, int budget) {
    py::list branches;
    auto record = [&](const Ride &ride, int depth, double result) {
        py::tuple path(ride.length);
        for (int i = 0; i < ride.length; ++i)
            path[i] = py::make_tuple(ride.inputs[i].pad, ride.inputs[i].steer);
        branches.append(py::make_tuple(path, depth, result, ride.end));
    };
    auto move = teach(env, controls(pads, penalties), budget, Choose{choice}, record);
    return py::make_tuple(py::make_tuple(move.pad, move.steer), branches);
}

static py::list search(Simulator &sim, const py::bytes &pads, const Vector &penalties, const py::bytes &snapshot,
                       const Observation &ram, bool clean, int pad, const Vector &prior, const py::function &choice,
                       const py::function &model, double scale, double win, double clean_win, Ledger &log, int step) {
    if (pad < 1 || pad > 2 || prior.size() != width) throw std::invalid_argument("Invalid search root");
    if (step < 0 || step >= log.visits.shape(0) || *log.visits.data(step, 0) ||
        log.size + max_states > log.states.shape(0))
        throw std::invalid_argument("Expected a fresh MCTS record");

    auto start = std::make_shared<Step>();
    start->state = snapshot;
    std::memcpy(start->ram.data(), observation(ram), NES_RAM_SIZE);
    Tree tree(sim, controls(pads, penalties), start, clean, log.horizon);
    auto estimate = [&](const Path *paths, int first, int stop, double *values) {
        evaluate(model, paths, first, stop, values);
    };
    auto record = [&](int trial, const Path &path, double value, const Evaluation &evaluation) {
        log.record(step, trial, path, value, evaluation);
    };
    tree.run(pad, prior.data(), {scale, win, clean_win}, Choose{choice}, estimate, record);

    py::list peaks;
    for (int i = 0; i < width; ++i) {
        const auto &child = *tree.root().children[i];
        *log.visits.mutable_data(step, i) = child.visits;
        peaks.append(child.peak);
    }
    return peaks;
}

void bind(py::module_ &m, py::class_<MarioSingleEnv> &console) {
    console.def("bike_segment", &segment);
    m.def("bike_inputs", &inputs, py::arg("ram").noconvert(), py::arg("course"));
    auto module = m.def_submodule("bike");
    module.attr("rider_features") = rider_features;
    module.attr("rival_features") = int(std::tuple_size_v<Rival>);
    module.attr("road_cells") = lanes * columns;
    module.attr("period") = period;
    module.attr("depth") = depth;
    module.attr("teacher_depth") = teacher_depth;
    module.def("teacher", &teacher);
    module.attr("simulations") = simulations;
    module.attr("finish_speed") = finish_speed;
    module.attr("coast") = coast;
    module.attr("exploration") = exploration;
    py::native_enum<End>(module, "End", "enum.IntEnum")
        .value("LIVE", End::live)
        .value("CRASH", End::crash)
        .value("OVERHEAT", End::overheat)
        .value("FINISH", End::finish)
        .finalize();
    py::native_enum<Outcome>(module, "Outcome", "enum.IntEnum")
        .value("CUTOFF", Outcome::cutoff)
        .value("CRASH", Outcome::crash)
        .value("OVERHEAT", Outcome::overheat)
        .value("FIRST", Outcome::first)
        .value("LOWER", Outcome::lower)
        .finalize();
    module.def("score", [](double reward, const Observation &ram, bool finished) {
        return score(reward, observation(ram), finished);
    });
    module.def("throttle", [](const Observation &ram) { return throttle(observation(ram)); });
    module.def("score_move", [](const Observation &ram, double penalty, int remaining, int scroll, int frames) {
        auto result = score_move(observation(ram), penalty, remaining, scroll, frames);
        return py::make_tuple(result.gain, int(result.end));
    });
    PYBIND11_NUMPY_DTYPE(ShortTrace, inputs, score, value, utility, clean_first);
    PYBIND11_NUMPY_DTYPE(FullTrace, inputs, score, value, utility, clean_first);
    py::class_<Ledger>(module, "Ledger")
        .def(py::init([](int n, int horizon) {
            if (n <= 0 || n > INT32_MAX / max_states) throw std::invalid_argument("Invalid race length");
            if (horizon != 2 && horizon != depth) throw std::invalid_argument("Invalid search depth");
            return Ledger(n, horizon);
        }), py::arg("length"), py::arg("horizon") = depth)
        .def_readonly("states", &Ledger::states)
        .def_readonly("outcomes", &Ledger::outcomes)
        .def_readonly("ranks", &Ledger::ranks)
        .def_readonly("trace", &Ledger::trace)
        .def_readonly("indices", &Ledger::indices)
        .def_readonly("values", &Ledger::values)
        .def_readonly("visits", &Ledger::visits)
        .def_readonly("size", &Ledger::size);
    py::class_<Simulator>(module, "Simulator")
        .def(py::init<py::object, int, py::function, py::function>())
        .def("reuse_clean", [](const Simulator &sim, MarioSingleEnv &live, const py::bytes &pads) {
            return PyBytes_GET_SIZE(pads.ptr()) == period && sim.reuse_clean(live, bytes(pads));
        })
        .def("play", &play)
        .def("search", &search);
}

} // namespace bike
