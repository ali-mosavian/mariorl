#include "punchout/tree.h"
#include <pybind11/native_enum.h>

namespace punchout {

static py::bytes encode(const Observation &state) {
    return py::bytes(reinterpret_cast<const char *>(state.data()), state.size());
}

static py::tuple trace(const Search &search, const Search::Path &best) {
    const auto n = static_cast<py::ssize_t>(search.edges.size());
    py::array_t<uint8_t> states({n, py::ssize_t(features())});
    py::array_t<int> links({n, py::ssize_t(5)});
    py::array_t<float> gains({n, py::ssize_t(2)});
    auto tree = links.mutable_unchecked<2>();
    auto returns = gains.mutable_unchecked<2>();
    for (const auto &edge : search.edges) {
        const auto &parent = search.at(edge.parent);
        const auto &child = search.at(edge.child);
        int i = edge.child - 1;
        std::copy(parent.state.begin(), parent.state.end(), states.mutable_data(i, 0));
        tree(i, 0) = edge.parent;
        tree(i, 1) = child.move;
        tree(i, 2) = child.visits;
        tree(i, 3) = static_cast<int>(child.fight.outcome);
        tree(i, 4) = std::max(0, parent.fight.hp - child.fight.hp);
        returns(i, 0) = edge.gain;
        returns(i, 1) = child.mean() - parent.score;
    }
    py::array_t<int> leaves(search.leaves.size());
    std::copy(search.leaves.begin(), search.leaves.end(), leaves.mutable_data());
    py::array_t<int> path(best.length);
    for (int i = 0; i < best.length; ++i) path.mutable_at(i) = best.nodes[i + 1]->id;
    return py::make_tuple(states, links, gains, leaves, path);
}

static py::tuple plan(MarioSingleEnv &env, int seed, int simulations, int depth) {
    if (simulations < width) throw std::invalid_argument("Cover every first action");
    Search search(env, seed, depth);
    Search::Path best;
    try {
        for (int i = 0; i < simulations; ++i) {
            auto path = search.simulate();
            if (!i || path.leaf().score > best.leaf().score) best = path;
        }
    } catch (...) {
        search.restore();
        throw;
    }
    search.restore();
    return trace(search, best);
}

void bind(py::module_ &m) {
    auto game = m.def_submodule("punchout");
    py::native_enum<Outcome>(game, "Outcome", "enum.IntEnum")
        .value("PLAYING", Outcome::playing)
        .value("WON", Outcome::won)
        .value("LOST", Outcome::lost)
        .value("INTERVAL", Outcome::interval)
        .finalize();
    py::class_<Fight>(game, "Fight")
        .def(py::init([](const MarioSingleEnv &env) { return Fight(env.ram_data()); }))
        .def_readonly("opponent", &Fight::opponent)
        .def_readonly("round", &Fight::round)
        .def_readonly("outcome", &Fight::outcome)
        .def_readonly("hp", &Fight::hp)
        .def_readonly("rival", &Fight::rival)
        .def_readonly("down", &Fight::down)
        .def_readonly("knocked", &Fight::knocked)
        .def_readonly("hearts", &Fight::hearts)
        .def_readonly("stars", &Fight::stars)
        .def_readonly("seconds", &Fight::seconds)
        .def_readonly("count", &Fight::count)
        .def_property_readonly("ready", &Fight::ready)
        .def_property_readonly("done", &Fight::done);
    py::tuple inputs(width);
    for (int i = 0; i < width; ++i)
        inputs[i] = py::bytes(reinterpret_cast<const char *>(moves[i].data()), stride);
    game.attr("moves") = inputs;
    game.attr("features") = features();
    game.attr("start") = int(Start);
    game.def("reward", reward);
    game.def("observe", [](const MarioSingleEnv &env) { return encode(observe(env.ram_data())); });
    game.def("plan", plan);
}
} // namespace punchout
