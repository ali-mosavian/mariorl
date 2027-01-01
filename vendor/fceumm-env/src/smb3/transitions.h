#pragma once

#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "game.h"

namespace smb3 {

using Snapshot = py::array_t<uint8_t, py::array::c_style>;
struct Transition;
using Cursor = std::shared_ptr<Transition>;

struct Transition {
    py::bytes state;
    uint8_t pad = 0, frames = 0;
    Signal end = Signal::play;
    std::vector<Cursor> next;

    Transition() = default;
    Transition(py::bytes snapshot, uint8_t button, uint8_t length, Signal signal)
        : state(std::move(snapshot)), pad(button), frames(length), end(signal) {}

    Cursor find(uint8_t button) const {
        for (const auto &step : next)
            if (step->pad == button) return step;
        return {};
    }

    Cursor append(py::bytes snapshot, uint8_t button, uint8_t length, Signal signal) {
        return next.emplace_back(std::make_shared<Transition>(std::move(snapshot), button, length, signal));
    }
};

// Only the chosen subtree survives. Its private snapshots have a different
// layout from the mutable, tagged save returned to the caller.
class Continuation {
    Cursor selected;
    py::bytes expected;

  public:
    void keep(const Cursor &cursor, const Snapshot &snapshot) {
        expected = py::bytes(reinterpret_cast<const char *>(snapshot.data()), snapshot.size());
        selected = cursor;
    }

    Cursor resume(const Snapshot &root, uint8_t previous) {
        auto cursor = std::move(selected);
        if (cursor && cursor->pad == previous && PyBytes_GET_SIZE(expected.ptr()) == root.size() &&
            !std::memcmp(PyBytes_AS_STRING(expected.ptr()), root.data(), root.size()))
            return cursor;
        return std::make_shared<Transition>();
    }
};

} // namespace smb3
