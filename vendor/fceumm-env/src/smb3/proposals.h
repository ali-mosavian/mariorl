#pragma once

#include <array>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

#include "segment.h"

namespace smb3 {

constexpr int width = 7;

struct Prefix {
    py::bytes state;
    Segment segment;
};

struct Proposal {
    std::optional<std::array<uint8_t, chunk>> buttons;
    std::shared_ptr<const Prefix> prefix;

    bool diverges(const Segment &path, std::optional<uint8_t> next) const {
        if (!buttons || (prefix && prefix->segment.decisions >= path.decisions)) return false;
        if (next && (*buttons)[path.decisions] == *next) return false;
        for (int i = 0; i < path.decisions; ++i)
            if ((*buttons)[i] != path.samples[i].pad) return false;
        return true;
    }
};

// Only siblings have the same initial CPU, beam, mapper and previous button.
// A policy still chooses each input, even if its path matches a fixed proposal.
class Proposals {
    std::array<Proposal, width> pending;

  public:
    Proposals() = default;

    Proposals(const py::list &moves, bool guided) {
        if (moves.size() != width) throw std::invalid_argument("Incomplete search proposals");
        for (int i = 0; i < width; ++i) {
            auto sequence = moves[i].cast<py::bytes>();
            auto n = PyBytes_GET_SIZE(sequence.ptr());
            if (!n && guided) continue;
            if (n != chunk) throw std::invalid_argument("Invalid controller sequence");
            std::memcpy(pending[i].buttons.emplace().data(), PyBytes_AS_STRING(sequence.ptr()), chunk);
        }
    }

    Proposal take(int slot) { return std::exchange(pending.at(slot), {}); }

    void share(MarioSingleEnv &env, const Segment &path, std::optional<uint8_t> next) {
        if (!path.decisions) return;
        std::shared_ptr<const Prefix> fork;
        for (auto &move : pending) {
            if (!move.diverges(path, next)) continue;
            if (!fork) fork = std::make_shared<Prefix>(Prefix{env.search_state(), path});
            move.prefix = fork;
        }
    }
};

} // namespace smb3
