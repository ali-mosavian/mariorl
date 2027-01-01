#pragma once

#include <array>
#include <cstring>
#include <optional>
#include <stdexcept>

#include "segment.h"

namespace smb3 {

constexpr int width = 7;

using Proposal = std::optional<std::array<uint8_t, chunk>>;
using Proposals = std::array<Proposal, width>;

inline Proposals decode_proposals(const py::list &moves, bool guided) {
    if (moves.size() != width) throw std::invalid_argument("Incomplete search proposals");
    Proposals result;
    for (int i = 0; i < width; ++i) {
        auto sequence = moves[i].cast<py::bytes>();
        auto n = PyBytes_GET_SIZE(sequence.ptr());
        if (!n && guided) continue;
        if (n != chunk) throw std::invalid_argument("Invalid controller sequence");
        std::memcpy(result[i].emplace().data(), PyBytes_AS_STRING(sequence.ptr()), chunk);
    }
    return result;
}

} // namespace smb3
