#pragma once

#include <cstring>
#include <list>
#include <string_view>
#include <unordered_map>

#include "../fceumm_interface.h"
#include "rules.h"

namespace bike {

struct Prefix {
    py::bytes snapshot;
    uint32_t buttons = 0;
    static_assert(hold == sizeof(buttons));

    Prefix(const py::bytes &state, const uint8_t *pads) : snapshot(state) {
        std::memcpy(&buttons, pads, sizeof(buttons));
    }

    std::string_view bytes() const {
        return {PyBytes_AS_STRING(snapshot.ptr()), static_cast<size_t>(PyBytes_GET_SIZE(snapshot.ptr()))};
    }

    bool operator==(const Prefix &other) const {
        return buttons == other.buttons && (snapshot.is(other.snapshot) || bytes() == other.bytes());
    }
};

struct Hash {
    size_t operator()(const Prefix &prefix) const {
        // Sample for bucket selection only. Equality compares the complete console.
        const auto bytes = prefix.bytes();
        uint64_t h = prefix.buttons;
        for (size_t i = 0; i + 8 <= bytes.size(); i += 64) {
            uint64_t word;
            std::memcpy(&word, bytes.data() + i, 8);
            h = (h ^ word) * 0x9e3779b97f4a7c15ULL;
        }
        return h ^ (h >> 32);
    }
};

// One cache per simulator. The key must include the complete clock, beam,
// controller and sound state even when two observations have identical RAM.
template <class Result> class PrefixCache {
    static constexpr size_t capacity = 384;
    using Queue = std::list<std::pair<Prefix, Result>>;
    Queue entries;
    std::unordered_map<Prefix, typename Queue::iterator, Hash> index;

  public:
    PrefixCache() { index.reserve(capacity); }
    PrefixCache(const PrefixCache &) = delete;
    PrefixCache &operator=(const PrefixCache &) = delete;

    Result find(const py::bytes &state, const uint8_t *pads) const {
        auto it = index.find(Prefix(state, pads));
        return it == index.end() ? Result{} : it->second->second;
    }

    template <class Run> Result get(const py::bytes &state, const uint8_t *pads, Run run) {
        Prefix prefix(state, pads);
        auto it = index.find(prefix);
        if (it != index.end()) {
            entries.splice(entries.begin(), entries, it->second);
            return it->second->second;
        }
        Result result = run();
        if (entries.size() == capacity) {
            index.erase(entries.back().first);
            entries.pop_back();
        }
        entries.emplace_front(prefix, result);
        index.emplace(prefix, entries.begin());
        return result;
    }
};

} // namespace bike
