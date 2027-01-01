#pragma once

#include <chrono>
#include <cstdint>
#include <stdexcept>

struct FrameLimit : std::runtime_error {
    FrameLimit() : std::runtime_error("Emulator frame budget exhausted") {}
};

// One synchronous task can use many consoles. Neither rewinding nor changing
// consoles resets its allowance. Other worker threads have independent limits.
class FrameBudget {
    static inline thread_local FrameBudget *active = nullptr;
    const uint64_t limit;
    using Clock = std::chrono::steady_clock;
    Clock::time_point deadline = Clock::time_point::max();

    struct Scope {
        explicit Scope(FrameBudget &budget) {
            if (active) throw std::logic_error("Cannot nest frame budgets");
            active = &budget;
        }
        ~Scope() { active = nullptr; }
    };

public:
    uint64_t used = 0, rendered = 0;

    explicit FrameBudget(uint64_t frames) : limit(frames) {}

    static FrameBudget timed(double seconds) {
        FrameBudget budget(UINT64_MAX);
        budget.deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
        return budget;
    }

    template<class Task>
    auto run(Task task) {
        Scope scope(*this);
        return task();
    }

    static void charge(bool render) {
        if (!active) return;
        if (active->used == active->limit ||
            (active->deadline != Clock::time_point::max() && Clock::now() >= active->deadline))
            throw FrameLimit();
        ++active->used;
        active->rendered += render;
    }
};
