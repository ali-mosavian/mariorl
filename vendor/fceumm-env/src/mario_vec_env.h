// mario_vec_env.h - VectorMarioFCEUMMEnv class declaration
//
// Wraps VectorFCEUMMEmulator with Super Mario Bros game logic to provide
// a gym-like API with:
// - Reward computation based on x-progress, time, and death
// - Auto-reset behavior
// - Level management (SINGLE, SEQUENTIAL, RANDOM)
// - Info dict with game state (score, time, coins, life, position, etc.)

#pragma once

#include "vector_emulator.h"
#include "mario_game.h"

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <array>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace py = pybind11;

// ---------------------------------------------------------------------------
// LevelMode enum - matches Python LevelMode
// ---------------------------------------------------------------------------

enum class LevelMode {
    SINGLE,      // Play one specific level
    SEQUENTIAL,  // Play levels in order, advancing on completion
    RANDOM       // Random level on each reset
};

// ---------------------------------------------------------------------------
// VectorMarioFCEUMMEnv - Gym-like API for Mario with FCEUMM backend
// ---------------------------------------------------------------------------

class VectorMarioFCEUMMEnv {
public:
    VectorMarioFCEUMMEnv(
        const std::string &rom_path,
        int num_envs,
        LevelMode level_mode = LevelMode::SINGLE,
        std::array<uint8_t, 2> default_level = {1, 1},  // [world, stage]
        bool auto_reset = true,
        float death_penalty = -500.0f,
        float reward_min = -15.0f,
        float reward_max = 15.0f
    );

    ~VectorMarioFCEUMMEnv();

    void close();

    // Gym API
    py::tuple step(py::array_t<uint8_t> actions);
    py::tuple reset();
    py::array_t<uint8_t> screen_buffer();
    py::dict collect_info();

    // Getters
    int num_envs() const { return num_envs_; }
    LevelMode level_mode() const { return level_mode_; }

    // Save/load state
    py::array_t<uint8_t> dump_state(int idx);
    void load_state(int idx, py::array_t<uint8_t> state);

private:
    // Helper methods
    int level_key(int world, int stage) const;
    std::array<uint8_t, 3> get_level_coords(int world, int stage) const;
    void prewarm_snapshots();
    void create_snapshot_for_level(int world, int stage);
    void warm_up_single(int world, int stage, int area);
    std::array<uint8_t, 2> select_level_for_reset(int idx);
    void load_level(int idx, int world, int stage);
    void skip_occupied_states(int idx);
    void skip_end_of_world(int idx);
    void kill_mario(int idx);

    // State
    std::unique_ptr<VectorFCEUMMEmulator> vec_emu_;
    std::vector<std::unique_ptr<Mario::MarioGame>> games_;
    std::string rom_path_;
    int num_envs_;
    LevelMode level_mode_;
    std::array<uint8_t, 2> default_level_;  // [world, stage]
    bool auto_reset_;
    float reward_min_;
    float reward_max_;

    // Level management
    std::vector<std::array<uint8_t, 2>> current_levels_;  // [world, stage]
    std::map<int, py::array_t<uint8_t>> level_snapshots_;
    std::mt19937 rng_;

    // Episode termination tracking
    std::vector<bool> done_;
};
