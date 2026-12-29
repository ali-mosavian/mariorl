// mario_single_env.h - Lightweight single-instance Mario FCEUMM environment
//
// Wraps one FCEUMMInstance + MarioGame for use in Python MCTS.
// Designed for maximum throughput: headless by default, pre-allocated
// save buffer, no Python dict/array allocation on the hot path.
// Modeled after LevelExplorer's low-level ops from explorer.cpp.

#pragma once

#include "fceumm_interface.h"
#include "mario_game.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;


struct StepResult {
    float reward;
    bool terminated;
    bool flag_get;
    int x_pos;
};


class MarioSingleEnv {
public:
    static constexpr uint8_t ACTION_NES[7] = {0, 128, 129, 130, 131, 1, 64};
    static constexpr int NUM_ACTIONS = 7;

    explicit MarioSingleEnv(const std::string &rom_path);
    ~MarioSingleEnv();

    // Non-copyable
    MarioSingleEnv(const MarioSingleEnv &) = delete;
    MarioSingleEnv &operator=(const MarioSingleEnv &) = delete;

    // Reset to level start using cached snapshot (creates snapshot on first call).
    void reset(int world, int level);

    // Navigate menus to reach gameplay for the given level (slow, used once per level).
    void warm_up(int world, int level);

    // Step frame_skip NES frames without video output.
    // Returns (reward, terminated, flag_get, x_pos).
    StepResult step(int action_idx, int frame_skip = 4);

    // Same as step() but renders the final frame to the framebuffer.
    StepResult step_render(int action_idx, int frame_skip = 4);

    // Step one NES frame with a raw controller byte (for TAS replay).
    void step_raw(uint8_t nes_byte);

    // Step one NES frame with a raw controller byte, rendering the frame.
    void step_raw_render(uint8_t nes_byte);

    // Zero-copy view of the 2KB NES RAM.
    py::array_t<uint8_t> ram_buffer();

    // Serialize emulator state to a numpy array (single copy).
    py::array_t<uint8_t> save_state();

    // Restore emulator state from a numpy array.
    void load_state(py::array_t<uint8_t> state);

    // Render current state to framebuffer without advancing the game.
    void render_screen();

    // Zero-copy view of the RGBX framebuffer (240, 256, 4).
    py::array_t<uint8_t> screen_buffer();

    // Game state getters (cheap RAM reads, no allocation).
    int x_pos() const { return game_->x_position(); }
    int y_pos() const { return game_->y_position(); }
    int time() const { return game_->time(); }
    int score() const { return game_->score(); }
    int coins() const { return game_->coins(); }
    int life() const { return game_->life(); }
    int world() const { return game_->world(); }
    int stage() const { return game_->stage(); }
    int player_status() const { return game_->player_status(); }
    int player_state() const { return game_->player_state(); }
    bool is_dead() const { return game_->is_dead(); }
    bool is_dying() const { return game_->is_dying(); }
    bool flag_get() const { return game_->flag_get(); }
    bool done() const { return game_->done(); }

private:
    // Internal state management helpers
    std::vector<uint8_t> save_state_raw();
    void load_state_raw(const uint8_t *data, size_t size);

    // Emulate one frame without video output.
    void emulate_frame(uint8_t nes_action);

    // Emulate one frame with PPU rendering and RGBX conversion.
    void emulate_frame_render(uint8_t nes_action);

    // Static cache: per-ROM snapshots for each (world, level)
    static std::map<std::string, std::map<int, std::vector<uint8_t>>> level_snapshots_;

    FCEUMMInstance instance_{};
    Mario::MarioGame *game_ = nullptr;
    std::string rom_path_;
    std::vector<uint8_t> rom_data_;
    bool is_nsf_ = false;
    size_t serialize_size_ = 0;

    // Pre-allocated buffers
    std::vector<uint8_t> save_buf_;
    std::vector<uint8_t> framebuffer_;  // FB_BYTES for RGBX rendering
};
