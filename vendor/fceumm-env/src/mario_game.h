// mario_game.h - Super Mario Bros game logic (RAM reading and manipulation)
//
// Extracted from nes-py for reuse with any NES emulator (nes-py or FCEUMM).
// This class operates on a RAM buffer and provides game-specific logic.

#pragma once

#include <array>
#include <cstdint>

namespace Mario {

// ---------------------------------------------------------------------------
// RAM Address Constants
// ---------------------------------------------------------------------------

namespace RAM {
constexpr uint16_t WORLD = 0x075F;
constexpr uint16_t STAGE = 0x075C;
constexpr uint16_t AREA = 0x0760;
constexpr uint16_t SCORE_START = 0x07DE;
constexpr uint16_t TIME_START = 0x07F8;
constexpr uint16_t COINS_START = 0x07ED;
constexpr uint16_t LIFE = 0x075A;
constexpr uint16_t X_PAGE = 0x6D;
constexpr uint16_t X_POS = 0x86;
constexpr uint16_t Y_PIXEL = 0x03B8;
constexpr uint16_t Y_VIEWPORT = 0x00B5;
constexpr uint16_t PLAYER_STATUS = 0x0756;
constexpr uint16_t PLAYER_STATE = 0x000E;
constexpr uint16_t GAMEPLAY_MODE = 0x0770;
constexpr uint16_t OPERATION_MODE = 0x0772;
constexpr uint16_t FLOAT_STATE = 0x001D;
constexpr uint16_t PRELEVEL_TIMER = 0x07A0;
constexpr uint16_t CHANGE_AREA_TIMER = 0x06DE;

// Enemy type addresses for stage completion detection
constexpr uint16_t ENEMY_TYPE_0 = 0x0016;
constexpr uint16_t ENEMY_TYPE_1 = 0x0017;
constexpr uint16_t ENEMY_TYPE_2 = 0x0018;
constexpr uint16_t ENEMY_TYPE_3 = 0x0019;
constexpr uint16_t ENEMY_TYPE_4 = 0x001A;
} // namespace RAM

// Player states indicating Mario is "busy" (can't be controlled)
constexpr bool is_busy_state(uint8_t state) {
    return state == 0x00 || state == 0x01 || state == 0x02 ||
           state == 0x03 || state == 0x04 || state == 0x05 || state == 0x07;
}

// Enemies indicating stage completion (Bowser=0x2D, Flagpole=0x31)
constexpr bool is_stage_over_enemy(uint8_t enemy) {
    return enemy == 0x2D || enemy == 0x31;
}

// ---------------------------------------------------------------------------
// MarioGame Class
// ---------------------------------------------------------------------------

class MarioGame {
public:
    uint8_t *ram;           // RAM buffer pointer (2048 bytes, owned externally)
    uint8_t target_world = 0;  // Target level for single-stage mode (0 = not set)
    uint8_t target_stage = 0;
    uint8_t target_area = 0;
    float death_penalty = -500.0f;

    // Reward tracking state
    int time_last = 0;
    int x_position_last = 0;

    MarioGame(uint8_t *ram_ptr)
: ram(ram_ptr) {}

    // -- RAM Reading ------------------------------------------------------

    bool is_single_stage() const { return target_world != 0; }
    int level() const { return ram[RAM::WORLD] * 4 + ram[RAM::STAGE]; }
    int world() const { return ram[RAM::WORLD] + 1; }
    int stage() const { return ram[RAM::STAGE] + 1; }
    int area() const { return ram[RAM::AREA] + 1; }

    int score() const {
        const uint8_t *r = ram + RAM::SCORE_START;
        return r[0] * 100000 + r[1] * 10000 + r[2] * 1000 +
               r[3] * 100 + r[4] * 10 + r[5];
    }

    int time() const {
        const uint8_t *r = ram + RAM::TIME_START;
        return r[0] * 100 + r[1] * 10 + r[2];
    }

    int coins() const {
        const uint8_t *r = ram + RAM::COINS_START;
        return r[0] * 10 + r[1];
    }

    int life() const { return ram[RAM::LIFE]; }

    int x_position() const {
        return ram[RAM::X_PAGE] * 0x100 + ram[RAM::X_POS];
    }

    int y_pixel() const { return ram[RAM::Y_PIXEL]; }
    int y_viewport() const { return ram[RAM::Y_VIEWPORT]; }

    int y_position() const {
        int yv = y_viewport();
        int yp = y_pixel();
        if (yv < 1) return 255 + (255 - yp);
        return 255 - yp;
    }

    int player_status() const { return ram[RAM::PLAYER_STATUS]; }
    int player_state() const { return ram[RAM::PLAYER_STATE]; }
    int operation_mode() const { return ram[RAM::OPERATION_MODE]; }

    // -- State Queries ----------------------------------------------------

    bool is_dying() const { return player_state() == 0x0B || y_viewport() > 1; }
    bool is_dead() const { return player_state() == 0x06; }
    bool is_game_over() const { return life() == 0xFF; }
    bool is_busy() const { return is_busy_state(player_state()); }
    bool is_world_over() const { return ram[RAM::GAMEPLAY_MODE] == 2; }

    bool is_stage_over() const {
        if (is_stage_over_enemy(ram[RAM::ENEMY_TYPE_0]) ||
            is_stage_over_enemy(ram[RAM::ENEMY_TYPE_1]) ||
            is_stage_over_enemy(ram[RAM::ENEMY_TYPE_2]) ||
            is_stage_over_enemy(ram[RAM::ENEMY_TYPE_3]) ||
            is_stage_over_enemy(ram[RAM::ENEMY_TYPE_4])) {
            return ram[RAM::FLOAT_STATE] == 3;
        }
        return false;
    }

    bool flag_get() const { return is_world_over() || is_stage_over(); }

    bool done() const {
        if (is_single_stage()) return is_dying() || is_dead() || flag_get();
        return is_game_over();
    }

    // -- Reward Computation -----------------------------------------------

    void reset_reward_state() {
        time_last = time();
        x_position_last = x_position();
    }

    float compute_reward() {
        return x_reward() + time_penalty() + death_penalty_reward();
    }

    float x_reward() {
        int x_pos = x_position();
        int reward = x_pos - x_position_last;
        x_position_last = x_pos;
        // Filter large jumps (death resets position)
        if (reward < -5 || reward > 5) return 0.0f;
        return static_cast<float>(reward);
    }

    float time_penalty() {
        int t = time();
        int reward = t - time_last;
        time_last = t;
        // Time only decreases; positive means reset occurred
        if (reward > 0) return 0.0f;
        return static_cast<float>(reward);
    }

    float death_penalty_reward() const {
        if (is_dying() || is_dead()) return death_penalty;
        return 0.0f;
    }

    // -- RAM Manipulation -------------------------------------------------

    void write_stage() {
        if (target_world != 0) ram[RAM::WORLD] = target_world - 1;
        if (target_stage != 0) ram[RAM::STAGE] = target_stage - 1;
        if (target_area != 0) ram[RAM::AREA] = target_area - 1;
    }

    void set_level(int world, int stage, int area = 1) {
        ram[RAM::WORLD] = world - 1;
        ram[RAM::STAGE] = stage - 1;
        ram[RAM::AREA] = area - 1;
    }

    void runout_prelevel_timer() {
        ram[RAM::PRELEVEL_TIMER] = 0;
    }

    void skip_change_area() {
        uint8_t timer = ram[RAM::CHANGE_AREA_TIMER];
        if (timer > 1 && timer < 255) ram[RAM::CHANGE_AREA_TIMER] = 1;
    }

    void kill_mario() {
        ram[RAM::PLAYER_STATE] = 0x06;
    }
};

// ---------------------------------------------------------------------------
// Level Definitions
// ---------------------------------------------------------------------------

constexpr int SMB_NUM_LEVELS = 32;
constexpr std::array<std::array<uint8_t, 3>, SMB_NUM_LEVELS> SMB_LEVELS = {{
    {1, 1, 1}, {1, 2, 3}, {1, 3, 4}, {1, 4, 5},  // World 1
    {2, 1, 1}, {2, 2, 3}, {2, 3, 4}, {2, 4, 5},  // World 2
    {3, 1, 1}, {3, 2, 2}, {3, 3, 3}, {3, 4, 4},  // World 3
    {4, 1, 1}, {4, 2, 3}, {4, 3, 4}, {4, 4, 5},  // World 4
    {5, 1, 1}, {5, 2, 2}, {5, 3, 3}, {5, 4, 4},  // World 5
    {6, 1, 1}, {6, 2, 2}, {6, 3, 3}, {6, 4, 4},  // World 6
    {7, 1, 1}, {7, 2, 3}, {7, 3, 4}, {7, 4, 5},  // World 7
    {8, 1, 1}, {8, 2, 2}, {8, 3, 3}, {8, 4, 4},  // World 8
}};

// Helper function to map (world, level) to (world, stage, area)
// e.g., (1, 1) -> {1, 1, 1}, (1, 2) -> {1, 2, 3}, (2, 1) -> {2, 1, 1}
inline std::array<uint8_t, 3> get_level_data(int world, int level) {
    if (world < 1 || world > 8 || level < 1 || level > 4) {
        return {1, 1, 1};  // Default to 1-1 if invalid
    }
    int idx = (world - 1) * 4 + (level - 1);
    return SMB_LEVELS[idx];
}

} // namespace Mario
