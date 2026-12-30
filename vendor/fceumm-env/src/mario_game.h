#pragma once

#include <array>
#include <cstdint>

namespace Mario {

namespace RAM {
constexpr uint16_t WORLD = 0x075F;
constexpr uint16_t STAGE = 0x075C;
constexpr uint16_t AREA = 0x0760;
constexpr uint16_t TIME_START = 0x07F8;
constexpr uint16_t X_PAGE = 0x6D;
constexpr uint16_t X_POS = 0x86;
constexpr uint16_t Y_PIXEL = 0x03B8;
constexpr uint16_t Y_VIEWPORT = 0x00B5;
constexpr uint16_t PLAYER_STATE = 0x000E;
constexpr uint16_t GAMEPLAY_MODE = 0x0770;
constexpr uint16_t OPERATION_MODE = 0x0772;
constexpr uint16_t FLOAT_STATE = 0x001D;

// Enemy type addresses for stage completion detection
constexpr uint16_t ENEMY_TYPE_0 = 0x0016;
constexpr uint16_t ENEMY_TYPE_1 = 0x0017;
constexpr uint16_t ENEMY_TYPE_2 = 0x0018;
constexpr uint16_t ENEMY_TYPE_3 = 0x0019;
constexpr uint16_t ENEMY_TYPE_4 = 0x001A;
} // namespace RAM


// Enemies indicating stage completion (Bowser=0x2D, Flagpole=0x31)
constexpr bool is_stage_over_enemy(uint8_t enemy) {
    return enemy == 0x2D || enemy == 0x31;
}


struct MarioGame {
    uint8_t *ram;

    int world() const { return ram[RAM::WORLD] + 1; }
    int stage() const { return ram[RAM::STAGE] + 1; }
    int time() const {
        const uint8_t *r = ram + RAM::TIME_START;
        return r[0] * 100 + r[1] * 10 + r[2];
    }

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

    int player_state() const { return ram[RAM::PLAYER_STATE]; }
    int operation_mode() const { return ram[RAM::OPERATION_MODE]; }

    // -- State Queries ----------------------------------------------------

    bool is_dying() const { return player_state() == 0x0B || y_viewport() > 1; }
    bool is_dead() const { return player_state() == 0x06; }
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


    void set_level(int world, int stage, int area = 1) {
        ram[RAM::WORLD] = world - 1;
        ram[RAM::STAGE] = stage - 1;
        ram[RAM::AREA] = area - 1;
    }

};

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


}  // namespace Mario
