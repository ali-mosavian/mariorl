#pragma once

#include "fceumm_interface.h"
#include "mario_game.h"
#include <array>
#include <map>

// A view is valid only until the next mapper write, frame or state restore.
struct CartridgeRam {
    static constexpr int page_size = 2048, size = 0x2000;
    std::array<const uint8_t *, size / page_size> pages;

    uint8_t operator[](size_t offset) const { return pages.at(offset / page_size)[offset % page_size]; }
};

class MarioSingleEnv {
public:
    explicit MarioSingleEnv(const std::string &rom_path);
    ~MarioSingleEnv();
    MarioSingleEnv(const MarioSingleEnv &) = delete;
    MarioSingleEnv &operator=(const MarioSingleEnv &) = delete;

    void reset(int world, int level);
    void emulate_frame(uint8_t buttons);
    void emulate_frame_render(uint8_t buttons);

    bool capture_rgb = true;

    bool jit_active() const;
    py::bytes search_state();
    void load_search_state(const py::bytes &snapshot);
    const uint8_t *ram_data() const { return game_->ram; }
    py::array_t<uint8_t> ram_buffer();
    CartridgeRam mapped_ram() const;
    py::bytes cartridge_ram() const;
    py::array_t<uint8_t> screen_buffer();
    py::array_t<uint8_t> save_state();
    void load_state(py::array_t<uint8_t, py::array::c_style> state);

    int x_pos() const { return game_->x_position(); }
    int y_pos() const { return game_->y_position(); }
    int time() const { return game_->time(); }
    int world() const { return game_->world(); }
    int stage() const { return game_->stage(); }
    int player_state() const { return game_->player_state(); }
    bool is_dead() const { return game_->is_dead(); }
    bool is_dying() const { return game_->is_dying(); }
    bool flag_get() const { return game_->flag_get(); }

private:
    void warm_up(int world, int level);
    std::vector<uint8_t> save_state_raw();
    void load_state_raw(const uint8_t *data, size_t size);

    // Static cache: per-ROM snapshots for each (world, level)
    static std::map<std::string, std::map<int, std::vector<uint8_t>>> level_snapshots_;

    FCEUMMInstance instance_{};
    Mario::MarioGame *game_ = nullptr;
    std::string rom_path_;
    std::vector<uint8_t> rom_data_;
    bool is_nsf_ = false;
    size_t serialize_size_ = 0;
    size_t search_size_ = 0;

    // Pre-allocated buffers
    std::vector<uint8_t> save_buf_;
    std::vector<uint8_t> framebuffer_;  // FB_BYTES for RGBX rendering
};
