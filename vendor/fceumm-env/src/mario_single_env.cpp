// mario_single_env.cpp - Lightweight single-instance Mario FCEUMM environment
//
// Implementation modeled after LevelExplorer and VectorExplorerController
// low-level ops.  Designed for minimal overhead in Python MCTS hot loops.

#include "mario_single_env.h"

#include <cstring>
#include <map>
#include <stdexcept>

extern "C" {
#include "fceumm_context.h"
#include "fceu.h"
#include "state.h"
#include "streams/memory_stream.h"
}

// Static member: per-ROM cache of level start snapshots
std::map<std::string, std::map<int, std::vector<uint8_t>>> MarioSingleEnv::level_snapshots_;


// ---------------------------------------------------------------------------
// Constructor / Destructor
// ---------------------------------------------------------------------------

MarioSingleEnv::MarioSingleEnv(const std::string &rom_path)
: rom_path_(rom_path)
{
    rom_data_ = load_rom_file(rom_path);

    // Allocate framebuffer for rendering
    framebuffer_.resize(FB_BYTES, 0);
    instance_.fb_ptr = framebuffer_.data();

    // Set thread-local instance for FCEUD_SetPalette callback during init
    tls_instance = &instance_;
    init_fceumm_instance(instance_, rom_path_, rom_data_, is_nsf_, serialize_size_);

    // Create MarioGame pointing to the instance's RAM
    game_ = new Mario::MarioGame(instance_.ctx->core.RAM);
    game_->death_penalty = -500.0f;

    // Pre-allocate save buffer
    const size_t buf_sz = serialize_size_ > 0 ? serialize_size_ : SERIALIZE_BUF_SIZE;
    save_buf_.resize(buf_sz);
}

MarioSingleEnv::~MarioSingleEnv() {
    if (instance_.ctx) {
        tls_instance = &instance_;
        destroy_fceumm_instance(instance_);
        tls_instance = nullptr;
    }
    delete game_;
    game_ = nullptr;
}

// ---------------------------------------------------------------------------
// Low-level frame emulation
// ---------------------------------------------------------------------------

void MarioSingleEnv::emulate_frame(const uint8_t nes_action) {
    tls_instance = &instance_;
    instance_.jsReturn = nes_action;

    uint8_t *gfx = nullptr;
    int32_t *sound = nullptr;
    int32_t ssize = 0;

    // Discard output. The PPU still runs each scanline, including sprite hits and IRQs.
    FCEUI_Emulate(instance_.ctx, &gfx, &sound, &ssize, 1);
}

void MarioSingleEnv::emulate_frame_render(const uint8_t nes_action) {
    tls_instance = &instance_;
    instance_.jsReturn = nes_action;

    uint8_t *gfx = nullptr;
    int32_t *sound = nullptr;
    int32_t ssize = 0;

    // skip=0: full PPU rendering
    FCEUI_Emulate(instance_.ctx, &gfx, &sound, &ssize, 0);

    if (gfx) {
        convert_indexed_to_rgbx(
            gfx,
            instance_.ctx->video.XDBuf + (gfx - instance_.ctx->video.XBuf),
            reinterpret_cast<uint32_t *>(instance_.fb_ptr),
            instance_.palette_lut,
            is_nsf_
        );
    }
}

// ---------------------------------------------------------------------------
// reset - load cached snapshot (creates it on first call)
// ---------------------------------------------------------------------------

void MarioSingleEnv::reset(const int world, const int level) {
    tls_instance = &instance_;
    const int key = world * 10 + level;
    auto &rom_cache = level_snapshots_[rom_path_];

    if (rom_cache.find(key) == rom_cache.end()) {
        // First time: warm up to create the snapshot
        warm_up(world, level);
        rom_cache[key] = save_state_raw();
    } else {
        // Fast path: just load the cached snapshot
        const auto &snap = rom_cache[key];
        load_state_raw(snap.data(), snap.size());
    }

    // Set target level so done() uses single-stage mode (flag_get + death).
    // These are C++ member vars, not NES RAM, so not restored by load_state.
    const auto level_data = Mario::get_level_data(world, level);
    game_->target_world = level_data[0];
    game_->target_stage = level_data[1];
    game_->target_area = level_data[2];

    game_->reset_reward_state();
}

// ---------------------------------------------------------------------------
// save_state_raw / load_state_raw - internal C++ state helpers
// ---------------------------------------------------------------------------

std::vector<uint8_t> MarioSingleEnv::save_state_raw() {
    tls_instance = &instance_;
    const size_t bufsz = serialize_size_ > 0 ? serialize_size_ : SERIALIZE_BUF_SIZE;
    if (save_buf_.size() < bufsz) save_buf_.resize(bufsz);

    memstream_set_buffer(save_buf_.data(), save_buf_.size());
    FCEUSS_Save_Mem(instance_.ctx);
    const size_t actual = memstream_get_last_size();

    return {save_buf_.begin(), save_buf_.begin() + static_cast<ptrdiff_t>(actual)};
}

void MarioSingleEnv::load_state_raw(const uint8_t *data, const size_t size) {
    tls_instance = &instance_;
    memstream_set_buffer(const_cast<uint8_t *>(data), size);
    FCEUSS_Load_Mem(instance_.ctx);
}

// ---------------------------------------------------------------------------
// warm_up - navigate menus to reach gameplay (slow, used once per level)
// ---------------------------------------------------------------------------

void MarioSingleEnv::warm_up(const int world, const int level) {
    tls_instance = &instance_;
    ResetNES(instance_.ctx);

    for (int i = 0; i < 20; i++) {
        emulate_frame(0);
        if (game_->time() == 0 && game_->player_state() == 0) break;
    }

    emulate_frame(8);  // START
    emulate_frame(0);  // release

    for (int i = 0; i < 100; i++) {
        emulate_frame(0);
        if (game_->operation_mode() == 3) {
            const auto level_data = Mario::get_level_data(world, level);
            game_->set_level(level_data[0], level_data[1], level_data[2]);
            break;
        }
    }

    for (int i = 0; i < 30; i++) {
        emulate_frame(0);
    }
    emulate_frame(8);  // START
    emulate_frame(0);  // release

    for (int i = 0; i < 500; i++) {
        emulate_frame(0);
        if (game_->player_state() == 8 && game_->time() < 401) break;
    }

    // One extra NOOP frame to match VectorMarioFCEUMMEnv::load_level()
    emulate_frame(0);

    // Initialize reward tracking from this starting position
    game_->reset_reward_state();
}

// ---------------------------------------------------------------------------
// step / step_render
// ---------------------------------------------------------------------------

StepResult MarioSingleEnv::step(const int action_idx, const int frame_skip) {
    const uint8_t nes = ACTION_NES[action_idx];
    float total_reward = 0.0f;

    for (int f = 0; f < frame_skip; f++) {
        emulate_frame(nes);
        total_reward += game_->compute_reward();

        if (game_->done()) {
            return {total_reward, true, game_->flag_get(), game_->x_position()};
        }

        game_->skip_change_area();
    }

    return {total_reward, false, false, game_->x_position()};
}

StepResult MarioSingleEnv::step_render(const int action_idx, const int frame_skip) {
    const uint8_t nes = ACTION_NES[action_idx];
    float total_reward = 0.0f;

    for (int f = 0; f < frame_skip; f++) {
        if (f == frame_skip - 1) {
            emulate_frame_render(nes);
        } else {
            emulate_frame(nes);
        }
        total_reward += game_->compute_reward();

        if (game_->done()) {
            return {total_reward, true, game_->flag_get(), game_->x_position()};
        }

        game_->skip_change_area();
    }

    return {total_reward, false, false, game_->x_position()};
}

// ---------------------------------------------------------------------------
// Raw frame stepping (TAS replay)
// ---------------------------------------------------------------------------

void MarioSingleEnv::step_raw(const uint8_t nes_byte) {
    emulate_frame(nes_byte);
}

void MarioSingleEnv::step_raw_render(const uint8_t nes_byte) {
    emulate_frame_render(nes_byte);
}

py::array_t<uint8_t> MarioSingleEnv::ram_buffer() {
    return py::array_t<uint8_t>(
        {NES_RAM_SIZE},
        {1},
        game_->ram,
        py::cast(this)
    );
}

// ---------------------------------------------------------------------------
// State management
// ---------------------------------------------------------------------------

py::array_t<uint8_t> MarioSingleEnv::save_state() {
    const size_t bufsz = serialize_size_ > 0 ? serialize_size_ : SERIALIZE_BUF_SIZE;
    if (save_buf_.size() < bufsz) save_buf_.resize(bufsz);

    memstream_set_buffer(save_buf_.data(), save_buf_.size());
    FCEUSS_Save_Mem(instance_.ctx);
    const size_t actual = memstream_get_last_size();

    // Single copy: save_buf_ -> numpy array
    auto result = py::array_t<uint8_t>(static_cast<py::ssize_t>(actual));
    std::memcpy(result.mutable_data(), save_buf_.data(), actual);
    return result;
}

void MarioSingleEnv::load_state(py::array_t<uint8_t> state) {
    auto info = state.request();
    auto *buf = static_cast<uint8_t *>(info.ptr);
    memstream_set_buffer(buf, static_cast<size_t>(info.size));
    FCEUSS_Load_Mem(instance_.ctx);

    game_->reset_reward_state();
}

// ---------------------------------------------------------------------------
// Rendering helpers
// ---------------------------------------------------------------------------

void MarioSingleEnv::render_screen() {
    // Render current emulator state without advancing the game.
    // Save -> render one NOOP frame -> restore.
    const size_t bufsz = serialize_size_ > 0 ? serialize_size_ : SERIALIZE_BUF_SIZE;
    if (save_buf_.size() < bufsz) save_buf_.resize(bufsz);

    memstream_set_buffer(save_buf_.data(), save_buf_.size());
    FCEUSS_Save_Mem(instance_.ctx);
    const size_t actual = memstream_get_last_size();

    emulate_frame_render(0);

    // Restore state
    memstream_set_buffer(save_buf_.data(), actual);
    FCEUSS_Load_Mem(instance_.ctx);
}

py::array_t<uint8_t> MarioSingleEnv::screen_buffer() {
    // Zero-copy view of the internal framebuffer: (240, 256, 4) RGBX
    return py::array_t<uint8_t>(
        {NES_HEIGHT, NES_WIDTH, 4},
        {NES_WIDTH * 4, 4, 1},
        framebuffer_.data(),
        py::cast(this)  // prevent deallocation while view is alive
    );
}
