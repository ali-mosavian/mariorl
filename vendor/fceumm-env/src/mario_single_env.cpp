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

// Counts live outside savestates, including reset, preview and post-flag frames.
// The parent and its workers share an aligned uint64 buffer, even under spawn.
static uint64_t *meter = nullptr;

void bind_meter(uint64_t *data) { meter = data; }

static void count_frame(bool rendered) {
    if (!meter) return;
    if (rendered) __atomic_add_fetch(meter + 1, 1, __ATOMIC_RELAXED);
    if (__atomic_add_fetch(meter, 1, __ATOMIC_RELAXED) == meter[2]) {
        meter[3] = py::module_::import("time").attr("monotonic_ns")().cast<uint64_t>();
    }
}

std::map<std::string, std::map<int, std::vector<uint8_t>>> MarioSingleEnv::level_snapshots_;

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
    game_ = new Mario::MarioGame{instance_.ctx->core.RAM};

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

void MarioSingleEnv::emulate_frame(const uint8_t nes_action) {
    tls_instance = &instance_;
    instance_.jsReturn = nes_action;

    uint8_t *gfx = nullptr;
    int32_t *sound = nullptr;
    int32_t ssize = 0;

    // Discard output. The PPU still runs each scanline, including sprite hits and IRQs.
    FCEUI_Emulate(instance_.ctx, &gfx, &sound, &ssize, 1);
    count_frame(false);
}

void MarioSingleEnv::emulate_frame_render(const uint8_t nes_action) {
    tls_instance = &instance_;
    instance_.jsReturn = nes_action;

    uint8_t *gfx = nullptr;
    int32_t *sound = nullptr;
    int32_t ssize = 0;

    // skip=0: full PPU rendering
    FCEUI_Emulate(instance_.ctx, &gfx, &sound, &ssize, 0);
    count_frame(true);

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

void MarioSingleEnv::reset(const int world, const int level) {
    tls_instance = &instance_;
    if (world < 1 || world > 8 || level < 1 || level > 4)
        throw std::invalid_argument("Expected world 1..8 and stage 1..4");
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
}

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
            const auto level_data = Mario::SMB_LEVELS.at((world-1)*4 + level-1);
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

    // The historical training starts are one frame past the control transition.
    emulate_frame(0);
}

py::array_t<uint8_t> MarioSingleEnv::ram_buffer() {
    return py::array_t<uint8_t>({NES_RAM_SIZE}, {1}, game_->ram, py::cast(this));
}

py::array_t<uint8_t> MarioSingleEnv::screen_buffer() {
    return py::array_t<uint8_t>({NES_HEIGHT, NES_WIDTH, 4}, {NES_WIDTH * 4, 4, 1}, framebuffer_.data(), py::cast(this));
}

py::array_t<uint8_t> MarioSingleEnv::save_state() {
    tls_instance = &instance_;
    memstream_set_buffer(save_buf_.data(), save_buf_.size());
    FCEUSS_Save_Mem(instance_.ctx);
    const auto size = memstream_get_last_size();
    py::array_t<uint8_t> state(static_cast<py::ssize_t>(size));
    std::memcpy(state.mutable_data(), save_buf_.data(), size);
    return state;
}

void MarioSingleEnv::load_state(py::array_t<uint8_t, py::array::c_style> state) {
    if (state.ndim() != 1 || state.size() != static_cast<py::ssize_t>(serialize_size_))
        throw std::invalid_argument("Invalid FCEUmm snapshot length");
    load_state_raw(state.data(), state.size());
}
