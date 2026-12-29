// fceumm_interface.h - FCEUMM driver interface and instance management
//
// Provides FCEUD_* driver stubs and per-instance state management for FCEUMM.
// This interface can be reused by both single-instance and vectorized emulators.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

// Forward declaration for FCEUMM context (full definition in fceumm_context.h)
struct FCEUContext;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

static constexpr int NES_WIDTH  = 256;
static constexpr int NES_HEIGHT = 240;
static constexpr int FB_PIXELS  = NES_WIDTH * NES_HEIGHT;
static constexpr int FB_BYTES   = FB_PIXELS * 4;
static constexpr int NES_RAM_SIZE = 0x800;
static constexpr size_t SERIALIZE_BUF_SIZE = 1'000'000;

// ---------------------------------------------------------------------------
// Per-instance state
// ---------------------------------------------------------------------------

struct FCEUMMInstance {
    FCEUContext *ctx = nullptr;
    uint32_t jsReturn = 0;           // joypad state (FCEUI_SetInput points here)
    uint32_t palette_lut[1024] = {}; // RGBX palette LUT
    uint8_t *fb_ptr = nullptr;       // slice of the shared framebuffer
};

// Thread-local routing for FCEUD_SetPalette (defined in fceumm_interface.cpp)
extern thread_local FCEUMMInstance *tls_instance;

// ---------------------------------------------------------------------------
// FCEUMM initialization and management
// ---------------------------------------------------------------------------

// Load ROM from file into memory
std::vector<uint8_t> load_rom_file(const std::string &path);

// Create and initialize a single FCEUMM instance
// Sets up context, loads ROM, configures audio, and measures state size
void init_fceumm_instance(
    FCEUMMInstance &inst,
    const std::string &rom_path,
    const std::vector<uint8_t> &rom_data,
    bool &is_nsf_out,
    size_t &serialize_size_out
);

// Clean up and destroy an instance
void destroy_fceumm_instance(FCEUMMInstance &inst);

// ---------------------------------------------------------------------------
// Framebuffer helpers
// ---------------------------------------------------------------------------

py::array_t<uint8_t> allocate_framebuffer(
    int num_envs,
    int height,
    int width
);

void validate_framebuffer(
    const py::buffer_info &info,
    int num_envs,
    int height,
    int width
);

// ---------------------------------------------------------------------------
// Palette-indexed -> RGBX conversion
// ---------------------------------------------------------------------------

__attribute__((hot))
void convert_indexed_to_rgbx(
    const uint8_t *__restrict__ gfx,
    const uint8_t *__restrict__ deemp,
    uint32_t *__restrict__ out,
    const uint32_t *__restrict__ lut,
    bool is_nsf
);
