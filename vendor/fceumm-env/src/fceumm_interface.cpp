// fceumm_interface.cpp - FCEUMM driver implementation

#include "fceumm_interface.h"

#include <cstring>
#include <fstream>
#include <stdexcept>

extern "C" {
#include "fceumm_context.h"
#include "driver.h"
#include "fceu.h"
#include "git.h"
#include "state.h"
#include "streams/memory_stream.h"
}

// Globals required by the FCEUMM core (normally in libretro.c, which we exclude)
extern "C" {
unsigned overclock_enabled = 0;
unsigned skip_7bit_overclocking = 1;
unsigned dendy = 0;
unsigned swapDuty = 0;
}

// Thread-local routing for FCEUD_SetPalette
thread_local FCEUMMInstance *tls_instance = nullptr;

// ---------------------------------------------------------------------------
// FCEUD_* driver stubs (replace libretro.c implementations)
// ---------------------------------------------------------------------------

extern "C" {

void FCEUD_SetPalette(uint16 index, uint8 r, uint8 g, uint8 b) {
    if (tls_instance && index < 1024) {
        tls_instance->palette_lut[index] =
            static_cast<uint32_t>(r)       |
            static_cast<uint32_t>(g) << 8  |
            static_cast<uint32_t>(b) << 16 |
            0xFFu << 24;
    }
}

void FCEUD_PrintError(char *c) {
    if (c) fprintf(stderr, "[FCEUMM] Error: %s\n", c);
}

void FCEUD_Message(char *s)   { (void)s; }
void FCEUD_SoundToggle(void)  {}

void FCEUD_DispMessage(
    enum retro_log_level level,
    unsigned duration,
    const char *str
) {
    (void)level; (void)duration; (void)str;
}

void FCEUD_Update(uint8 *XBuf, int32 *Buffer, int Count) {
    (void)XBuf; (void)Buffer; (void)Count;
}

} // extern "C"

// ---------------------------------------------------------------------------
// ROM loading
// ---------------------------------------------------------------------------

std::vector<uint8_t> load_rom_file(const std::string &path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open())
        throw std::runtime_error("Failed to open ROM: " + path);

    auto size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<uint8_t> data(size);
    file.read(reinterpret_cast<char *>(data.data()), size);
    return data;
}

// ---------------------------------------------------------------------------
// Instance initialization
// ---------------------------------------------------------------------------

void init_fceumm_instance(
    FCEUMMInstance &inst,
    const std::string &rom_path,
    const std::vector<uint8_t> &rom_data,
    bool &is_nsf_out,
    size_t &serialize_size_out
) {
    inst.ctx = FCEU_Context_Create();
    if (!inst.ctx)
        throw std::runtime_error("Failed to create FCEUContext");

    FCEU_Context_Init(inst.ctx);

    if (!FCEUI_Initialize(inst.ctx))
        throw std::runtime_error("FCEUI_Initialize failed");

    // Preserve APU interrupts and DMA without mixing discarded audio samples.
    FCEUI_Sound(inst.ctx, 0);

    // Route FCEUD_SetPalette to this instance during ROM load
    tls_instance = &inst;

    FCEUGI *gi = FCEUI_LoadGame(
        inst.ctx,
        rom_path.c_str(),
        rom_data.data(),
        rom_data.size(),
        nullptr
    );
    if (!gi)
        throw std::runtime_error("FCEUI_LoadGame failed for " + rom_path);

    PowerNES(inst.ctx);
    FCEUI_SetInput(inst.ctx, 0, SI_GAMEPAD, &inst.jsReturn, 0);
    tls_instance = nullptr;

    is_nsf_out = (gi->type == GIT_NSF);

    // Measure serialize size
    std::vector<uint8_t> tmp(SERIALIZE_BUF_SIZE);
    memstream_set_buffer(tmp.data(), tmp.size());
    FCEUSS_Save_Mem(inst.ctx);
    serialize_size_out = memstream_get_last_size();
}

void destroy_fceumm_instance(FCEUMMInstance &inst) {
    if (inst.ctx) {
        FCEUI_CloseGame(inst.ctx);
        FCEUI_Kill(inst.ctx);
        FCEU_Context_Destroy(inst.ctx);
        inst.ctx = nullptr;
    }
}

// ---------------------------------------------------------------------------
// Framebuffer helpers
// ---------------------------------------------------------------------------

py::array_t<uint8_t> allocate_framebuffer(
    int num_envs,
    int height,
    int width
) {
    return py::array_t<uint8_t, py::array::c_style>({num_envs, height, width, 4});
}

void validate_framebuffer(
    const py::buffer_info &info,
    int num_envs,
    int height,
    int width
) {
    if (info.ndim != 4)
        throw std::runtime_error("Framebuffer must be 4-dimensional");

    if (info.shape[0] != num_envs ||
        info.shape[1] != height ||
        info.shape[2] != width ||
        info.shape[3] != 4)
        throw std::runtime_error(
            "Framebuffer shape must be (" + std::to_string(num_envs) + ", " +
            std::to_string(height) + ", " + std::to_string(width) + ", 4)"
        );

    // Verify C-contiguous layout
    if (info.strides[0] != height * width * 4 ||
        info.strides[1] != width * 4 ||
        info.strides[2] != 4 ||
        info.strides[3] != 1)
        throw std::runtime_error("Framebuffer must be C-contiguous");
}

// ---------------------------------------------------------------------------
// Palette conversion
// ---------------------------------------------------------------------------

__attribute__((hot))
void convert_indexed_to_rgbx(
    const uint8_t *__restrict__ gfx,
    const uint8_t *__restrict__ deemp,
    uint32_t *__restrict__ out,
    const uint32_t *__restrict__ lut,
    bool is_nsf
) {
    if (is_nsf) {
        for (int i = 0; i < FB_PIXELS; i++)
            out[i] = lut[gfx[i]];
    } else {
        for (int i = 0; i < FB_PIXELS; i++) {
            uint8_t d = deemp[i];
            out[i] = (d != 0)
                ? lut[256 + (gfx[i] & 0x3F) + ((d & 0x07) << 6)]
                : lut[gfx[i]];
        }
    }
}
