#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "fceumm_context.h"
#include "x6502.h"

/* ram_buffer() is a view into this console. Inspect the actual extension, including on Darwin. */
static FCEUContext *console(uint8 *ram) { return (FCEUContext *)(ram - offsetof(FCEUContext, core.RAM)); }

static readfunc_ctx read_status;
static void (*horizontal_blank)(FCEUContext *);
static uint64_t trace;
static int hits, irqs, observations;

static void record(FCEUContext *ctx, uint32 value) {
    trace = trace * 1000003 + ctx->cpu.timestamp;
    trace = trace * 1000003 + ctx->ppu.scanline;
    trace = trace * 1000003 + value;
}

static DECLFR(status) {
    uint8 value = read_status(ctx, A);
    hits += !!(value & 0x40);
    record(ctx, value);
    return value;
}

static void hblank(FCEUContext *ctx) {
    int before = ctx->cpu.X.IRQlow;
    horizontal_blank(ctx);
    irqs += !!(ctx->cpu.X.IRQlow & ~before & FCEU_IQEXT);
    record(ctx, ctx->cpu.X.IRQlow);
}

static void scanline(FCEUContext *ctx, uint8 *bg, uint8 *spr, uint32 start, int end) {
    if (!bg) return;
    ++observations;
    record(ctx, start);
    record(ctx, end);
    for (int x = 0; x < end; ++x)
        trace = trace * 257 + bg[x] + (spr ? 256 * spr[x] : 0);
}

static uint8 bus(FCEUContext *ctx, uint32 address) {
    ++observations;
    record(ctx, address);
    return 0;
}

int watch(uint8 *ram, int observer) {
    FCEUContext *ctx = console(ram);
    read_status = ctx->core.ARead[0x2002];
    ctx->core.ARead[0x2002] = status;
    if (ctx->ppu.GameHBIRQHook) {
        horizontal_blank = ctx->ppu.GameHBIRQHook;
        ctx->ppu.GameHBIRQHook = hblank;
    }
    if (observer == 1) ctx->input.InputScanlineHook = scanline;
    if (observer == 2) ctx->ppu.PPU_hook = bus;
    return ctx->cart.iNESCart.mapper;
}

void begin_probe(uint8 *ram) {
    FCEUContext *ctx = console(ram);
    /* skip=1 always returns a null video pointer, even if it drew the entire frame. */
    memset(ctx->video.XBuf, 0x21, 256 * 240);
    memset(ctx->video.XDBuf, 0xff, 256 * 240);
    hits = irqs = observations = 0;
    trace = 0;
}

void end_probe(uint8 *ram, uint64_t *out) {
    FCEUContext *ctx = console(ram);
    int pixels = 0, emphasis = 0;
    for (int i = 0; i < 256 * 240; ++i) {
        pixels += ctx->video.XBuf[i] != 0x21;
        emphasis += ctx->video.XDBuf[i] != 0xff;
    }
    out[0] = ctx->sound.inbuf;
    out[1] = pixels;
    out[2] = emphasis;
    out[3] = hits;
    out[4] = irqs;
    out[5] = observations;
    out[6] = trace;
    out[7] = ctx->core.timestampbase;
    out[8] = ctx->cpu.X.IRQlow;
    out[9] = ctx->ppu.PPU_status;
    out[10] = ctx->ppu.RefreshAddr;
    out[11] = ctx->ppu.pshift[0];
    out[12] = ctx->ppu.pshift[1];
    out[13] = ctx->ppu.atlatch;
}

static unsigned first_dmc, first_frame, elapsed;

static void observe_irq(FCEUContext *ctx, int cycles) {
    if (!first_dmc && (ctx->cpu.X.IRQlow & FCEU_IQDPCM)) first_dmc = elapsed;
    if (!first_frame && (ctx->cpu.X.IRQlow & FCEU_IQFCOUNT)) first_frame = elapsed;
    elapsed += cycles;
}

void start_dmc(uint8 *ram) {
    FCEUContext *ctx = console(ram);
    first_dmc = first_frame = elapsed = 0;
    ctx->cpu.MapIRQHook = observe_irq;
    /* Stop the game's VBlank handler from replacing our $4015 and $4017 writes. */
    ctx->core.BWrite[0x2000](ctx, 0x2000, ctx->ppu.regs[0] & 0x7f);
    ctx->core.BWrite[0x4017](ctx, 0x4017, 0);
    ctx->core.BWrite[0x4010](ctx, 0x4010, 0x8f);
    ctx->core.BWrite[0x4012](ctx, 0x4012, 0);
    ctx->core.BWrite[0x4013](ctx, 0x4013, 1);
    ctx->core.BWrite[0x4015](ctx, 0x4015, 0x1f);
}

void dmc_result(uint8 *ram, uint32 *out) {
    FCEUContext *ctx = console(ram);
    out[0] = first_dmc;
    out[1] = first_frame;
    out[2] = ctx->sound.DMCAddress;
    out[3] = ctx->sound.DMCSize;
    out[4] = elapsed;
}

/* Run the real register handlers inside one active frame, so the wrapper has chosen
 * headless or rendered mode. Save and restore that frame's PPU and never change CPU time. */
static writefunc_ctx control;
static uint64_t beam_reads, beam_hits, beam_digest;

static void hash_value(uint64_t a) { beam_digest = (beam_digest ^ a) * UINT64_C(1099511628211); }

static void probe_dot(FCEUContext *ctx, int dot) {
    PPUState *p = &ctx->ppu;
    p->linestartts = (int)ctx->cpu.timestamp * 48 - dot * 16;
    uint8 result = ctx->core.ARead[0x2002](ctx, 0x2002);
    beam_hits += !!(result & 0x40);
    ++beam_reads;
    hash_value(result);
    hash_value(p->RefreshAddr);
    hash_value(p->TempAddr);
    hash_value(p->firsttile);
    hash_value(p->Pline - p->Plinef);
    hash_value(p->pshift[0]);
    hash_value(p->pshift[1]);
    hash_value(p->atlatch);
    hash_value(p->PPU_status);
    hash_value(p->sphitx);
    hash_value(p->tofix);
}

static void begin_row(FCEUContext *ctx, uint8 *line, int address, int fine, int mask) {
    PPUState *p = &ctx->ppu;
    p->Plinef = p->Pline = line;
    p->firsttile = 0;
    p->tofix = 1;
    p->XOffset = fine;
    p->regs[1] = mask;
    p->RefreshAddr = address;
    p->TempAddr = address;
    p->sphitx = 0x100;
    p->PPU_status = p->PPUGenLatch = p->vtoggle = 0;
    p->pshift[0] = 0x1234fedc;
    p->pshift[1] = 0xbaad5678;
    p->atlatch = 11;
}

static DECLFW(sweep_scanline) {
    PPUState saved = ctx->ppu;
    uint8 line[288];
    const int masks[] = {0, 0x0a, 0x14, 0x1e};
    ctx->core.BWrite[0x2000] = control;
    beam_reads = beam_hits = 0;
    beam_digest = UINT64_C(14695981039346656037);

    for (int nt = 0; nt < 4; nt++)
        for (int x = 0; x < 32; x++)
            for (int fine = 0; fine < 8; fine++)
                for (int layer = 0; layer < 4; layer++)
                    for (int first = 0; first < 34; first++)
                        for (int last = first + 1; last <= 34; last++) {
                            int y = (x + first + fine) & 31;
                            int addr = ((last & 7) << 12) | (nt << 10) | (y << 5) | x;
                            begin_row(ctx, line, addr, fine, masks[layer]);
                            probe_dot(ctx, first * 8 + (fine ^ 7));
                            ctx->core.BWrite[0x2005](ctx, 0x2005, 255 - fine);
                            ctx->ppu.regs[1] = masks[(last + layer) & 3];
                            probe_dot(ctx, last * 8);
                        }

    /* Read around the leading edge and the x=255 limit. */
    for (int x = 0; x < 256; x++)
        for (int fine = 0; fine < 8; fine++)
            for (int y = 0; y < 30; y++)
                for (int mask = 0; mask < 2; mask++) {
                    memset(line, 0xff, sizeof(line));
                    begin_row(ctx, line, (fine << 12) | (y << 5) | 3, fine, 0x18 | (mask << 1));
                    ctx->ppu.sphitx = x;
                    ctx->ppu.sphitdata = y & 1 ? 0x80 : 0x7f;
                    for (int d = x + 14; d <= x + 24 && d <= 272; d++)
                        probe_dot(ctx, d);
                    probe_dot(ctx, 272);
                }
    ctx->ppu = saved;
    control(ctx, A, V);
}

void arm_beam_test(uint8 *ram) {
    FCEUContext *ctx = console(ram);
    control = ctx->core.BWrite[0x2000];
    ctx->core.BWrite[0x2000] = sweep_scanline;
    beam_reads = beam_hits = beam_digest = 0;
}

void beam_result(uint64_t *out) {
    out[0] = beam_reads;
    out[1] = beam_hits;
    out[2] = beam_digest;
}
