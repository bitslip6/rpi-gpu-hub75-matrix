/* Pin-free unit tests for RP1 PIO hardware-timed PIN_OE module. */
#define _GNU_SOURCE
#include "fake_pio_oe.h"
#include "pio_oe.h"
#include "rpihub75.h"
#include <assert.h>
#include <errno.h>
#include <sched.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static void test_table_and_assembly(void) {
    uint32_t table[H75_PIO_OE_MAX_STEPS] = {0};
    uint32_t steps = 0;

    /* 32 rows x 11 planes, 130 ns LSB @ 200 MHz (5 ns/cycle) -> exact integer cycles. */
    assert(h75_pio_oe_build_table(192, 32, 11, 130, false, false, 200000000u, table, &steps) == H75_OK);
    assert(steps == 352);
    for (uint32_t row = 0; row < 32; row++) {
        for (uint32_t p = 0; p < 11; p++) {
            uint32_t expected_cycles = 26u << p;
            assert(table[row * 11u + p] == expected_cycles - 1u);
        }
    }

    /* Plane-major layout: all 32 rows of plane p share table[p*32 + row]. */
    assert(h75_pio_oe_build_table(192, 32, 11, 130, true, false, 200000000u, table, &steps) == H75_OK);
    assert(steps == 352);
    for (uint32_t p = 0; p < 11; p++) {
        uint32_t expected = (26u << p) - 1u;
        for (uint32_t row = 0; row < 32; row++)
            assert(table[p * 32u + row] == expected);
    }

    /* Video-record width-scaled sub-frame BCM:
     * width=192 -> 32 rows x 15 slices = 480 steps (33.28 us slices, fully overlapped);
     * width=64  -> 32 rows x 22 slices = 704 steps (16.64 us slices);
     * both preserve exact total cycle count (32 * 26 * 2047). */
    assert(h75_pio_oe_build_table(192, 32, 11, 130, true, true, 200000000u, table, &steps) == H75_OK);
    assert(steps == 32u * 15u);
    uint64_t total_cycles = 0;
    for (uint32_t i = 0; i < steps; i++)
        total_cycles += (uint64_t)table[i] + 1ULL;
    assert(total_cycles == 32ULL * 26ULL * 2047ULL);

    assert(h75_pio_oe_build_table(64, 32, 11, 130, true, true, 200000000u, table, &steps) == H75_OK);
    assert(steps == 32u * 22u);
    total_cycles = 0;
    for (uint32_t i = 0; i < steps; i++)
        total_cycles += (uint64_t)table[i] + 1ULL;
    assert(total_cycles == 32ULL * 26ULL * 2047ULL);

    /* Clamping: 1 ns @ 200 MHz clamps to 1 cycle (word 0). */
    assert(h75_pio_oe_build_table(64, 16, 1, 1, false, false, 200000000u, table, &steps) == H75_OK);
    assert(steps == 16 && table[0] == 0);

    /* Validation failures. */
    assert(h75_pio_oe_build_table(0, 32, 11, 130, false, false, 200000000u, table, &steps) == H75_INVALID);
    assert(h75_pio_oe_build_table(192, 0, 11, 130, false, false, 200000000u, table, &steps) == H75_INVALID);
    assert(h75_pio_oe_build_table(192, 32, 0, 130, false, false, 200000000u, table, &steps) == H75_INVALID);
    assert(h75_pio_oe_build_table(192, 32, 12, 130, false, false, 200000000u, table, &steps) == H75_INVALID);
    assert(h75_pio_oe_build_table(192, 32, 11, 0, false, false, 200000000u, table, &steps) == H75_INVALID);
    assert(h75_pio_oe_build_table(192, 32, 11, 130, false, false, 0, table, &steps) == H75_INVALID);

    /* Origin-0-relative assembly verification (RP1 firmware relocates JMP by +origin). */
    uint16_t instrs[H75_PIO_OE_PROGRAM_LEN];
    h75_pio_oe_assemble(ADDRESS_STROBE, instrs);
    assert(instrs[0] == 0x90a0u);
    assert(instrs[1] == 0xb047u);
    assert(instrs[2] == (uint16_t)(0x3080u | (ADDRESS_STROBE & 31u)));
    assert(instrs[3] == (uint16_t)(0x3000u | (ADDRESS_STROBE & 31u)));
    assert(instrs[4] == 0x0084u);
    assert(instrs[5] == 0x90a0u);
    assert(instrs[6] == 0x1005u);
}

static void test_lifecycle_light_dma_and_fallback(void) {
    /* 1. Light TX DMA + top-of-memory origin 25 (real Pi 5 allocation) + clean teardown. */
    h75_fake_pio_reset();
    atomic_store(&h75_fake_pio_origin, 25);
    h75_pio_oe pio = {0};
    char err[256] = {0};
    assert(h75_pio_oe_start(&pio, 192, 32, 11, 130, true, false, err, sizeof(err)) == H75_OK);
    assert(pio.light_dma && pio.origin == 25 && pio.steps == 352);
    assert(pio.batch_frames == H75_PIO_OE_DMA_TARGET_BYTES / (352u * (uint32_t)sizeof(uint32_t)));
    assert(pio.xfer_bytes == pio.steps * pio.batch_frames * (uint32_t)sizeof(uint32_t));
    assert(atomic_load(&h75_fake_pio_used_light_dma));
    assert(atomic_load(&h75_fake_pio_last_buf_count) == H75_PIO_OE_DMA_BUFS);
    assert(atomic_load(&h75_fake_pio_feeder_sched_calls) == 1);
    assert(atomic_load(&h75_fake_pio_feeder_last_policy) == SCHED_FIFO);
    assert(atomic_load(&h75_fake_pio_feeder_last_prio) == H75_PIO_OE_FEEDER_PRIO);
    assert(atomic_load(&h75_fake_pio_add_program_calls) == 1);
    assert(atomic_load(&h75_fake_pio_is_claimed) && atomic_load(&h75_fake_pio_is_enabled));
    assert(atomic_load(&h75_fake_pio_ie_sets) == 2); /* both LATCH and OE input-enabled */
    assert(atomic_load(&h75_fake_pio_func_pio_sets) == 1);
    assert(atomic_load(&h75_fake_pio_pindir_after_mux));
    /* Raw submitted instructions stay origin-0-relative; firmware relocates JMP once. */
    assert(h75_fake_pio_last_instrs[4] == 0x0084u);
    assert(h75_fake_pio_last_instrs[6] == 0x1005u);
    assert(h75_fake_pio_relocated_instrs[4] == (uint16_t)(0x0080u | 29u));
    assert(h75_fake_pio_relocated_instrs[6] == (uint16_t)(0x1000u | 30u));
    assert(h75_fake_pio_last_xfer_bytes == pio.xfer_bytes);
    /* Every batched frame copy must match frame 0 identically. */
    for (uint32_t b = 1; b < pio.batch_frames; b++)
        assert(memcmp(pio.durations, pio.durations + (size_t)b * pio.steps,
                      pio.steps * sizeof(uint32_t)) == 0);
    /* Let feeder run several transfers; verify telemetry counts xfers and 0 underruns. */
    for (unsigned i = 0; i < 100 && atomic_load(&pio.dma_xfers) < 6; i++) {
        struct timespec t = {0, 500000};
        nanosleep(&t, NULL);
    }
    assert(atomic_load(&pio.dma_xfers) >= 6);
    assert(atomic_load(&pio.dma_underruns) == 0);
    /* Clean resync preserves cumulative xfers and increments resyncs + underruns. */
    const uint64_t xfers_before = atomic_load(&pio.dma_xfers);
    assert(h75_pio_oe_resync(&pio, 192, 32, 11, 130, true, false, err, sizeof(err)) == H75_OK);
    assert(atomic_load(&pio.resyncs) == 1);
    assert(atomic_load(&pio.dma_underruns) == 1);
    assert(atomic_load(&pio.dma_xfers) >= xfers_before);
    assert(atomic_load(&h75_fake_pio_opens) == 2 && atomic_load(&h75_fake_pio_closes) == 1);
    h75_pio_oe_stop(&pio);
    assert(atomic_load(&h75_fake_pio_func_rio_restores) == 2);
    assert(atomic_load(&h75_fake_pio_exec_drains) == 2);
    assert(!atomic_load(&h75_fake_pio_is_enabled) && !atomic_load(&h75_fake_pio_is_claimed));
    assert(atomic_load(&h75_fake_pio_opens) == 2 && atomic_load(&h75_fake_pio_closes) == 2);

    /* 1b. Video-record mode at width=192 submits the batched 480-step interleaved table. */
    h75_fake_pio_reset();
    atomic_store(&h75_fake_pio_origin, 25);
    assert(h75_pio_oe_start(&pio, 192, 32, 11, 130, true, true, err, sizeof(err)) == H75_OK);
    assert(pio.steps == 32u * 15u);
    assert(pio.batch_frames >= 1u && pio.xfer_bytes == pio.steps * pio.batch_frames * sizeof(uint32_t));
    assert(h75_fake_pio_last_xfer_bytes == pio.xfer_bytes);
    h75_pio_oe_stop(&pio);

    /* 1c. Trimmed active_bits (e.g. 8 bits from --auto-trim-dark) + EPERM on feeder RT
     * + underrun telemetry detection when FIFO goes empty after priming. */
    h75_fake_pio_reset();
    atomic_store(&h75_fake_pio_feeder_sched_error, EPERM);
    assert(h75_pio_oe_start(&pio, 192, 32, 8, 130, true, true, err, sizeof(err)) == H75_OK);
    assert(pio.steps == 32u * 8u);
    assert(pio.batch_frames == H75_PIO_OE_DMA_TARGET_BYTES / (pio.steps * (uint32_t)sizeof(uint32_t)));
    assert(h75_fake_pio_last_xfer_bytes == pio.xfer_bytes);
    atomic_store(&h75_fake_pio_force_empty, true);
    for (unsigned i = 0; i < 100 && atomic_load(&pio.dma_underruns) == 0; i++) {
        struct timespec t = {0, 500000};
        nanosleep(&t, NULL);
    }
    assert(atomic_load(&pio.dma_xfers) >= 4);
    assert(atomic_load(&pio.dma_underruns) >= 1);
    h75_pio_oe_stop(&pio);

    /* 2. Automatic fallback to CONFIG_XFER32 when CONFIG_XFER_V2 returns ENOTTY. */
    h75_fake_pio_reset();
    atomic_store(&h75_fake_pio_v2_error, ENOTTY);
    assert(h75_pio_oe_start(&pio, 64, 16, 4, 130, false, false, err, sizeof(err)) == H75_OK);
    assert(!pio.light_dma && !atomic_load(&h75_fake_pio_used_light_dma));
    assert(atomic_load(&h75_fake_pio_last_buf_count) == H75_PIO_OE_DMA_BUFS);
    assert(pio.steps == 64 && h75_fake_pio_last_xfer_bytes == pio.xfer_bytes);
    h75_pio_oe_stop(&pio);
    assert(!atomic_load(&h75_fake_pio_is_claimed));

    /* 3. Missing /dev/pio0 permission reports actionable non-root gpio group hint. */
    h75_fake_pio_reset();
    atomic_store(&h75_fake_pio_open_error, EACCES);
    assert(h75_pio_oe_start(&pio, 192, 32, 11, 130, true, false, err, sizeof(err)) == H75_IO);
    assert(strstr(err, "gpio") != NULL);
    assert(atomic_load(&h75_fake_pio_closes) == 0);
}

int main(void) {
    test_table_and_assembly();
    test_lifecycle_light_dma_and_fallback();
    puts("PIO hardware OE module tests passed (fake /dev/pio0 only)");
    return 0;
}
