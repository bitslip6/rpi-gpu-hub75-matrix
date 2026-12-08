#ifndef H75_PIO_OE_H
#define H75_PIO_OE_H

#include "hub75_runtime.h"
#include "weighted_bcm.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    H75_PIO_OE_DEFAULT_HZ = 200000000u,
    H75_PIO_OE_MAX_STEPS = H75_WEIGHTED_MAX_SCHEDULE_STEPS,
    H75_PIO_OE_PROGRAM_LEN = 7u,
    H75_PIO_OE_DRAIN_OFFSET = 5u,
    H75_PIO_OE_DMA_BUFS = 4u,
    H75_PIO_OE_DMA_TARGET_BYTES = 32768u,
    H75_PIO_OE_FEEDER_PRIO = 20u
};

typedef struct {
    int fd;
    int sm;
    uint16_t origin;
    uint32_t pio_hz;
    uint32_t steps;        /* steps per single full weighted BCM frame */
    uint32_t batch_frames; /* repeated frames packed into each DMA bounce buffer */
    uint32_t xfer_bytes;   /* steps * batch_frames * sizeof(uint32_t) */
    uint32_t oe_pin;
    uint32_t latch_pin;
    uint32_t *durations;   /* steps * batch_frames countdown words (cycles - 1) */
    bool claimed;
    bool loaded;
    bool initialized;
    bool muxed;
    bool enabled;
    bool light_dma;
    bool feeder_started;
    atomic_bool stop;
    atomic_bool primed;
    atomic_int feeder_errno;
    atomic_uint_fast64_t dma_xfers;
    atomic_uint_fast64_t dma_underruns;
    atomic_uint_fast64_t resyncs;
    pthread_t feeder_thread;
} h75_pio_oe;

/* Convert weighted plane durations (pwm_lsb_ns << plane) into RP1 PIO countdown
 * words (cycles - 1) for a 1-cycle-per-iteration jmp y-- loop at pio_hz.
 * Exposed for pin-free unit tests. */
h75_status h75_pio_oe_build_table(uint32_t width, uint32_t rows, uint32_t bits,
                                  uint32_t lsb_ns, bool plane_major,
                                  bool video_record, uint32_t pio_hz,
                                  uint32_t *table, uint32_t *steps_out);

/* Assemble the 7-instruction origin-0-relative RP1 PIO program for
 * hardware-timed PIN_OE pulses triggered by ADDRESS_STROBE (latch_pin)
 * rising->falling edge, with a blanked shutdown drain loop at
 * H75_PIO_OE_DRAIN_OFFSET. RP1 firmware's PIO_ADD_PROGRAM automatically adds
 * the allocated origin to every JMP instruction. */
void h75_pio_oe_assemble(uint32_t latch_pin,
                         uint16_t instrs[H75_PIO_OE_PROGRAM_LEN]);

/* Open /dev/pio0, claim one SM, configure TX DMA (preferring light DMA via
 * CONFIG_XFER_V2 with CONFIG_XFER32 fallback), mux ADDRESS_OE to PIO (starting
 * HIGH/blank), enable input buffers on ADDRESS_STROBE & ADDRESS_OE, and start
 * the housekeeping-CPU DMA feeder thread. Zero-initialize *pio before calling. */
h75_status h75_pio_oe_start(h75_pio_oe *pio, uint32_t width, uint32_t rows,
                            uint32_t bits, uint32_t lsb_ns, bool plane_major,
                            bool video_record, char *err_buf, size_t err_size);

/* Blank ADDRESS_OE via RIO mux restore, drain any in-flight DMA buffer at full
 * speed, join feeder thread, unclaim SM, and close /dev/pio0. Safe on partially
 * initialized or zero-initialized state. */
void h75_pio_oe_stop(h75_pio_oe *pio);

/* Cleanly stop and restart PIO OE while panels are blanked (preserving
 * cumulative telemetry counters and incrementing resyncs + dma_underruns) to
 * re-lock the duration stream to step 0 after a detected phase slip or DMA
 * stall. Caller must ensure panels are blanked and CPU3 is at a frame boundary. */
h75_status h75_pio_oe_resync(h75_pio_oe *pio, uint32_t width, uint32_t rows,
                             uint32_t bits, uint32_t lsb_ns, bool plane_major,
                             bool video_record, char *err_buf, size_t err_size);

#endif
