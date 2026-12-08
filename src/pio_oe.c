#define _GNU_SOURCE
#include "pio_oe.h"
#include "rpihub75.h"
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

#ifdef H75_PIO_OE_TESTING
#include <misc/rp1_pio_if.h>
extern int h75_fake_pio_open(const char *path, int flags);
extern int h75_fake_pio_close(int fd);
extern int h75_fake_pio_ioctl(int fd, unsigned long req, void *arg);
extern uint32_t h75_fake_pio_clock_hz(void);
extern int h75_fake_pio_set_feeder_sched(int policy, int prio);
#define PIO_OPEN h75_fake_pio_open
#define PIO_CLOSE h75_fake_pio_close
#define PIO_IOCTL h75_fake_pio_ioctl
#define PIO_CLOCK_HZ h75_fake_pio_clock_hz
#define PIO_SET_FEEDER_SCHED(pol, sp) h75_fake_pio_set_feeder_sched((pol), (sp)->sched_priority)
#else
#include <misc/rp1_pio_if.h>
#define PIO_OPEN open
#define PIO_CLOSE close
#define PIO_IOCTL ioctl
#define PIO_SET_FEEDER_SCHED(pol, sp) pthread_setschedparam(pthread_self(), (pol), (sp))

static uint32_t read_pio_clock_hz(void) {
    FILE *f = fopen("/sys/kernel/debug/clk/clk_sys/clk_rate", "r");
    if (!f)
        return H75_PIO_OE_DEFAULT_HZ;
    unsigned long hz = 0;
    bool ok = fscanf(f, "%lu", &hz) == 1 && hz >= 1000000UL && hz <= 1000000000UL;
    fclose(f);
    return ok ? (uint32_t)hz : H75_PIO_OE_DEFAULT_HZ;
}
#define PIO_CLOCK_HZ read_pio_clock_hz
#endif

static void set_error(char *buf, size_t size, const char *what, int err) {
    if (!buf || !size)
        return;
    if (err == EACCES || err == EPERM) {
        snprintf(buf, size,
                 "PIO OE (%s): %s; add your user to the 'gpio' group (for /dev/pio0) or run as root",
                 what, strerror(err));
    } else if (err) {
        snprintf(buf, size, "PIO OE (%s): %s", what, strerror(err));
    } else {
        snprintf(buf, size, "PIO OE: %s", what);
    }
}

h75_status h75_pio_oe_build_table(uint32_t width, uint32_t rows, uint32_t bits,
                                  uint32_t lsb_ns, bool plane_major,
                                  bool video_record, uint32_t pio_hz,
                                  uint32_t *table, uint32_t *steps_out) {
    if (!table || !steps_out || !width || (rows != 16u && rows != 32u) ||
        bits < 1u || bits > 11u || !lsb_ns || !pio_hz)
        return H75_INVALID;
    h75_weighted_plane_slice slices[H75_WEIGHTED_MAX_PLANE_SWEEPS];
    uint32_t slice_count = 0;
    h75_status st = h75_weighted_build_plane_slices(bits, lsb_ns, width, video_record,
                                                    slices, &slice_count);
    if (st != H75_OK)
        return st;
    const uint32_t steps = rows * slice_count;
    if (steps > H75_PIO_OE_MAX_STEPS)
        return H75_INVALID;
    uint32_t slice_words[H75_WEIGHTED_MAX_PLANE_SWEEPS];
    for (uint32_t i = 0; i < slice_count; i++) {
        const uint64_t ns = slices[i].duration_ns;
        /* Nearest integer PIO cycles without overflow; clamp to [1, UINT32_MAX]. */
        uint64_t cycles = (ns / 1000000000ULL) * pio_hz +
                          ((ns % 1000000000ULL) * pio_hz + 500000000ULL) / 1000000000ULL;
        if (cycles < 1ULL)
            cycles = 1ULL;
        if (cycles > UINT32_MAX)
            cycles = UINT32_MAX;
        slice_words[i] = (uint32_t)(cycles - 1ULL);
    }
    for (uint32_t step = 0; step < steps; step++) {
        const uint32_t slice_idx = plane_major ? step / rows : step % slice_count;
        table[step] = slice_words[slice_idx];
    }
    *steps_out = steps;
    return H75_OK;
}

void h75_pio_oe_assemble(uint32_t latch_pin,
                         uint16_t instrs[H75_PIO_OE_PROGRAM_LEN]) {
    const uint16_t lat = (uint16_t)(latch_pin & 31u);
    /* Origin-0-relative program; RP1 firmware's PIO_ADD_PROGRAM automatically
     * relocates every JMP instruction by adding the allocated origin offset.
     * 1 mandatory side-set bit (bit 12) drives ADDRESS_OE: 1 = BLANK, 0 = LIT.
     * Wrap target = origin + 0, wrap = origin + 4. */
    instrs[0] = 0x90a0u;                                    /* pull block        side 1 */
    instrs[1] = 0xb047u;                                    /* mov y, osr        side 1 */
    instrs[2] = (uint16_t)(0x3080u | lat);                  /* wait 1 gpio LAT   side 1 */
    instrs[3] = (uint16_t)(0x3000u | lat);                  /* wait 0 gpio LAT   side 1 */
    instrs[4] = (uint16_t)(0x0080u | 4u);                   /* jmp y--, 4        side 0 */
    /* Shutdown drain loop outside wrap: consumes remaining DMA words blanked. */
    instrs[5] = 0x90a0u;                                    /* pull block        side 1 */
    instrs[6] = (uint16_t)(0x1000u | H75_PIO_OE_DRAIN_OFFSET); /* jmp 5          side 1 */
}

static void *pio_oe_feeder_main(void *arg) {
    h75_pio_oe *pio = arg;
    /* Best-effort low-priority SCHED_FIFO on housekeeping CPUs (strictly below
     * scanner priority 80) so FFmpeg/shader bursts cannot starve DMA refills.
     * Silently ignore EPERM for normal non-root operation. */
    struct sched_param sp = {.sched_priority = H75_PIO_OE_FEEDER_PRIO};
    (void)PIO_SET_FEEDER_SCHED(SCHED_FIFO, &sp);

    const uint32_t bytes = pio->xfer_bytes;
    while (!atomic_load_explicit(&pio->stop, memory_order_acquire)) {
        const uint64_t xfer_count = atomic_load_explicit(&pio->dma_xfers, memory_order_relaxed);
        /* Check TX FIFO empty BEFORE refilling once all bounce buffers have
         * been primed: batched ~32 KiB buffers reduce this mailbox check to
         * ~4-15 Hz and catch real underruns before the next refill hides them. */
        if (xfer_count >= H75_PIO_OE_DMA_BUFS &&
            !atomic_load_explicit(&pio->stop, memory_order_acquire)) {
            struct rp1_pio_sm_fifo_state_args fs = {.sm = (uint16_t)pio->sm, .tx = 1};
            if (PIO_IOCTL(pio->fd, PIO_IOC_SM_FIFO_STATE, &fs) >= 0 && fs.empty &&
                !atomic_load_explicit(&pio->stop, memory_order_acquire)) {
                atomic_fetch_add_explicit(&pio->dma_underruns, 1, memory_order_relaxed);
            }
        }
        struct rp1_pio_sm_xfer_data32_args xfer = {
            .sm = (uint16_t)pio->sm,
            .dir = RP1_PIO_DIR_TO_SM,
            .data_bytes = bytes,
            .data = pio->durations
        };
        /* Signal primed right before/after first submission so scanner can start. */
        if (!atomic_load_explicit(&pio->primed, memory_order_relaxed))
            atomic_store_explicit(&pio->primed, true, memory_order_release);
        if (PIO_IOCTL(pio->fd, PIO_IOC_SM_XFER_DATA32, &xfer) < 0) {
            int err = errno;
            if (err == EINTR) {
                if (atomic_load_explicit(&pio->stop, memory_order_acquire))
                    break;
                continue;
            }
            if (!atomic_load_explicit(&pio->stop, memory_order_acquire))
                atomic_store_explicit(&pio->feeder_errno, err ? err : EIO, memory_order_release);
            break;
        }
        atomic_fetch_add_explicit(&pio->dma_xfers, 1, memory_order_relaxed);
    }
    atomic_store_explicit(&pio->primed, true, memory_order_release);
    return NULL;
}

static void init_housekeeping_attr(pthread_attr_t *attr) {
    pthread_attr_init(attr);
#ifndef H75_PIO_OE_TESTING
    long ncpu = sysconf(_SC_NPROCESSORS_CONF);
    if (ncpu > 1) {
        cpu_set_t hk;
        CPU_ZERO(&hk);
        for (long i = 0; i < ncpu && i < CPU_SETSIZE; i++) {
            if (i != 3)
                CPU_SET((size_t)i, &hk);
        }
        (void)pthread_attr_setaffinity_np(attr, sizeof(hk), &hk);
    }
#endif
}

h75_status h75_pio_oe_start(h75_pio_oe *pio, uint32_t width, uint32_t rows,
                            uint32_t bits, uint32_t lsb_ns, bool plane_major,
                            bool video_record, char *err_buf, size_t err_size) {
    if (!pio)
        return H75_INVALID;
    *pio = (h75_pio_oe){.fd = -1, .sm = -1, .oe_pin = ADDRESS_OE,
                        .latch_pin = ADDRESS_STROBE};
    atomic_init(&pio->stop, false);
    atomic_init(&pio->primed, false);
    atomic_init(&pio->feeder_errno, 0);
    atomic_init(&pio->dma_xfers, 0);
    atomic_init(&pio->dma_underruns, 0);
    atomic_init(&pio->resyncs, 0);

    if (pio->oe_pin >= RP1_PIO_GPIO_COUNT || pio->latch_pin >= RP1_PIO_GPIO_COUNT) {
        set_error(err_buf, err_size, "OE/LATCH pin outside RP1 bank 0", EINVAL);
        return H75_UNSUPPORTED;
    }

    pio->pio_hz = PIO_CLOCK_HZ();
    uint32_t single_frame[H75_PIO_OE_MAX_STEPS] = {0};
    uint32_t steps = 0;
    h75_status st = h75_pio_oe_build_table(width, rows, bits, lsb_ns, plane_major,
                                           video_record, pio->pio_hz, single_frame, &steps);
    if (st != H75_OK) {
        set_error(err_buf, err_size, "invalid geometry/timing for PIO OE", EINVAL);
        return st;
    }
    const uint32_t frame_bytes = steps * (uint32_t)sizeof(uint32_t);
    uint32_t batch_frames = H75_PIO_OE_DMA_TARGET_BYTES / frame_bytes;
    if (batch_frames < 1u)
        batch_frames = 1u;
    const uint32_t xfer_bytes = batch_frames * frame_bytes;
    uint32_t *table = NULL;
    if (posix_memalign((void **)&table, 64, xfer_bytes)) {
        set_error(err_buf, err_size, "allocating duration table", ENOMEM);
        return H75_MEMORY;
    }
    for (uint32_t b = 0; b < batch_frames; b++)
        memcpy(table + (size_t)b * steps, single_frame, frame_bytes);
    pio->durations = table;
    pio->steps = steps;
    pio->batch_frames = batch_frames;
    pio->xfer_bytes = xfer_bytes;

    pio->fd = PIO_OPEN("/dev/pio0", O_RDWR | O_CLOEXEC);
    if (pio->fd < 0) {
        set_error(err_buf, err_size, "open /dev/pio0", errno);
        h75_pio_oe_stop(pio);
        return H75_IO;
    }

    /* Claim one free SM without disturbing other SMs. */
    struct rp1_pio_sm_claim_args claim = {0};
    for (int i = 0; i < RP1_PIO_SM_COUNT; i++) {
        claim.mask = (uint16_t)(1u << i);
        if (PIO_IOCTL(pio->fd, PIO_IOC_SM_CLAIM, &claim) >= 0) {
            pio->sm = i;
            pio->claimed = true;
            break;
        }
    }
    if (!pio->claimed) {
        set_error(err_buf, err_size, "no free RP1 PIO state machine", EBUSY);
        h75_pio_oe_stop(pio);
        return H75_BUSY;
    }

    /* Load origin-0-relative program once; RP1 firmware allocates an offset and
     * automatically relocates every JMP instruction by +origin. Never pre-add
     * origin or reload with pre-relocated targets (that double-relocates JMP!). */
    struct rp1_pio_add_program_args prog = {
        .num_instrs = H75_PIO_OE_PROGRAM_LEN,
        .origin = RP1_PIO_ORIGIN_ANY
    };
    h75_pio_oe_assemble(pio->latch_pin, prog.instrs);
    int origin = PIO_IOCTL(pio->fd, PIO_IOC_ADD_PROGRAM, &prog);
    if (origin < 0) {
        set_error(err_buf, err_size, "ADD_PROGRAM", errno);
        h75_pio_oe_stop(pio);
        return H75_IO;
    }
    pio->origin = (uint16_t)origin;
    pio->loaded = true;

    /* clkdiv = 1.0 (full 200 MHz -> 5.0 ns/cycle); 1 mandatory side-set bit on ADDRESS_OE;
     * TX FIFO joined (8 words) for maximum DMA buffering headroom. */
    struct rp1_pio_sm_init_args init = {
        .sm = (uint16_t)pio->sm,
        .initial_pc = pio->origin,
        .config = {
            .clkdiv = 1u << 16,
            .execctrl = ((uint32_t)(pio->origin + 4u) << 12) |
                        ((uint32_t)pio->origin << 7),
            .shiftctrl = (1u << 30) | (1u << 19), /* FJOIN_TX | OUT_SHIFTDIR */
            .pinctrl = (1u << 29) | (pio->oe_pin << 10)
        }
    };
    if (PIO_IOCTL(pio->fd, PIO_IOC_SM_INIT, &init) < 0) {
        set_error(err_buf, err_size, "SM_INIT", errno);
        h75_pio_oe_stop(pio);
        return H75_IO;
    }
    pio->initialized = true;

    struct rp1_pio_sm_clear_fifos_args clear = {.sm = (uint16_t)pio->sm};
    if (PIO_IOCTL(pio->fd, PIO_IOC_SM_CLEAR_FIFOS, &clear) < 0) {
        set_error(err_buf, err_size, "CLEAR_FIFOS", errno);
        h75_pio_oe_stop(pio);
        return H75_IO;
    }
    struct rp1_pio_sm_restart_args restart = {.mask = (uint16_t)(1u << pio->sm)};
    if (PIO_IOCTL(pio->fd, PIO_IOC_SM_RESTART, &restart) < 0) {
        set_error(err_buf, err_size, "SM_RESTART", errno);
        h75_pio_oe_stop(pio);
        return H75_IO;
    }

    /* Prefer light TX DMA (6.18+ kernel; FL_DMA_CYCLE is RX-only in rp1-pio.ko);
     * fall back to standard CONFIG_XFER32 on older kernels. Use 4 bounce buffers
     * (max DMA_BOUNCE_BUFFER_COUNT in rp1-pio.ko) for maximum refill headroom. */
    const uint32_t buf_bytes = pio->xfer_bytes;
    struct rp1_pio_sm_config_xfer_v2_args v2 = {
        .sm = (uint16_t)pio->sm,
        .dir = RP1_PIO_DIR_TO_SM,
        .flags = RP1_PIO_SM_CONFIG_XFER_FL_DMA_PREFER_LIGHT,
        .buf_size = buf_bytes,
        .buf_count = H75_PIO_OE_DMA_BUFS
    };
    if (PIO_IOCTL(pio->fd, PIO_IOC_SM_CONFIG_XFER_V2, &v2) >= 0) {
        pio->light_dma = true;
    } else {
        struct rp1_pio_sm_config_xfer32_args cfg = {
            .sm = (uint16_t)pio->sm,
            .dir = RP1_PIO_DIR_TO_SM,
            .buf_size = buf_bytes,
            .buf_count = H75_PIO_OE_DMA_BUFS
        };
        if (PIO_IOCTL(pio->fd, PIO_IOC_SM_CONFIG_XFER32, &cfg) < 0) {
            set_error(err_buf, err_size, "CONFIG_XFER32 (PIO DMA)", errno);
            h75_pio_oe_stop(pio);
            return H75_IO;
        }
    }

    /* Drive ADDRESS_OE HIGH (blank) inside PIO BEFORE muxing the pad from RIO
     * to PIO, initialize the pad, enable input buffers on BOTH latch_pin (for
     * PIO wait) and oe_pin (for CPU3 RIO->In blank-completion handshake), mux
     * oe_pin to PIO, and then enable the PIO output driver (matching the proven
     * RP1 PIO pin-bringup order). */
    const uint32_t oe_mask = 1u << pio->oe_pin;
    struct rp1_pio_sm_set_pins_args blank_pin = {
        .sm = (uint16_t)pio->sm, .values = oe_mask, .mask = oe_mask
    };
    if (PIO_IOCTL(pio->fd, PIO_IOC_SM_SET_PINS, &blank_pin) < 0) {
        set_error(err_buf, err_size, "SM_SET_PINS blank", errno);
        h75_pio_oe_stop(pio);
        return H75_IO;
    }
    struct rp1_gpio_init_args oe_init = {.gpio = (uint16_t)pio->oe_pin};
    if (PIO_IOCTL(pio->fd, PIO_IOC_GPIO_INIT, &oe_init) < 0) {
        set_error(err_buf, err_size, "GPIO_INIT OE", errno);
        h75_pio_oe_stop(pio);
        return H75_IO;
    }
    struct rp1_gpio_set_args ie_latch = {.gpio = (uint16_t)pio->latch_pin, .value = 1};
    if (PIO_IOCTL(pio->fd, PIO_IOC_GPIO_SET_INPUT_ENABLED, &ie_latch) < 0) {
        set_error(err_buf, err_size, "GPIO_SET_INPUT_ENABLED latch", errno);
        h75_pio_oe_stop(pio);
        return H75_IO;
    }
    struct rp1_gpio_set_args ie_oe = {.gpio = (uint16_t)pio->oe_pin, .value = 1};
    if (PIO_IOCTL(pio->fd, PIO_IOC_GPIO_SET_INPUT_ENABLED, &ie_oe) < 0) {
        set_error(err_buf, err_size, "GPIO_SET_INPUT_ENABLED OE", errno);
        h75_pio_oe_stop(pio);
        return H75_IO;
    }
    struct rp1_gpio_set_function_args fn = {
        .gpio = (uint16_t)pio->oe_pin, .fn = RP1_GPIO_FUNC_PIO
    };
    if (PIO_IOCTL(pio->fd, PIO_IOC_GPIO_SET_FUNCTION, &fn) < 0) {
        set_error(err_buf, err_size, "GPIO_SET_FUNCTION PIO", errno);
        h75_pio_oe_stop(pio);
        return H75_IO;
    }
    pio->muxed = true;
    struct rp1_pio_sm_set_pindirs_args dir = {
        .sm = (uint16_t)pio->sm, .dirs = oe_mask, .mask = oe_mask
    };
    if (PIO_IOCTL(pio->fd, PIO_IOC_SM_SET_PINDIRS, &dir) < 0) {
        set_error(err_buf, err_size, "SM_SET_PINDIRS output", errno);
        h75_pio_oe_stop(pio);
        return H75_IO;
    }

    struct rp1_pio_sm_set_enabled_args enable = {
        .mask = (uint16_t)(1u << pio->sm), .enable = 1
    };
    if (PIO_IOCTL(pio->fd, PIO_IOC_SM_SET_ENABLED, &enable) < 0) {
        set_error(err_buf, err_size, "SM_SET_ENABLED", errno);
        h75_pio_oe_stop(pio);
        return H75_IO;
    }
    pio->enabled = true;

    pthread_attr_t attr;
    init_housekeeping_attr(&attr);
    int rc = pthread_create(&pio->feeder_thread, &attr, pio_oe_feeder_main, pio);
    pthread_attr_destroy(&attr);
    if (rc != 0) {
        set_error(err_buf, err_size, "starting PIO DMA feeder thread", rc);
        h75_pio_oe_stop(pio);
        return H75_IO;
    }
    pio->feeder_started = true;

    /* Wait for DMA to actually populate the TX FIFO so word 0 is loaded into Y
     * and the SM is parked at `wait 1 gpio LAT` before CPU3 pulses its first LATCH. */
    bool fifo_ready = false;
    for (unsigned i = 0; i < 500; i++) {
        int ferr = atomic_load_explicit(&pio->feeder_errno, memory_order_acquire);
        if (ferr) {
            set_error(err_buf, err_size, "PIO DMA TX transfer", ferr);
            h75_pio_oe_stop(pio);
            return H75_IO;
        }
        if (atomic_load_explicit(&pio->primed, memory_order_acquire)) {
            struct rp1_pio_sm_fifo_state_args fs = {.sm = (uint16_t)pio->sm, .tx = 1};
            /* rp1_pio_sm_fifo_state returns response byte count (> 0) on success! */
            if (PIO_IOCTL(pio->fd, PIO_IOC_SM_FIFO_STATE, &fs) >= 0 && !fs.empty) {
                fifo_ready = true;
                break;
            }
        }
        struct timespec t = {0, 1000000};
        nanosleep(&t, NULL);
    }
    if (!fifo_ready) {
        int ferr = atomic_load_explicit(&pio->feeder_errno, memory_order_acquire);
        set_error(err_buf, err_size, "PIO DMA TX FIFO did not fill", ferr ? ferr : ETIMEDOUT);
        h75_pio_oe_stop(pio);
        return H75_IO;
    }
    return H75_OK;
}

void h75_pio_oe_stop(h75_pio_oe *pio) {
    if (!pio)
        return;
    atomic_store_explicit(&pio->stop, true, memory_order_release);

    /* 1. Immediately return ADDRESS_OE to RIO (FUNCSEL 5, which holds OE HIGH/blank)
     *    before draining DMA so panels stay dark during teardown. */
    if (pio->fd >= 0 && pio->muxed) {
        struct rp1_gpio_set_function_args restore_rio = {
            .gpio = (uint16_t)pio->oe_pin, .fn = 5 /* RP1 GPIO_FUNC_RIO */
        };
        (void)PIO_IOCTL(pio->fd, PIO_IOC_GPIO_SET_FUNCTION, &restore_rio);
        pio->muxed = false;
    }

    /* 2. Re-point the SM cleanly to the blanked drain loop (origin + 5..6) by
     *    briefly disabling, re-initializing PC/wrap, and re-enabling. Unlike
     *    SM_EXEC, this always breaks out of a stalled `wait 1 gpio LAT` and
     *    drains any in-flight DMA buffers at 100 Mwords/s so feeder exits fast. */
    if (pio->fd >= 0 && pio->enabled && pio->loaded && pio->feeder_started) {
        const uint16_t drain_pc = (uint16_t)((pio->origin + H75_PIO_OE_DRAIN_OFFSET) & 31u);
        struct rp1_pio_sm_set_enabled_args off = {
            .mask = (uint16_t)(1u << pio->sm), .enable = 0
        };
        struct rp1_pio_sm_init_args drain_init = {
            .sm = (uint16_t)pio->sm,
            .initial_pc = drain_pc,
            .config = {
                .clkdiv = 1u << 16,
                .execctrl = ((uint32_t)((drain_pc + 1u) & 31u) << 12) |
                            ((uint32_t)drain_pc << 7),
                .shiftctrl = (1u << 30) | (1u << 19),
                .pinctrl = (1u << 29) | (pio->oe_pin << 10)
            }
        };
        struct rp1_pio_sm_set_enabled_args on = {
            .mask = (uint16_t)(1u << pio->sm), .enable = 1
        };
        (void)PIO_IOCTL(pio->fd, PIO_IOC_SM_SET_ENABLED, &off);
        (void)PIO_IOCTL(pio->fd, PIO_IOC_SM_INIT, &drain_init);
        (void)PIO_IOCTL(pio->fd, PIO_IOC_SM_SET_ENABLED, &on);
    }

    if (pio->feeder_started) {
        pthread_join(pio->feeder_thread, NULL);
        pio->feeder_started = false;
    }

    if (pio->fd >= 0 && pio->enabled) {
        struct rp1_pio_sm_set_enabled_args off = {
            .mask = (uint16_t)(1u << pio->sm), .enable = 0
        };
        (void)PIO_IOCTL(pio->fd, PIO_IOC_SM_SET_ENABLED, &off);
        pio->enabled = false;
    }
    if (pio->fd >= 0 && pio->initialized) {
        struct rp1_pio_sm_set_pindirs_args input = {
            .sm = (uint16_t)pio->sm, .dirs = 0, .mask = 1u << pio->oe_pin
        };
        (void)PIO_IOCTL(pio->fd, PIO_IOC_SM_SET_PINDIRS, &input);
        struct rp1_pio_sm_clear_fifos_args clear = {.sm = (uint16_t)pio->sm};
        (void)PIO_IOCTL(pio->fd, PIO_IOC_SM_CLEAR_FIFOS, &clear);
        pio->initialized = false;
    }
    if (pio->fd >= 0 && pio->loaded) {
        struct rp1_pio_remove_program_args rm = {
            .num_instrs = H75_PIO_OE_PROGRAM_LEN, .origin = pio->origin
        };
        (void)PIO_IOCTL(pio->fd, PIO_IOC_REMOVE_PROGRAM, &rm);
        pio->loaded = false;
    }
    if (pio->fd >= 0 && pio->claimed) {
        struct rp1_pio_sm_claim_args unclaim = {.mask = (uint16_t)(1u << pio->sm)};
        (void)PIO_IOCTL(pio->fd, PIO_IOC_SM_UNCLAIM, &unclaim);
        pio->claimed = false;
    }
    if (pio->fd >= 0) {
        PIO_CLOSE(pio->fd);
        pio->fd = -1;
    }
    free(pio->durations);
    pio->durations = NULL;
}

h75_status h75_pio_oe_resync(h75_pio_oe *pio, uint32_t width, uint32_t rows,
                             uint32_t bits, uint32_t lsb_ns, bool plane_major,
                             bool video_record, char *err_buf, size_t err_size) {
    if (!pio)
        return H75_INVALID;
    const uint64_t prev_xfers = atomic_load_explicit(&pio->dma_xfers, memory_order_relaxed);
    const uint64_t prev_underruns = atomic_load_explicit(&pio->dma_underruns, memory_order_relaxed);
    const uint64_t prev_resyncs = atomic_load_explicit(&pio->resyncs, memory_order_relaxed);
    h75_pio_oe_stop(pio);
    h75_status st = h75_pio_oe_start(pio, width, rows, bits, lsb_ns, plane_major,
                                     video_record, err_buf, err_size);
    atomic_fetch_add_explicit(&pio->dma_xfers, prev_xfers, memory_order_relaxed);
    atomic_store_explicit(&pio->dma_underruns, prev_underruns + 1ULL, memory_order_relaxed);
    atomic_store_explicit(&pio->resyncs, prev_resyncs + 1ULL, memory_order_relaxed);
    return st;
}
