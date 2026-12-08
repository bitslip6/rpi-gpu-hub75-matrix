#define _POSIX_C_SOURCE 200809L
#include "weighted_rio.h"
#include "rpihub75.h"
#include <time.h>

/* Tests replace writes/counter reads at compile time. The production object
 * has direct volatile stores and counter reads, not indirect callbacks. */
#ifdef H75_WEIGHTED_RIO_TESTING
extern void h75_weighted_rio_test_write(volatile uint32_t *, uint32_t);
extern uint32_t h75_weighted_rio_test_read(volatile uint32_t *);
extern uint64_t h75_weighted_rio_test_counter(void);
extern uint64_t h75_weighted_rio_test_frequency(void);
#define WRITE(reg, value) h75_weighted_rio_test_write((reg), (value))
#define READ(reg) h75_weighted_rio_test_read((reg))
#define counter_now() h75_weighted_rio_test_counter()
#define counter_frequency() h75_weighted_rio_test_frequency()
#else
#define WRITE(reg, value) (*(reg) = (value))
#define READ(reg) (*(reg))
static inline uint64_t counter_now(void) {
#if defined(__aarch64__)
    uint64_t ticks;
    __asm__ __volatile__("isb; mrs %0, cntvct_el0" : "=r"(ticks) :: "memory");
    return ticks;
#else
    /* Portable pin-free build fallback: busy wait, NEVER an OS sleep. */
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * 1000000000u + (uint64_t)now.tv_nsec;
#endif
}
static uint64_t counter_frequency(void) {
#if defined(__aarch64__)
    uint64_t hz;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(hz));
    return hz;
#else
    return 1000000000u;
#endif
}
#endif

static inline void device_complete(void) {
#if defined(__aarch64__) || defined(__arm__)
    /* Completion at control boundaries only, NOT a barrier per pixel. MMIO
     * must be mapped as Device memory (the existing gpiomem mapping). */
    __asm__ __volatile__("dsb oshst" ::: "memory");
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

static inline uint64_t ns_to_ticks_ceil(uint64_t ns, uint64_t hz) {
    return (ns / 1000000000ULL) * hz +
           ((ns % 1000000000ULL) * hz + 999999999ULL) / 1000000000ULL;
}

h75_status h75_weighted_rio_ticks(uint32_t bits, uint32_t lsb_ns, uint64_t hz,
                                 uint64_t ticks[11]) {
    if (!ticks || bits < 1 || bits > 11 || !lsb_ns || !hz || hz > UINT32_MAX)
        return H75_INVALID;
    for (unsigned plane = 0; plane < bits; plane++) {
        const uint64_t ns = (uint64_t)lsb_ns << plane;
        /* Split to avoid overflow in ns*hz, even at UINT32_MAX settings. */
        ticks[plane] = ns_to_ticks_ceil(ns, hz);
    }
    return H75_OK;
}

void h75_weighted_rio_blank(h75_weighted_rio *s) {
    if (s && s->set && s->clear) {
        WRITE(s->set, PIN_OE);
        WRITE(s->clear, PIN_CLK | PIN_LATCH);
        device_complete();
    }
}

static h75_status weighted_rio_init_common(h75_weighted_rio *s, const hub75_display_t *d,
                                          int model, volatile uint32_t *out,
                                          const uint32_t *addresses,
                                          const volatile atomic_bool *flag, bool value,
                                          bool allocate_staging,
                                          uint32_t *blank_addresses_out) {
    if (model != 5)
        return H75_UNSUPPORTED;
    if (!s || !out || !addresses || !flag || s->words || s->out)
        return H75_INVALID;
    size_t words;
    h75_status status = h75_weighted_word_count(d, &words);
    if (status != H75_OK)
        return status;
    if (d->width % 16 || !d->pwm_lsb_ns)
        return H75_INVALID;
    h75_weighted_trim_plan trim = {0};
    status = h75_weighted_compute_trim(d, &trim);
    if (status != H75_OK)
        return status;
    const uint32_t active_bits = trim.active_bits;
    uint64_t hz = counter_frequency(), ticks[11];
    status = h75_weighted_rio_ticks(active_bits, d->pwm_lsb_ns, hz, ticks);
    if (status != H75_OK)
        return status;
    h75_weighted_plane_slice slices[H75_WEIGHTED_MAX_PLANE_SWEEPS];
    uint32_t slice_count = 0;
    status = h75_weighted_build_plane_slices(active_bits, d->pwm_lsb_ns, d->width,
                                             d->video_record, slices, &slice_count);
    if (status != H75_OK)
        return status;
    const unsigned rows = d->panel_height / 2u;
    if ((uint64_t)rows * slice_count > H75_WEIGHTED_MAX_SCHEDULE_STEPS)
        return H75_INVALID;
    for (unsigned row = 0; row < rows; row++)
        if (addresses[row] & ~(uint32_t)MASK_ADDRESS)
            return H75_INVALID;
    uint32_t *storage = NULL;
    if (allocate_staging) {
        /* 32 trailing words keep even the last software prefetch in allocation.
         * Page touch happens before the first exposure, on the GPIO worker. */
        if (words > SIZE_MAX / sizeof(uint32_t) - 32)
            return H75_INVALID;
        const size_t bytes = (words + 32) * sizeof(uint32_t);
        if (posix_memalign((void **)&storage, 64, bytes))
            return H75_MEMORY;
        memset(storage, 0, bytes);
    }
    const bool plane_major = d->output_mode == H75_OUTPUT_WEIGHTED_BCM_PLANE_MAJOR;
    const uint64_t pio_margin = (100ULL * hz + 999999999ULL) / 1000000000ULL;
    *s = (h75_weighted_rio){.out = out, .set = out + 0x2000 / 4,
        .clear = out + 0x3000 / 4, .in = out + 2, .run_flag = flag, .run_value = value,
        .plane_major = plane_major,
        .width = d->width, .rows = rows, .bits = active_bits,
        .steps = rows * slice_count, .word_count = words,
        .counter_hz = hz, .pio_margin_ticks = pio_margin ? pio_margin : 1ULL,
        .words = storage};
    const uint32_t preserved = *out & ~(uint32_t)(MASK_DATA | MASK_ADDRESS | MASK_CTRL);
    for (unsigned row = 0; row < rows; row++) {
        const uint32_t blank_addr = preserved | addresses[row] | PIN_OE;
        s->blank_addresses[row] = blank_addr;
        if (blank_addresses_out)
            blank_addresses_out[row] = blank_addr;
    }
    for (unsigned step = 0; step < s->steps; step++) {
        const unsigned row = plane_major ? step % rows : step / slice_count;
        const unsigned slice_idx = plane_major ? step / rows : step % slice_count;
        const unsigned plane = slices[slice_idx].plane;
        const size_t scan_slot = plane_major
            ? (size_t)plane * rows + row
            : (size_t)row * s->bits + plane;
        s->schedule[step] = (h75_weighted_rio_step){
            .blank_address = s->blank_addresses[row],
            .source_word = (plane * rows + row) * s->width,
            .words_offset = scan_slot * s->width,
            .exposure_ticks = ns_to_ticks_ceil(slices[slice_idx].duration_ns, hz)};
    }
    /* Compute hardware PIN_OE phase-slip watchdog bounds from the longest and
     * second-longest distinct step durations. On any longest-exposure step,
     * hardware PIN_OE must remain LOW (lit) past the midpoint between T_second
     * and T_max; sampling HIGH before T_guard proves PIO stalled or slipped. */
    uint64_t max_ticks = 0, second_ticks = 0;
    for (unsigned step = 0; step < s->steps; step++) {
        const uint64_t t = s->schedule[step].exposure_ticks;
        if (t > max_ticks) {
            second_ticks = max_ticks;
            max_ticks = t;
        } else if (t < max_ticks && t > second_ticks) {
            second_ticks = t;
        }
    }
    const uint64_t min_span = ns_to_ticks_ceil(1500ULL, hz);
    const uint64_t guard_pad = ns_to_ticks_ceil(500ULL, hz);
    if (max_ticks > second_ticks && max_ticks - second_ticks >= min_span) {
        const uint64_t mid = second_ticks + (max_ticks - second_ticks) / 2ULL;
        const uint64_t half_window = (max_ticks - mid) / 2ULL;
        const uint64_t pad = guard_pad < half_window ? guard_pad : half_window;
        if (max_ticks > mid + pad) {
            s->pio_check_max_ticks = max_ticks;
            s->pio_check_mid_ticks = mid;
            s->pio_check_guard_ticks = max_ticks - pad;
        }
    }
    return H75_OK;
}

h75_status h75_weighted_rio_init(h75_weighted_rio *s, const hub75_display_t *d,
                                int model, volatile uint32_t *out,
                                const uint32_t *addresses,
                                const volatile atomic_bool *flag, bool value) {
    return weighted_rio_init_common(s, d, model, out, addresses, flag, value, true, NULL);
}

h75_status h75_weighted_rio_init_direct(h75_weighted_rio *s, const hub75_display_t *d,
                                       int model, volatile uint32_t *out,
                                       const uint32_t *addresses,
                                       const volatile atomic_bool *flag, bool value,
                                       uint32_t *blank_addresses_out) {
    return weighted_rio_init_common(s, d, model, out, addresses, flag, value, false,
                                    blank_addresses_out);
}

h75_status h75_weighted_rio_prepare(h75_weighted_rio *s,
                                   const uint32_t *planes, size_t count) {
    if (!s || !s->words)
        return H75_INVALID;
    h75_weighted_rio_blank(s);
    s->ready = false;
    if (!planes || count < s->word_count)
        return H75_INVALID;
    /* Stage each unique (row, plane) slot once in compact scan order so split
     * video_record schedules reuse the exact same words without extra RAM. */
    uint32_t invalid = 0;
    const unsigned unique_slots = s->rows * s->bits;
    for (unsigned slot = 0; slot < unique_slots; slot++) {
        const unsigned row = s->plane_major ? slot % s->rows : slot / s->bits;
        const unsigned plane = s->plane_major ? slot / s->rows : slot % s->bits;
        const uint32_t *src = planes + (size_t)(plane * s->rows + row) * s->width;
        uint32_t *dst = s->words + (size_t)slot * s->width;
        const uint32_t prefix = s->blank_addresses[row];
        for (unsigned x = 0; x < s->width; x++) {
            const uint32_t data = src[x];
            invalid |= data & ~(uint32_t)MASK_DATA;
            dst[x] = data | prefix;
        }
    }
    if (invalid)
        return H75_INVALID;
    s->ready = true;
    return H75_OK;
}

h75_status h75_weighted_rio_frame_begin(h75_weighted_rio *s, spsc_semring_t *queue,
                                       const uint32_t **held, long timeout_ms) {
    if (!s || !s->words || !queue || !held || queue->capacity < 2 ||
        queue->item_size != s->word_count * sizeof(uint32_t)) {
        h75_weighted_rio_blank(s);
        return H75_INVALID;
    }
    bool changed = false;
    if (!*held) {
        *held = spsc_pop_ptr_begin(queue, timeout_ms);
        if (!*held)
            return H75_TIMEOUT;
        changed = true;
    }
    /* Count includes the held reservation. Producer cannot reclaim it until
     * commit, and a published successor is immutable until we acquire it. */
    if (spsc_count(queue) >= 2) {
        spsc_pop_ptr_commit(queue);
        *held = spsc_pop_ptr_begin(queue, 0);
        if (!*held) {
            /* SPSC publishes head before sem_post. A boundary can observe the
             * successor's head while its can_pop token is not posted yet.
             * Never treat that transient gap (or EINTR) as scanner corruption;
             * retry acquisition next time, retaining the private staging. */
            h75_weighted_rio_blank(s);
            return H75_TIMEOUT;
        }
        changed = true;
    }
    return changed ? h75_weighted_rio_prepare(s, *held, s->word_count) : H75_OK;
}

static inline bool running(const h75_weighted_rio *s) {
    return atomic_load_explicit(s->run_flag, memory_order_relaxed) == s->run_value;
}

static inline bool wait_exposure(uint64_t start, uint64_t duration,
                                  const volatile atomic_bool *flag, bool run_value) {
    while (counter_now() - start < duration)
        if (atomic_load_explicit(flag, memory_order_relaxed) != run_value)
            return false;
    return true;
}

/* Inlined burst shared by blank and illuminated shifting. The blank caller
 * passes all bits/zero prefix (optimized away). The illuminated caller keeps
 * only NEXT data, but uses the CURRENT address and OE state: row changes and
 * latching must not occur until blank. No timers/stop decisions in this burst. */
static inline __attribute__((always_inline)) void shift_eight(
        volatile uint32_t *restrict out, const uint32_t *restrict src,
        uint32_t keep, uint32_t prefix) {
    __builtin_prefetch(src + 16, 0, 3);
    /* Load a half-cache-line before hitting Device stores. This allows
     * RAM reads to complete ahead of the GPIO burst, rather than serially
     * waiting on a new RAM load between every clock pulse. */
    const uint32_t v0 = (src[0] & keep) | prefix, v1 = (src[1] & keep) | prefix;
    const uint32_t v2 = (src[2] & keep) | prefix, v3 = (src[3] & keep) | prefix;
    const uint32_t v4 = (src[4] & keep) | prefix, v5 = (src[5] & keep) | prefix;
    const uint32_t v6 = (src[6] & keep) | prefix, v7 = (src[7] & keep) | prefix;
    /* Compiler-only register operands force these loads ahead of the MMIO
     * burst. No Device barrier or emitted instruction per eight pixels. */
    __asm__ __volatile__("" : : "r"(v0), "r"(v1), "r"(v2), "r"(v3),
                         "r"(v4), "r"(v5), "r"(v6), "r"(v7) : "memory");
#define PIXEL(v) do { WRITE(out, (v)); WRITE(out, (v) | PIN_CLK); } while (0)
    PIXEL(v0); PIXEL(v1); PIXEL(v2); PIXEL(v3);
    PIXEL(v4); PIXEL(v5); PIXEL(v6); PIXEL(v7);
#undef PIXEL
}

static inline void shift_row(volatile uint32_t *restrict out,
                             const uint32_t *restrict src, uint32_t width) {
    const uint32_t *end = src + width;
    /* Nonzero multiple of eight, validated by caller. Minimal blank kernel. */
    do {
        shift_eight(out, src, UINT32_MAX, 0);
        src += 8;
    } while (src != end);
}

/* Adaptive admission margin, NOT an electrical timing guarantee. Measure the
 * same masked eight-pixel burst while blank at each cycle's startup. Increase
 * the margin if an illuminated burst takes longer. Never overlap a burst when
 * the remaining exposure is within twice the observed burst cost. Preemption
 * can still extend exposure, as it can in the non-overlapped busy wait. */
static uint64_t burst_margin(uint64_t ticks) {
    if (!ticks)
        return 1; /* coarse counters must not imply a zero-cost burst */
    return ticks > UINT64_MAX / 2 ? UINT64_MAX : ticks * 2;
}

void h75_weighted_rio_set_pio_oe(h75_weighted_rio *s, bool enabled) {
    if (s)
        s->pio_oe = enabled;
}

h75_status h75_weighted_rio_cycle_prepared(h75_weighted_rio *s, const uint32_t *words) {
    if (!s || !s->out || !words || !s->steps) {
        h75_weighted_rio_blank(s);
        return H75_INVALID;
    }
    s->pio_desync_detected = false;
    h75_weighted_rio_blank(s);
    const h75_weighted_rio_step *step = s->schedule, *end = step + s->steps;
    if (!running(s))
        goto cancelled;
    const uint32_t *first_src = words + step->words_offset;
    WRITE(s->out, step->blank_address);
    device_complete();
    const uint64_t calibration_start = counter_now();
    shift_eight(s->out, first_src, MASK_DATA, step->blank_address);
    device_complete();
    uint64_t margin = burst_margin(counter_now() - calibration_start);
    shift_row(s->out, first_src + 8, s->width - 8);
    for (; step != end; step++) {
        if (!running(s))
            goto cancelled;
        /* The current row/plane was fully shifted at startup or during the
         * previous exposure (with any remaining pixels completed while blank).
         * No pending exposure is carried across the full-frame boundary. */
        WRITE(s->clear, PIN_CLK);
        device_complete();
        WRITE(s->set, PIN_LATCH);
        if (s->pio_oe) {
            /* Non-posted PCIe read flushes the posted SET to RP1 and holds LATCH
             * HIGH for >= 1 PCIe RTT (~120 ns = ~24 PIO cycles) so RP1 PIO's
             * 2-stage input synchronizer reliably catches `wait 1 gpio LAT`. */
            (void)READ(s->in);
        } else {
            device_complete();
        }
        WRITE(s->clear, PIN_LATCH);
        if (s->pio_oe) {
            /* Flush LATCH LOW to RP1 before timestamping start so `wait 0 gpio LAT`
             * finishes and PIO lowers OE aligned with `start = counter_now()`. */
            (void)READ(s->in);
        } else {
            device_complete();
        }
        if (!running(s))
            goto cancelled;
        if (!s->pio_oe) {
            WRITE(s->clear, PIN_OE);
            device_complete();
        }
        const uint64_t start = counter_now();
        uint32_t shifted = 0;
        const bool has_next = step + 1 != end;
        const uint32_t *next = has_next ? (words + (step + 1)->words_offset) : NULL;
        const bool check_pio = s->pio_oe &&
            s->pio_check_guard_ticks > s->pio_check_mid_ticks &&
            step->exposure_ticks == s->pio_check_max_ticks;
        bool pio_checked = false;
        if (has_next && step->exposure_ticks > margin) {
            /* In PIO-OE mode keep RIO Out bit PIN_OE=1 (blank) at all times so
             * restoring GPIO mux to RIO on stop/cancel can never glitch OE low. */
            const uint32_t active_prefix = s->pio_oe
                ? step->blank_address
                : (step->blank_address & ~(uint32_t)PIN_OE);
            while (shifted < s->width) {
                if (!running(s))
                    goto cancelled;
                const uint64_t before = counter_now();
                const uint64_t elapsed = before - start;
                if (check_pio && !pio_checked && elapsed >= s->pio_check_mid_ticks) {
                    const uint32_t sampled = READ(s->in);
                    if (counter_now() - start < s->pio_check_guard_ticks && (sampled & PIN_OE)) {
                        s->pio_desync_detected = true;
                        h75_weighted_rio_blank(s);
                        return H75_OK;
                    }
                    pio_checked = true;
                }
                if (elapsed >= step->exposure_ticks ||
                    step->exposure_ticks - elapsed <= margin)
                    break;
                shift_eight(s->out, next + shifted, MASK_DATA, active_prefix);
                /* Drain Device writes before sampling burst duration. This is
                 * once per eight-pixel burst, never once per pixel. */
                device_complete();
                const uint64_t cost = burst_margin(counter_now() - before);
                if (cost > margin)
                    margin = cost;
                shifted += 8;
            }
        }
        if (check_pio && !pio_checked) {
            if (counter_now() - start < s->pio_check_mid_ticks &&
                !wait_exposure(start, s->pio_check_mid_ticks, s->run_flag, s->run_value))
                goto cancelled;
            const uint32_t sampled = READ(s->in);
            if (counter_now() - start < s->pio_check_guard_ticks && (sampled & PIN_OE)) {
                s->pio_desync_detected = true;
                h75_weighted_rio_blank(s);
                return H75_OK;
            }
        }
        /* One deadline from unblanking; do NOT restart a full exposure after
         * shifting. In PIO-OE mode add a brief launch margin so RIO->In is never
         * sampled before PIO lowers OE, then confirm hardware OE is HIGH (blank). */
        const uint64_t wait_ticks = s->pio_oe
            ? (step->exposure_ticks <= UINT64_MAX - s->pio_margin_ticks
                   ? step->exposure_ticks + s->pio_margin_ticks
                   : UINT64_MAX)
            : step->exposure_ticks;
        if (!wait_exposure(start, wait_ticks, s->run_flag, s->run_value))
            goto cancelled;
        if (s->pio_oe) {
            while (!(READ(s->in) & PIN_OE)) {
                if (!running(s))
                    goto cancelled;
            }
        }
        h75_weighted_rio_blank(s);
        if (has_next) {
            if (!running(s))
                goto cancelled;
            WRITE(s->out, (step + 1)->blank_address);
            device_complete();
            /* An expired/short exposure never waits illuminated for shifting
             * to finish. Continue at exactly the first unshifted pixel. */
            if (shifted < s->width)
                shift_row(s->out, next + shifted, s->width - shifted);
        }
    }
    return H75_OK;
cancelled:
    h75_weighted_rio_blank(s);
    return H75_CANCELLED;
}

h75_status h75_weighted_rio_cycle(h75_weighted_rio *s) {
    if (!s || !s->words || !s->ready) {
        h75_weighted_rio_blank(s);
        return H75_INVALID;
    }
    return h75_weighted_rio_cycle_prepared(s, s->words);
}

void h75_weighted_rio_destroy(h75_weighted_rio *s) {
    if (!s)
        return;
    h75_weighted_rio_blank(s);
    free(s->words);
    *s = (h75_weighted_rio){0};
}
