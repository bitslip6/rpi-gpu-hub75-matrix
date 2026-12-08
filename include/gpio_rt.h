#ifndef H75_GPIO_RT_H
#define H75_GPIO_RT_H

#include <sched.h>
#include <stdbool.h>
#include <stdint.h>

enum { H75_GPIO_RT_DEFAULT_PRIO = 80 };

typedef struct {
    bool rt_attempted;
    bool rt_enabled;
    int rt_errno;
    int saved_policy;
    struct sched_param saved_param;
    bool mem_attempted;
    bool mem_locked;
    int mem_errno;
    bool rt_throttled;
    bool pause_insufficient;
    long rt_runtime_us;
    long rt_period_us;
    uint32_t min_pause_us;
    uint32_t recommended_pause_us;
} h75_gpio_rt_state;

/* Best-effort, non-root-friendly RT scheduling (SCHED_FIFO) and memory locking
 * (mlockall) for the physical GPIO scanner thread only. Never modifies global
 * host sysctls, governors, or IRQs, and never fails startup when privileges
 * are missing (prints an actionable notice to stderr instead).
 * est_cycle_us is the estimated full scan cycle duration (0 if unknown), used
 * to validate frame_pause_us against kernel RT throttling. */
void h75_gpio_rt_apply(bool enable_rt, uint32_t priority, bool lock_mem,
                       uint32_t frame_pause_us, uint32_t est_cycle_us,
                       h75_gpio_rt_state *state);

/* Restore the caller's original scheduling policy if h75_gpio_rt_apply()
 * changed it (for legacy entry points where the calling thread scans). */
void h75_gpio_rt_restore(const h75_gpio_rt_state *state);

/* Sleep for pause_us microseconds at a complete-cycle boundary. Caller must
 * ensure PIN_OE is blank (HIGH) before calling. */
void h75_gpio_blank_pause(uint32_t pause_us);

#endif
