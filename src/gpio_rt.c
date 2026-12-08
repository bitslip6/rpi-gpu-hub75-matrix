#define _GNU_SOURCE
#include "gpio_rt.h"
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#ifdef H75_RT_TESTING
extern int h75_fake_getschedparam(pthread_t, int *, struct sched_param *);
extern int h75_fake_setschedparam(pthread_t, int, const struct sched_param *);
extern int h75_fake_mlockall(int);
extern bool h75_fake_read_rt_budget(long *runtime_us, long *period_us);
extern void h75_fake_blank_pause(uint32_t pause_us);
#define GET_SCHED h75_fake_getschedparam
#define SET_SCHED h75_fake_setschedparam
#define LOCK_MEM h75_fake_mlockall
#define READ_RT_BUDGET h75_fake_read_rt_budget
#else
#define GET_SCHED pthread_getschedparam
#define SET_SCHED pthread_setschedparam
#define LOCK_MEM mlockall

static bool read_long_file(const char *path, long *out) {
    FILE *f = fopen(path, "r");
    if (!f)
        return false;
    long v = 0;
    bool ok = fscanf(f, "%ld", &v) == 1;
    fclose(f);
    if (ok)
        *out = v;
    return ok;
}

static bool read_rt_budget(long *runtime_us, long *period_us) {
    return read_long_file("/proc/sys/kernel/sched_rt_runtime_us", runtime_us) &&
           read_long_file("/proc/sys/kernel/sched_rt_period_us", period_us);
}
#define READ_RT_BUDGET read_rt_budget
#endif

void h75_gpio_rt_apply(bool enable_rt, uint32_t priority, bool lock_mem,
                       uint32_t frame_pause_us, uint32_t est_cycle_us,
                       h75_gpio_rt_state *state) {
    h75_gpio_rt_state local = {0};
    if (!state)
        state = &local;
    *state = (h75_gpio_rt_state){0};

    if (lock_mem) {
        state->mem_attempted = true;
        if (LOCK_MEM(MCL_CURRENT | MCL_FUTURE) == 0) {
            state->mem_locked = true;
        } else {
            state->mem_errno = errno ? errno : EPERM;
            fprintf(stderr,
                    "[hub75] notice: mlockall() unavailable (%s); continuing without locked memory. "
                    "Grant CAP_IPC_LOCK, raise RLIMIT_MEMLOCK, or run as root to avoid page-fault jitter.\n",
                    strerror(state->mem_errno));
        }
    }

    if (enable_rt) {
        state->rt_attempted = true;
        uint32_t prio = priority;
        if (prio < 1u)
            prio = 1u;
        if (prio > 99u)
            prio = 99u;

        int saved_policy = SCHED_OTHER;
        struct sched_param saved_param = {0};
        if (GET_SCHED(pthread_self(), &saved_policy, &saved_param) == 0) {
            state->saved_policy = saved_policy;
            state->saved_param = saved_param;
        } else {
            state->saved_policy = SCHED_OTHER;
        }

        struct sched_param sp = {.sched_priority = (int)prio};
        int rc = SET_SCHED(pthread_self(), SCHED_FIFO, &sp);
        if (rc == 0) {
            state->rt_enabled = true;
            long rt_us = 0, period_us = 0;
            if (READ_RT_BUDGET(&rt_us, &period_us)) {
                state->rt_runtime_us = rt_us;
                state->rt_period_us = period_us;
                if (rt_us > 0 && period_us > 0 && rt_us < period_us) {
                    state->rt_throttled = true;
                    if (est_cycle_us > 0) {
                        const uint64_t non_rt = (uint64_t)(period_us - rt_us);
                        const uint64_t rt_u = (uint64_t)rt_us;
                        uint64_t min_p = ((uint64_t)est_cycle_us * non_rt + rt_u - 1ULL) / rt_u;
                        if (min_p > UINT32_MAX)
                            min_p = UINT32_MAX;
                        uint64_t rec_p = min_p + min_p / 5ULL + 10ULL;
                        if (rec_p > UINT32_MAX)
                            rec_p = UINT32_MAX;
                        state->min_pause_us = (uint32_t)min_p;
                        state->recommended_pause_us = (uint32_t)rec_p;
                        if (frame_pause_us < state->min_pause_us) {
                            state->pause_insufficient = true;
                            const unsigned hz = (unsigned)((1000000ULL + est_cycle_us / 2ULL) / est_cycle_us);
                            const long stall_ms = (period_us - rt_us + 500L) / 1000L;
                            fprintf(stderr,
                                    "[hub75] notice: SCHED_FIFO(%u) active with RT throttling "
                                    "(%ld/%ld us); frame_pause_us=%u is below the ~%u us/cycle "
                                    "required at ~%u Hz (recommended >= %u us) to avoid periodic "
                                    "%ld ms throttle stalls.\n",
                                    prio, rt_us, period_us, frame_pause_us, state->min_pause_us,
                                    hz, state->recommended_pause_us, stall_ms);
                        }
                    } else if (frame_pause_us == 0) {
                        state->pause_insufficient = true;
                        fprintf(stderr,
                                "[hub75] notice: SCHED_FIFO(%u) active with kernel RT throttling "
                                "(%ld/%ld us) and frame_pause_us=0; set --frame-pause-us (e.g. 60-600) "
                                "or raise sched_rt_runtime_us to avoid periodic throttle stalls.\n",
                                prio, rt_us, period_us);
                    }
                }
            }
        } else {
            state->rt_errno = rc;
            fprintf(stderr,
                    "[hub75] notice: SCHED_FIFO(%u) unavailable (%s); continuing with default scheduler. "
                    "Grant CAP_SYS_NICE (e.g. setcap cap_sys_nice+ep), set rtprio in limits.conf, "
                    "or run as root to prevent kthread preemption on CPU3.\n",
                    prio, strerror(rc));
        }
    }
}

void h75_gpio_rt_restore(const h75_gpio_rt_state *state) {
    if (!state || !state->rt_enabled)
        return;
    int rc = SET_SCHED(pthread_self(), state->saved_policy, &state->saved_param);
    if (rc != 0) {
        fprintf(stderr, "[hub75] notice: failed to restore caller scheduling policy (%s)\n",
                strerror(rc));
    }
}

void h75_gpio_blank_pause(uint32_t pause_us) {
    if (!pause_us)
        return;
#ifdef H75_RT_TESTING
    h75_fake_blank_pause(pause_us);
#else
    struct timespec req = {
        .tv_sec = (time_t)(pause_us / 1000000u),
        .tv_nsec = (long)((pause_us % 1000000u) * 1000u)
    };
    while (clock_nanosleep(CLOCK_MONOTONIC, 0, &req, &req) == EINTR) {
        /* Complete the requested blanked pause if interrupted by a signal. */
    }
#endif
}
