#define _GNU_SOURCE
#include "fake_gpio_rt.h"
#include <errno.h>
#include <pthread.h>
#include <sched.h>

atomic_uint h75_fake_rt_sets;
atomic_uint h75_fake_rt_restores;
atomic_uint h75_fake_mlock_calls;
atomic_uint h75_fake_pause_calls;
atomic_uint_fast64_t h75_fake_pause_us_total;
atomic_int h75_fake_rt_error;
atomic_int h75_fake_mlock_error;
atomic_int h75_fake_last_policy;
atomic_int h75_fake_last_prio;
atomic_long h75_fake_rt_runtime_us;
atomic_long h75_fake_rt_period_us;

void h75_fake_rt_reset(void) {
    atomic_store(&h75_fake_rt_sets, 0);
    atomic_store(&h75_fake_rt_restores, 0);
    atomic_store(&h75_fake_mlock_calls, 0);
    atomic_store(&h75_fake_pause_calls, 0);
    atomic_store(&h75_fake_pause_us_total, 0);
    atomic_store(&h75_fake_rt_error, 0);
    atomic_store(&h75_fake_mlock_error, 0);
    atomic_store(&h75_fake_last_policy, SCHED_OTHER);
    atomic_store(&h75_fake_last_prio, 0);
    atomic_store(&h75_fake_rt_runtime_us, 950000);
    atomic_store(&h75_fake_rt_period_us, 1000000);
}

int h75_fake_getschedparam(pthread_t thread, int *policy, struct sched_param *param) {
    (void)thread;
    if (policy)
        *policy = atomic_load(&h75_fake_last_policy);
    if (param)
        param->sched_priority = atomic_load(&h75_fake_last_prio);
    return 0;
}

int h75_fake_setschedparam(pthread_t thread, int policy, const struct sched_param *param) {
    (void)thread;
    if (policy == SCHED_FIFO) {
        atomic_fetch_add(&h75_fake_rt_sets, 1);
        int err = atomic_load(&h75_fake_rt_error);
        if (err)
            return err;
    } else {
        atomic_fetch_add(&h75_fake_rt_restores, 1);
    }
    atomic_store(&h75_fake_last_policy, policy);
    atomic_store(&h75_fake_last_prio, param ? param->sched_priority : 0);
    return 0;
}

int h75_fake_mlockall(int flags) {
    (void)flags;
    atomic_fetch_add(&h75_fake_mlock_calls, 1);
    int err = atomic_load(&h75_fake_mlock_error);
    if (err) {
        errno = err;
        return -1;
    }
    return 0;
}

bool h75_fake_read_rt_budget(long *runtime_us, long *period_us) {
    if (runtime_us)
        *runtime_us = atomic_load(&h75_fake_rt_runtime_us);
    if (period_us)
        *period_us = atomic_load(&h75_fake_rt_period_us);
    return true;
}

void h75_fake_blank_pause(uint32_t pause_us) {
    atomic_fetch_add(&h75_fake_pause_calls, 1);
    atomic_fetch_add(&h75_fake_pause_us_total, pause_us);
}
