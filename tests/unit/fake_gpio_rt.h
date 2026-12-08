#ifndef H75_FAKE_GPIO_RT_H
#define H75_FAKE_GPIO_RT_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

extern atomic_uint h75_fake_rt_sets;
extern atomic_uint h75_fake_rt_restores;
extern atomic_uint h75_fake_mlock_calls;
extern atomic_uint h75_fake_pause_calls;
extern atomic_uint_fast64_t h75_fake_pause_us_total;
extern atomic_int h75_fake_rt_error;
extern atomic_int h75_fake_mlock_error;
extern atomic_int h75_fake_last_policy;
extern atomic_int h75_fake_last_prio;
extern atomic_long h75_fake_rt_runtime_us;
extern atomic_long h75_fake_rt_period_us;

void h75_fake_rt_reset(void);

#endif
