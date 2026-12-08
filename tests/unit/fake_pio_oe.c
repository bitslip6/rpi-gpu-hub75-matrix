#define _GNU_SOURCE
#include "fake_pio_oe.h"
#include <errno.h>
#include <misc/rp1_pio_if.h>
#include <string.h>
#include <time.h>

atomic_uint h75_fake_pio_opens;
atomic_uint h75_fake_pio_closes;
atomic_uint h75_fake_pio_xfers;
atomic_uint h75_fake_pio_add_program_calls;
atomic_uint h75_fake_pio_exec_drains;
atomic_uint h75_fake_pio_func_pio_sets;
atomic_uint h75_fake_pio_func_rio_restores;
atomic_uint h75_fake_pio_ie_sets;
atomic_bool h75_fake_pio_pindir_after_mux;
atomic_int h75_fake_pio_open_error;
atomic_int h75_fake_pio_v2_error;
atomic_int h75_fake_pio_origin;
atomic_bool h75_fake_pio_used_light_dma;
atomic_bool h75_fake_pio_is_claimed;
atomic_bool h75_fake_pio_is_enabled;
uint16_t h75_fake_pio_last_instrs[32];
uint16_t h75_fake_pio_relocated_instrs[32];
uint16_t h75_fake_pio_last_num_instrs;
uint32_t h75_fake_pio_last_xfer_bytes;
atomic_uint h75_fake_pio_last_buf_count;
atomic_uint h75_fake_pio_feeder_sched_calls;
atomic_int h75_fake_pio_feeder_last_policy;
atomic_int h75_fake_pio_feeder_last_prio;
atomic_int h75_fake_pio_feeder_sched_error;
atomic_bool h75_fake_pio_force_empty;

void h75_fake_pio_reset(void) {
    atomic_store(&h75_fake_pio_opens, 0);
    atomic_store(&h75_fake_pio_closes, 0);
    atomic_store(&h75_fake_pio_xfers, 0);
    atomic_store(&h75_fake_pio_add_program_calls, 0);
    atomic_store(&h75_fake_pio_exec_drains, 0);
    atomic_store(&h75_fake_pio_func_pio_sets, 0);
    atomic_store(&h75_fake_pio_func_rio_restores, 0);
    atomic_store(&h75_fake_pio_ie_sets, 0);
    atomic_store(&h75_fake_pio_pindir_after_mux, false);
    atomic_store(&h75_fake_pio_open_error, 0);
    atomic_store(&h75_fake_pio_v2_error, 0);
    atomic_store(&h75_fake_pio_origin, 0);
    atomic_store(&h75_fake_pio_used_light_dma, false);
    atomic_store(&h75_fake_pio_is_claimed, false);
    atomic_store(&h75_fake_pio_is_enabled, false);
    memset(h75_fake_pio_last_instrs, 0, sizeof(h75_fake_pio_last_instrs));
    memset(h75_fake_pio_relocated_instrs, 0, sizeof(h75_fake_pio_relocated_instrs));
    h75_fake_pio_last_num_instrs = 0;
    h75_fake_pio_last_xfer_bytes = 0;
    atomic_store(&h75_fake_pio_last_buf_count, 0);
    atomic_store(&h75_fake_pio_feeder_sched_calls, 0);
    atomic_store(&h75_fake_pio_feeder_last_policy, 0);
    atomic_store(&h75_fake_pio_feeder_last_prio, 0);
    atomic_store(&h75_fake_pio_feeder_sched_error, 0);
    atomic_store(&h75_fake_pio_force_empty, false);
}

int h75_fake_pio_set_feeder_sched(int policy, int prio) {
    atomic_fetch_add(&h75_fake_pio_feeder_sched_calls, 1);
    atomic_store(&h75_fake_pio_feeder_last_policy, policy);
    atomic_store(&h75_fake_pio_feeder_last_prio, prio);
    return atomic_load(&h75_fake_pio_feeder_sched_error);
}

uint32_t h75_fake_pio_clock_hz(void) {
    return 200000000u;
}

int h75_fake_pio_open(const char *path, int flags) {
    (void)path;
    (void)flags;
    atomic_fetch_add(&h75_fake_pio_opens, 1);
    int err = atomic_load(&h75_fake_pio_open_error);
    if (err) {
        errno = err;
        return -1;
    }
    return 42;
}

int h75_fake_pio_close(int fd) {
    (void)fd;
    atomic_fetch_add(&h75_fake_pio_closes, 1);
    return 0;
}

int h75_fake_pio_ioctl(int fd, unsigned long req, void *arg) {
    (void)fd;
    switch (req) {
    case PIO_IOC_SM_CLAIM:
        atomic_store(&h75_fake_pio_is_claimed, true);
        return 0;
    case PIO_IOC_SM_UNCLAIM:
        atomic_store(&h75_fake_pio_is_claimed, false);
        return 0;
    case PIO_IOC_ADD_PROGRAM: {
        const struct rp1_pio_add_program_args *p = arg;
        int origin = (p->origin != RP1_PIO_ORIGIN_ANY)
            ? (int)p->origin
            : atomic_load(&h75_fake_pio_origin);
        atomic_fetch_add(&h75_fake_pio_add_program_calls, 1);
        h75_fake_pio_last_num_instrs = p->num_instrs;
        memcpy(h75_fake_pio_last_instrs, p->instrs,
               p->num_instrs * sizeof(uint16_t));
        /* Emulate real RP1 firmware pio_add_program_at_offset() JMP relocation. */
        for (uint16_t i = 0; i < p->num_instrs; i++) {
            uint16_t instr = p->instrs[i];
            h75_fake_pio_relocated_instrs[i] =
                ((instr & 0xe000u) == 0u) ? (uint16_t)(instr + origin) : instr;
        }
        return origin;
    }
    case PIO_IOC_REMOVE_PROGRAM:
    case PIO_IOC_SM_CLEAR_FIFOS:
    case PIO_IOC_SM_RESTART:
    case PIO_IOC_SM_SET_PINS:
    case PIO_IOC_GPIO_INIT:
        return 0;
    case PIO_IOC_SM_SET_PINDIRS: {
        const struct rp1_pio_sm_set_pindirs_args *d = arg;
        if (d->dirs && atomic_load(&h75_fake_pio_func_pio_sets) > 0)
            atomic_store(&h75_fake_pio_pindir_after_mux, true);
        return 0;
    }
    case PIO_IOC_SM_INIT: {
        const struct rp1_pio_sm_init_args *init = arg;
        if (init->initial_pc == (uint16_t)((atomic_load(&h75_fake_pio_origin) + 5) & 31))
            atomic_fetch_add(&h75_fake_pio_exec_drains, 1);
        return 0;
    }
    case PIO_IOC_SM_CONFIG_XFER_V2: {
        const struct rp1_pio_sm_config_xfer_v2_args *v2 = arg;
        int err = atomic_load(&h75_fake_pio_v2_error);
        if (err) {
            errno = err;
            return -1;
        }
        /* Match real rp1-pio.ko: FL_DMA_CYCLE is RX-only (EINVAL for TO_SM). */
        if ((v2->flags & RP1_PIO_SM_CONFIG_XFER_FL_DMA_CYCLE) &&
            v2->dir == RP1_PIO_DIR_TO_SM) {
            errno = EINVAL;
            return -1;
        }
        atomic_store(&h75_fake_pio_last_buf_count, v2->buf_count);
        atomic_store(&h75_fake_pio_used_light_dma,
                     (v2->flags & RP1_PIO_SM_CONFIG_XFER_FL_DMA_PREFER_LIGHT) != 0);
        return 0;
    }
    case PIO_IOC_SM_CONFIG_XFER32: {
        const struct rp1_pio_sm_config_xfer32_args *cfg = arg;
        atomic_store(&h75_fake_pio_last_buf_count, cfg->buf_count);
        atomic_store(&h75_fake_pio_used_light_dma, false);
        return 0;
    }
    case PIO_IOC_GPIO_SET_INPUT_ENABLED:
        atomic_fetch_add(&h75_fake_pio_ie_sets, 1);
        return 0;
    case PIO_IOC_GPIO_SET_FUNCTION: {
        const struct rp1_gpio_set_function_args *fn = arg;
        if (fn->fn == RP1_GPIO_FUNC_PIO)
            atomic_fetch_add(&h75_fake_pio_func_pio_sets, 1);
        else if (fn->fn == 5)
            atomic_fetch_add(&h75_fake_pio_func_rio_restores, 1);
        return 0;
    }
    case PIO_IOC_SM_SET_ENABLED: {
        const struct rp1_pio_sm_set_enabled_args *en = arg;
        atomic_store(&h75_fake_pio_is_enabled, en->enable != 0);
        return 0;
    }
    case PIO_IOC_SM_EXEC:
        atomic_fetch_add(&h75_fake_pio_exec_drains, 1);
        return 0;
    case PIO_IOC_SM_FIFO_STATE: {
        struct rp1_pio_sm_fifo_state_args *fs = arg;
        unsigned xfers = atomic_load(&h75_fake_pio_xfers);
        bool force_empty = atomic_load(&h75_fake_pio_force_empty) && xfers >= 4u;
        fs->empty = (!xfers || force_empty) ? 1 : 0;
        fs->full = 0;
        fs->level = fs->empty ? 0 : 7;
        return 8; /* matches real rp1-pio.ko positive response byte count */
    }
    case PIO_IOC_SM_XFER_DATA32: {
        const struct rp1_pio_sm_xfer_data32_args *x = arg;
        h75_fake_pio_last_xfer_bytes = x->data_bytes;
        atomic_fetch_add(&h75_fake_pio_xfers, 1);
        struct timespec t = {0, 200000}; /* 0.2 ms simulated DMA period */
        nanosleep(&t, NULL);
        return 0;
    }
    default:
        errno = ENOTTY;
        return -1;
    }
}
