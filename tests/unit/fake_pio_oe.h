#ifndef H75_FAKE_PIO_OE_H
#define H75_FAKE_PIO_OE_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

extern atomic_uint h75_fake_pio_opens;
extern atomic_uint h75_fake_pio_closes;
extern atomic_uint h75_fake_pio_xfers;
extern atomic_uint h75_fake_pio_add_program_calls;
extern atomic_uint h75_fake_pio_exec_drains;
extern atomic_uint h75_fake_pio_func_pio_sets;
extern atomic_uint h75_fake_pio_func_rio_restores;
extern atomic_uint h75_fake_pio_ie_sets;
extern atomic_bool h75_fake_pio_pindir_after_mux;
extern atomic_int h75_fake_pio_open_error;
extern atomic_int h75_fake_pio_v2_error;
extern atomic_int h75_fake_pio_origin;
extern atomic_bool h75_fake_pio_used_light_dma;
extern atomic_bool h75_fake_pio_is_claimed;
extern atomic_bool h75_fake_pio_is_enabled;
extern uint16_t h75_fake_pio_last_instrs[32];
extern uint16_t h75_fake_pio_relocated_instrs[32];
extern uint16_t h75_fake_pio_last_num_instrs;
extern uint32_t h75_fake_pio_last_xfer_bytes;
extern atomic_uint h75_fake_pio_last_buf_count;
extern atomic_uint h75_fake_pio_feeder_sched_calls;
extern atomic_int h75_fake_pio_feeder_last_policy;
extern atomic_int h75_fake_pio_feeder_last_prio;
extern atomic_int h75_fake_pio_feeder_sched_error;
extern atomic_bool h75_fake_pio_force_empty;

void h75_fake_pio_reset(void);

#endif
