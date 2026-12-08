/* Pin-free native runtime/queue reference workload. No GPIO or GPU activation. */
#define _GNU_SOURCE
#include "fake_gpio_affinity.h"
#include "fake_gpio_rt.h"
#include "fake_pio_oe.h"
#include <errno.h>
#include "hub75_runtime.h"
#include "pixels.h"
#include "rpihub75.h"
#include "util.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef H75_TESTING
extern void h75_test_fail(unsigned stage);
extern void h75_test_pause_sink(bool paused);
extern void h75_test_hold_exit(bool hold);
extern void h75_test_gpio_model(unsigned model);
static atomic_uint configured;
void __real_configure_gpio(uint32_t *map, int model);
void __wrap_configure_gpio(uint32_t *map, int model) {
    assert(h75_fake_cpu3()); /* verification must finish before configuration */
    atomic_fetch_add(&configured, 1);
    __real_configure_gpio(map, model);
}
static void affinity_failures(h75_config *c) {
    for (unsigned stage = 12; stage <= 13; stage++) {
        h75_fake_affinity_reset();
        unsigned before = atomic_load(&configured);
        h75_runtime *r = NULL;
        h75_error e = {0};
        assert(h75_runtime_create(c, &r, &e) == H75_OK);
        h75_test_fail(stage);
        assert(h75_runtime_start(r, &e) == H75_CANCELLED);
        assert(atomic_load(&configured) == before);
        assert(atomic_load(&h75_fake_sets) == (stage == 12 ? 0u : 1u));
        h75_stats stats;
        h75_runtime_stats(r, &stats);
        assert(!stats.scanned && stats.state == H75_CLOSED);
        h75_runtime_destroy(r);
    }
    for (unsigned failure = 0; failure < 3; failure++) {
        h75_fake_affinity_reset();
        unsigned before = atomic_load(&configured);
        h75_runtime *r = NULL;
        h75_error e = {0};
        if (failure == 0) h75_test_affinity_fail_set(EPERM);
        if (failure == 1) atomic_store(&h75_fake_get_error, EINVAL);
        if (failure == 2) atomic_store(&h75_fake_wrong_mask, true);
        assert(h75_runtime_create(c, &r, &e) == H75_OK);
        assert(!atomic_load(&h75_fake_sets)); /* constructor doesn't pin caller */
        assert(h75_runtime_start(r, &e) == H75_IO);
        assert(strstr(e.message, "mandatory GPIO CPU3 affinity"));
        assert(h75_runtime_error(r, &e) == H75_IO);
        h75_stats stats;
        h75_runtime_stats(r, &stats);
        assert(!stats.scanned && !stats.mapped && stats.state == H75_CLOSED);
        assert(atomic_load(&configured) == before);
        assert(atomic_load(&h75_fake_sets) == 1);
        assert(!atomic_load(&h75_fake_caller_sets) && h75_fake_original());
        h75_runtime_destroy(r);
        /* Startup failure released both process claim and all workers. */
        assert(h75_runtime_create(c, &r, &e) == H75_OK);
        assert(h75_runtime_start(r, &e) == H75_OK);
        assert(h75_runtime_close(r, 3000, &e) == H75_OK);
        h75_runtime_destroy(r);
    }
}
static void physical_ram_model(void) {
    h75_config c;
    h75_config_default(&c);
    c.width = 32;
    c.height = 64;
    c.panel_width = 32;
    c.panel_height = 32;
    c.ports = 2;
    c.queue_depth = 2;
    c.bit_depth = 32;
    h75_error e = {0};
    h75_runtime *r = NULL, *other = NULL;
    h75_test_gpio_model(5);
    for (unsigned stage = 8; stage <= 10; stage++) {
        assert(h75_runtime_create(&c, &r, &e) == H75_OK);
        h75_test_fail(stage);
        assert(h75_runtime_start(r, &e) == (stage == 8 ? H75_MEMORY : H75_IO));
        h75_runtime_destroy(r);
    }
    for (unsigned model = 3; model <= 5; model++) {
        h75_test_gpio_model(model);
        affinity_failures(&c);
        assert(h75_runtime_create(&c, &r, &e) == H75_OK);
        unsigned before = atomic_load(&h75_fake_sets);
        assert(h75_runtime_start(r, &e) == H75_OK);
        assert(atomic_load(&h75_fake_sets) == before + 1);
        assert(!atomic_load(&h75_fake_caller_sets) && h75_fake_original());
        assert(h75_runtime_create(&c, &other, &e) == H75_OK);
        assert(h75_runtime_start(other, &e) == H75_BUSY);
        h75_runtime_destroy(other);
        for (unsigned i = 0; i < 12; i++) {
            assert(h75_frame_acquire(r, 1000, &e) == H75_OK);
            h75_command cmd = {.op = H75_CLEAR,
                               .color = {(uint8_t)(i * 17), (uint8_t)(i * 11), 7, 255}};
            assert(h75_frame_command(r, &cmd, &e) == H75_OK);
            assert(h75_frame_submit(r, &e) == H75_OK);
        }
        assert(h75_runtime_flush(r, 3000, &e) == H75_OK);
        h75_stats stats;
        h75_runtime_stats(r, &stats);
        assert(stats.mapped > 0 && stats.scanned > 0 && stats.map_ns > 0 && stats.scan_ns > 0);
        assert(h75_runtime_close(r, 3000, &e) == H75_OK);
        h75_runtime_destroy(r);
        /* Stop-before-first-frame on each actual scanner implementation. */
        assert(h75_runtime_create(&c, &r, &e) == H75_OK);
        assert(h75_runtime_start(r, &e) == H75_OK);
        assert(h75_runtime_close(r, 3000, &e) == H75_OK);
        h75_runtime_destroy(r);
    }
    h75_test_gpio_model(0);
}
static h75_stats wait_for_scans(h75_runtime *r, uint64_t target) {
    h75_stats stats;
    for (unsigned i = 0; i < 3000; i++) {
        h75_runtime_stats(r, &stats);
        if (stats.scanned >= target)
            return stats;
        struct timespec delay = {0, 1000000};
        nanosleep(&delay, NULL);
    }
    assert(!"weighted scanner failed to complete cycles");
    return stats;
}

static void weighted_physical_ram_model(h75_output_mode mode) {
    h75_config c;
    h75_config_default(&c);
    c.output_mode = mode;
    c.width = 32; c.panel_width = 16; c.chains = 2;
    c.panel_height = 32; c.height = 32; c.queue_depth = 2;
    h75_error e = {0};
    h75_runtime *r = NULL;
    for (unsigned model = 3; model <= 4; model++) {
        h75_test_gpio_model(model);
        assert(h75_runtime_create(&c, &r, &e) == H75_OK);
        assert(h75_runtime_start(r, &e) == H75_UNSUPPORTED);
        h75_runtime_destroy(r);
    }
    h75_test_gpio_model(5);
    affinity_failures(&c);
    assert(h75_runtime_create(&c, &r, &e) == H75_OK);
    h75_test_fail(11); /* scanner allocation/setup failure must release GPIO */
    assert(h75_runtime_start(r, &e) == H75_MEMORY);
    h75_runtime_destroy(r);
#ifdef ADA_HAT
    const unsigned max_ports = 1;
#else
    const unsigned max_ports = 3;
#endif
    for (unsigned ports = 1; ports <= max_ports; ports++) {
        c.ports = ports; c.height = ports * c.panel_height;
        c.pwm_bits = ports == 2 ? 1 : 11;
        assert(h75_runtime_create(&c, &r, &e) == H75_OK);
        assert(h75_runtime_start(r, &e) == H75_OK);
        h75_stats rt_st;
        h75_runtime_stats(r, &rt_st);
        assert(rt_st.rt_active && rt_st.mem_locked);
        h75_command cmd = {.op = H75_CLEAR, .color = {3, 17, 91, 255}};
        assert(h75_frame_acquire(r, 1000, &e) == H75_OK);
        assert(h75_frame_command(r, &cmd, &e) == H75_OK);
        assert(h75_frame_submit(r, &e) == H75_OK);
        assert(h75_runtime_flush(r, 3000, &e) == H75_OK);
        h75_stats first = wait_for_scans(r, 1);
        h75_stats repeated = wait_for_scans(r, first.scanned + 2);
        assert(repeated.mapped == 1 && repeated.submitted == 1);
        for (unsigned frame = 0; frame < 4; frame++) {
            cmd.color.r = (uint8_t)(frame + 32);
            assert(h75_frame_acquire(r, 1000, &e) == H75_OK);
            assert(h75_frame_command(r, &cmd, &e) == H75_OK);
            assert(h75_frame_submit(r, &e) == H75_OK);
        }
        assert(h75_runtime_flush(r, 3000, &e) == H75_OK);
        h75_stats finished = wait_for_scans(r, repeated.scanned + 2);
        assert(finished.submitted == 5 && finished.consumed == 5 && finished.mapped == 5);
        assert(finished.dropped == 0 && finished.scan_ns && finished.map_ns);
        assert(h75_runtime_close(r, 3000, &e) == H75_OK);
        h75_runtime_destroy(r);
        /* Stop before any weighted frame is published. */
        assert(h75_runtime_create(&c, &r, &e) == H75_OK);
        assert(h75_runtime_start(r, &e) == H75_OK);
        assert(h75_runtime_close(r, 3000, &e) == H75_OK);
        h75_runtime_destroy(r);
    }
    /* Non-root graceful EPERM fallback + blanked pause + explicit --no-rt. */
    h75_fake_rt_reset();
    atomic_store(&h75_fake_rt_error, EPERM);
    atomic_store(&h75_fake_mlock_error, EPERM);
    c.ports = 1; c.height = c.panel_height; c.pwm_bits = 4; c.frame_pause_us = 75;
    assert(h75_runtime_create(&c, &r, &e) == H75_OK);
    assert(h75_runtime_start(r, &e) == H75_OK);
    h75_command pcmd = {.op = H75_CLEAR, .color = {9, 18, 27, 255}};
    assert(h75_frame_acquire(r, 1000, &e) == H75_OK);
    assert(h75_frame_command(r, &pcmd, &e) == H75_OK);
    assert(h75_frame_submit(r, &e) == H75_OK);
    assert(h75_runtime_flush(r, 3000, &e) == H75_OK);
    h75_stats degraded = wait_for_scans(r, 2);
    assert(!degraded.rt_active && !degraded.mem_locked);
    assert(atomic_load(&h75_fake_pause_calls) >= 2);
    assert(h75_runtime_close(r, 3000, &e) == H75_OK);
    h75_runtime_destroy(r);

    h75_fake_rt_reset();
    c.rt_sched = false; c.frame_pause_us = 0;
    assert(h75_runtime_create(&c, &r, &e) == H75_OK);
    assert(h75_runtime_start(r, &e) == H75_OK);
    assert(atomic_load(&h75_fake_rt_sets) == 0 && atomic_load(&h75_fake_mlock_calls) == 0);
    assert(atomic_load(&h75_fake_pio_opens) == 0);
    assert(h75_runtime_close(r, 3000, &e) == H75_OK);
    h75_runtime_destroy(r);

    /* PIO hardware OE mode + auto_trim_dark + video_record lockstep. */
    h75_fake_pio_reset();
    c.pio_oe = true;
    c.video_record = true;
    c.auto_trim_dark = true;
    c.pwm_bits = 11;
    c.brightness = 64;
    assert(h75_runtime_create(&c, &r, &e) == H75_OK);
    assert(h75_runtime_start(r, &e) == H75_OK);
    assert(h75_frame_acquire(r, 1000, &e) == H75_OK);
    assert(h75_frame_command(r, &pcmd, &e) == H75_OK);
    assert(h75_frame_submit(r, &e) == H75_OK);
    assert(h75_runtime_flush(r, 3000, &e) == H75_OK);
    h75_stats pio_st = wait_for_scans(r, 2);
    assert(pio_st.pio_oe_active);
    assert(pio_st.active_pwm_bits >= 8 && pio_st.active_pwm_bits < 11);
    assert(pio_st.pio_dma_xfers >= 1 && pio_st.pio_dma_underruns == 0);
    assert(h75_runtime_close(r, 3000, &e) == H75_OK);
    h75_runtime_destroy(r);
    assert(atomic_load(&h75_fake_pio_opens) == 1 && atomic_load(&h75_fake_pio_closes) == 1);
    assert(atomic_load(&h75_fake_pio_func_rio_restores) == 1);
    assert(atomic_load(&h75_fake_pio_last_buf_count) == 4);

    h75_fake_pio_reset();
    atomic_store(&h75_fake_pio_open_error, EACCES);
    assert(h75_runtime_create(&c, &r, &e) == H75_OK);
    assert(h75_runtime_start(r, &e) == H75_IO);
    assert(strstr(e.message, "gpio") != NULL);
    h75_runtime_destroy(r);
    c.pio_oe = false;
    c.video_record = false;
    c.auto_trim_dark = false;
    c.brightness = 200;
    h75_fake_pio_reset();
    h75_fake_rt_reset();
    h75_test_gpio_model(0);
}

static void failures(void) {
    h75_config c;
    h75_config_default(&c);
    c.offscreen = true;
    c.queue_depth = 1;
    h75_error e = {0};
    h75_runtime *r = NULL;
    for (unsigned stage = 1; stage <= 4; stage++) {
        h75_test_fail(stage);
        assert(h75_runtime_create(&c, &r, &e) == H75_MEMORY);
        assert(r == NULL);
    }
    assert(h75_runtime_create(&c, &r, &e) == H75_OK);
    h75_test_fail(5);
    assert(h75_runtime_start(r, &e) == H75_IO);
    h75_runtime_destroy(r);
    assert(h75_runtime_create(&c, &r, &e) == H75_OK);
    assert(h75_runtime_start(r, &e) == H75_OK);
    h75_resource *list = h75_resource_new(H75_DRAWLIST, &e);
    assert(list);
    h75_test_fail(6);
    assert(h75_runtime_play(r, list, &e) == H75_IO);
    h75_resource_release(list);
    h75_runtime_destroy(r);
    c.offscreen = false;
    for (unsigned i = 0; i < 2; i++) {
        assert(h75_runtime_create(&c, &r, &e) == H75_OK);
        h75_test_fail(7);
        assert(h75_runtime_start(r, &e) == H75_IO);
        h75_runtime_destroy(r);
    }
    c.offscreen = true;
    h75_test_pause_sink(true);
    assert(h75_runtime_create(&c, &r, &e) == H75_OK);
    assert(h75_runtime_start(r, &e) == H75_OK);
    assert(h75_frame_acquire(r, 0, &e) == H75_OK);
    assert(h75_frame_submit(r, &e) == H75_OK);
    assert(h75_frame_acquire(r, 10, &e) == H75_TIMEOUT);
    list = h75_resource_new(H75_DRAWLIST, &e);
    assert(list);
    bool accepted = true;
    assert(h75_runtime_try_draw(r, list, 0, &accepted, &e) == H75_OK);
    assert(!accepted);
    h75_stats dropped_stats;
    h75_runtime_stats(r, &dropped_stats);
    assert(dropped_stats.dropped == 1);
    h75_resource_release(list);
    assert(h75_runtime_close(r, 1000, &e) == H75_OK);
    h75_runtime_destroy(r);
    h75_test_pause_sink(false);
    assert(h75_runtime_create(&c, &r, &e) == H75_OK);
    assert(h75_runtime_start(r, &e) == H75_OK);
    h75_test_hold_exit(true);
    assert(h75_runtime_close(r, 0, &e) == H75_TIMEOUT);
    h75_stats stats;
    h75_runtime_stats(r, &stats);
    assert(stats.state == H75_STOPPING);
    h75_test_hold_exit(false);
    assert(h75_runtime_close(r, 1000, &e) == H75_OK);
    h75_runtime_destroy(r);
}
#endif

static void null_arguments(void) {
    h75_error e = {0};
    h75_stats stats;
    assert(h75_frame_acquire(NULL, 0, &e) == H75_INVALID);
    assert(h75_frame_cancel(NULL, &e) == H75_INVALID);
    assert(h75_frame_submit(NULL, &e) == H75_INVALID);
    assert(h75_frame_command(NULL, NULL, &e) == H75_INVALID);
    assert(h75_frame_draw(NULL, NULL, 0, &e) == H75_INVALID);
    assert(h75_frame_upload(NULL, NULL, 0, 0, 4, &e) == H75_INVALID);
    assert(h75_runtime_flush(NULL, 0, &e) == H75_INVALID);
    assert(h75_runtime_content_ready(NULL, 0, &e) == H75_INVALID);
    assert(h75_runtime_pause(NULL, false, &e) == H75_INVALID);
    assert(h75_runtime_stop_content(NULL, 0, &e) == H75_INVALID);
    assert(h75_runtime_error(NULL, &e) == H75_INVALID);
    assert(h75_runtime_read(NULL, NULL, 0, &e) == H75_INVALID);
    assert(h75_image_load(NULL, &e) == NULL && e.code == H75_INVALID);
    h75_runtime_stats(NULL, &stats);
    assert(stats.state == H75_CLOSED);
    h75_runtime_stats(NULL, NULL);
}

static void queues(void) {
    assert(!spsc_create(3, 4));
    spsc_semring_t *q = spsc_create(2, sizeof(unsigned));
    assert(q);
    unsigned *p = spsc_push_ptr_begin(q, 0);
    assert(p);
    *p = 42;
    spsc_push_ptr_cancel(q);
    assert(spsc_count(q) == 0);
    p = spsc_push_ptr_begin(q, 0);
    assert(p);
    *p = 11;
    spsc_push_ptr_commit(q);
    p = spsc_push_ptr_begin(q, 0);
    assert(p);
    *p = 22;
    spsc_push_ptr_commit(q);
    const unsigned *held = spsc_pop_ptr_begin(q, 0);
    assert(held && *held == 11);
    /* Producer cannot reuse the scanned slot while its consumer lease is live. */
    assert(!spsc_push_ptr_begin(q, 0));
    assert(spsc_count(q) == 2);
    assert(*held == 11);
    spsc_pop_ptr_commit(q);
    held = spsc_pop_ptr_begin(q, 0);
    assert(held && *held == 22);
    p = spsc_push_ptr_begin(q, 0);
    assert(p);
    *p = 33;
    spsc_push_ptr_commit(q);
    assert(*held == 22);
    spsc_pop_ptr_commit(q);
    held = spsc_pop_ptr_begin(q, 0);
    assert(*held == 33);
    spsc_pop_ptr_commit(q);
    assert(!spsc_pop_ptr_begin(q, 0));
    spsc_destroy(q);
}
static void session(unsigned width, unsigned height) {
    h75_config c;
    h75_config_default(&c);
    c.offscreen = true;
    c.width = width;
    c.height = height;
    c.queue_depth = 1;
    h75_error e = {0};
    h75_runtime *r = NULL;
    assert(h75_runtime_create(&c, &r, &e) == H75_OK);
    assert(h75_frame_acquire(r, 0, &e) == H75_STATE);
    assert(h75_runtime_start(r, &e) == H75_OK);
    assert(h75_runtime_start(r, &e) == H75_STATE);
    h75_command cmd = {.op = H75_CLEAR, .color = {12, 34, 56, 255}};
    for (unsigned i = 0; i < 30; i++) {
        assert(h75_frame_acquire(r, 100, &e) == H75_OK);
        assert(h75_frame_acquire(r, 0, &e) == H75_BUSY);
        assert(h75_frame_command(r, &cmd, &e) == H75_OK);
        if (i % 2)
            assert(h75_frame_submit(r, &e) == H75_OK);
        else
            assert(h75_frame_cancel(r, &e) == H75_OK);
    }
    assert(h75_runtime_flush(r, 1000, &e) == H75_OK);
    size_t bytes = (size_t)width * height * 4;
    RGBA *out = malloc(bytes);
    assert(out);
    assert(h75_runtime_read(r, out, bytes, &e) == H75_OK);
    for (size_t i = 0; i < (size_t)width * height; i++)
        assert(out[i].r == 12 && out[i].g == 34 && out[i].b == 56 && out[i].a == 255);
    h75_stats st;
    h75_runtime_stats(r, &st);
    assert(st.submitted == 15 && st.consumed == 15);
    assert(st.latency_ns > 0 && st.latency_total_ns >= st.latency_ns);
    assert(h75_runtime_close(r, 1000, &e) == H75_OK);
    assert(h75_runtime_close(r, 1000, &e) == H75_OK);
    assert(h75_runtime_start(r, &e) == H75_STATE);
    h75_runtime_destroy(r);
    free(out);
}
static void weighted_config(void) {
    h75_config c;
    h75_error e = {0};
    h75_runtime *r = NULL;
    h75_config_default(&c);
    assert(hub75_runtime_abi() == 8);
    assert(strstr(hub75_runtime_build(), "hub75-runtime-8") != NULL);
    assert(c.output_mode == H75_OUTPUT_EQUAL_SLOT && c.bit_depth == 64);
    assert(c.pwm_bits == 11 && c.pwm_lsb_ns == 130 && c.color_curve == H75_COLOR_CIE);
    assert(c.frame_pause_us == 0 && c.rt_sched == true && c.pio_oe == false &&
           c.video_record == false && c.auto_trim_dark == false);
    c.pio_oe = true;
    assert(h75_config_validate(&c, &e) == H75_INVALID); /* equal-slot + physical rejects pio_oe */
    c.output_mode = H75_OUTPUT_WEIGHTED_BCM;
    assert(h75_config_validate(&c, &e) == H75_OK);
    c.pio_oe = false;
    c.output_mode = H75_OUTPUT_EQUAL_SLOT;
    c.video_record = true;
    assert(h75_config_validate(&c, &e) == H75_INVALID); /* equal-slot + physical rejects video_record */
    c.output_mode = H75_OUTPUT_WEIGHTED_BCM_PLANE_MAJOR;
    assert(h75_config_validate(&c, &e) == H75_OK);
    c.video_record = false;
    c.output_mode = H75_OUTPUT_EQUAL_SLOT;
    c.auto_trim_dark = true;
    assert(h75_config_validate(&c, &e) == H75_INVALID); /* equal-slot rejects auto_trim_dark */
    c.offscreen = true;
    assert(h75_config_validate(&c, &e) == H75_INVALID); /* even offscreen equal-slot rejects auto_trim_dark */
    c.output_mode = H75_OUTPUT_WEIGHTED_BCM_PLANE_MAJOR;
    c.brightness = 64;
    assert(h75_config_validate(&c, &e) == H75_OK);
    assert(h75_runtime_create(&c, &r, &e) == H75_OK && r);
    h75_stats trim_st;
    h75_runtime_stats(r, &trim_st);
    assert(trim_st.active_pwm_bits >= 8 && trim_st.active_pwm_bits < 11);
    h75_runtime_destroy(r);
    c.offscreen = false;
    c.auto_trim_dark = false;
    c.brightness = 200;
    c.output_mode = H75_OUTPUT_EQUAL_SLOT;
    c.frame_pause_us = 50000;
    assert(h75_config_validate(&c, &e) == H75_OK);
    c.frame_pause_us = 50001;
    assert(h75_config_validate(&c, &e) == H75_INVALID);
    c.frame_pause_us = 0;
    assert(h75_config_validate(&c, &e) == H75_OK);
    hub75_display_t *d = hub75_display_new();
    assert(d && d->output_mode == c.output_mode && d->pwm_bits == c.pwm_bits &&
           d->pwm_lsb_ns == c.pwm_lsb_ns && d->color_curve == c.color_curve);
    free(d);
    c.output_mode = H75_OUTPUT_WEIGHTED_BCM;
    for (unsigned bits = 1; bits <= 11; bits++) {
        c.pwm_bits = bits;
        c.pwm_lsb_ns = bits == 11 ? UINT32_MAX : 1;
        assert(h75_config_validate(&c, &e) == H75_OK);
        assert(h75_runtime_create(&c, &r, &e) == H75_OK && r);
        h75_runtime_destroy(r);
    }
    c.queue_depth = 1;
    assert(h75_config_validate(&c, &e) == H75_INVALID);
    c.offscreen = true;
    assert(h75_runtime_create(&c, &r, &e) == H75_OK && r);
    assert(h75_runtime_start(r, &e) == H75_OK);
    assert(h75_runtime_close(r, 1000, &e) == H75_OK);
    h75_runtime_destroy(r);
    c.pwm_bits = 0;
    assert(h75_config_validate(&c, &e) == H75_INVALID);
    c.pwm_bits = 12;
    assert(h75_config_validate(&c, &e) == H75_INVALID);
    c.pwm_bits = 11;
    c.pwm_lsb_ns = 0;
    assert(h75_config_validate(&c, &e) == H75_INVALID);
    c.pwm_lsb_ns = 130;
    c.color_curve = 2;
    assert(h75_config_validate(&c, &e) == H75_INVALID);
    c.color_curve = H75_COLOR_GAMMA;
    assert(h75_config_validate(&c, &e) == H75_OK);
    c.output_mode = H75_OUTPUT_WEIGHTED_BCM_PLANE_MAJOR;
    assert(h75_config_validate(&c, &e) == H75_OK);
    c.output_mode = H75_OUTPUT_WEIGHTED_BCM_PLANE_MAJOR + 1;
    assert(h75_config_validate(&c, &e) == H75_INVALID);
    h75_config_default(&c);
    c.size--;
    assert(h75_config_validate(&c, &e) == H75_INVALID);
    /* 4096 * 32 * 64 words exceeds 10MiB; 11 planes fits. */
    h75_config_default(&c);
    c.width = 4096; c.panel_width = 256; c.chains = 16;
    assert(h75_config_validate(&c, &e) == H75_INVALID);
    c.output_mode = H75_OUTPUT_WEIGHTED_BCM;
    assert(h75_config_validate(&c, &e) == H75_OK);
}

static void config(void) {
    weighted_config();
    h75_error e = {0};
    h75_config c;
    h75_config_default(&c);
    c.offscreen = true;
    c.gamma = NAN;
    assert(h75_config_validate(&c, &e) == H75_INVALID);
    c.gamma = 1;
    c.width = UINT32_MAX;
    assert(h75_config_validate(&c, &e) == H75_INVALID);
    c.width = 64;
    c.queue_depth = 3;
    assert(h75_config_validate(&c, &e) == H75_INVALID);
    c.queue_depth = 4;
    c.offscreen = false;
    c.ports = 2;
    assert(h75_config_validate(&c, &e) == H75_INVALID);
}
static void stop_before_frame(void) {
    h75_config c;
    h75_config_default(&c);
    c.offscreen = true;
    h75_error e = {0};
    h75_runtime *r;
    assert(h75_runtime_create(&c, &r, &e) == H75_OK);
    assert(h75_runtime_start(r, &e) == H75_OK);
    h75_runtime_request_stop(r);
    assert(h75_runtime_wait(r, 1000, &e) == H75_OK);
    h75_runtime_destroy(r);
    assert(h75_runtime_create(&c, &r, &e) == H75_OK);
    h75_runtime_destroy(r); /* never started */
}
static void mapper_ports(unsigned ports) {
    /* Conversion is pin-free. Redzones/ASan catch absent-port reads and stride
     * mistakes. Consumer keeps the entire returned frame leased while checked. */
    hub75_display_t *d = hub75_display_new();
    assert(d);
    d->width = 32;
    d->height = (uint16_t)(ports * 32);
    d->panel_height = 32;
    d->panel_width = 32;
    d->num_ports = (uint8_t)ports;
    d->num_chains = 1;
    d->bit_depth = 32;
    d->gamma = 1;
    d->jitter_brightness = true;
    d->panel_order = PANEL_RGB;
    size_t bytes = (size_t)d->width * d->height * 4;
    uint8_t *rgba = calloc(bytes, 1);
    assert(rgba);
    d->accum = calloc((size_t)d->width * d->height * 4, sizeof(int32_t));
    d->quant_errors_lut = calloc(768 * 4, sizeof(uint16_t));
    d->ring_buf_renderer =
        spsc_create(2, (size_t)d->width * (d->panel_height / 2) * d->bit_depth * 4);
    assert(d->accum && d->quant_errors_lut && d->ring_buf_renderer);
    for (unsigned i = 0; i < 4; i++) {
        d->quant_dither = (i & 1) != 0;
        assert(hub75_display_map_image_to_bcm(d, rgba) == HUB75_OK);
        const uint32_t *held = spsc_pop_ptr_begin(d->ring_buf_renderer, 0);
        assert(held);
        for (size_t j = 0; j < d->ring_buf_renderer->item_size / 4; j++)
            assert(held[j] == 0);
        spsc_pop_ptr_commit(d->ring_buf_renderer);
    }
    /* Full-intensity alternating channels must be identical in every packed
     * BCM plane, including all active parallel ports. This catches a logical-
     * height plane stride or a scanner walking beyond the packed payload. */
    const unsigned pins[3][2][3] = {{{ADDRESS_P0_R1, ADDRESS_P0_G1, ADDRESS_P0_B1},
                                     {ADDRESS_P0_R2, ADDRESS_P0_G2, ADDRESS_P0_B2}},
                                    {{ADDRESS_P1_R1, ADDRESS_P1_G1, ADDRESS_P1_B1},
                                     {ADDRESS_P1_R2, ADDRESS_P1_G2, ADDRESS_P1_B2}},
                                    {{ADDRESS_P2_R1, ADDRESS_P2_G1, ADDRESS_P2_B1},
                                     {ADDRESS_P2_R2, ADDRESS_P2_G2, ADDRESS_P2_B2}}};
    for (unsigned p = 0; p < ports; p++)
        for (unsigned half = 0; half < 2; half++)
            for (unsigned y = 0; y < 16; y++)
                for (unsigned x = 0; x < 32; x++) {
                    size_t at = ((size_t)p * 32 + half * 16 + y) * 32 + x;
                    rgba[at * 4 + (p + half + ((x + y) & 1)) % 3] = 255;
                    rgba[at * 4 + 3] = 255;
                }
    d->quant_dither = false;
    assert(hub75_display_map_image_to_bcm(d, rgba) == HUB75_OK);
    const uint32_t *held = spsc_pop_ptr_begin(d->ring_buf_renderer, 0);
    assert(held);
    for (unsigned plane = 0; plane < d->bit_depth; plane++)
        for (unsigned y = 0; y < 16; y++)
            for (unsigned x = 0; x < 32; x++) {
                uint32_t expected = 0;
                for (unsigned p = 0; p < ports; p++)
                    for (unsigned half = 0; half < 2; half++)
                        expected |= 1u << pins[p][half][(p + half + ((x + y) & 1)) % 3];
                assert(held[((size_t)plane * 16 + y) * 32 + x] == expected);
            }
    spsc_pop_ptr_commit(d->ring_buf_renderer);
    hub75_mapper_cache_clear();
    spsc_destroy(d->ring_buf_renderer);
    free(d->accum);
    free(d->quant_errors_lut);
    free(rgba);
    free(d);
}
static void scene_zbuffer_and_custom_normals(void) {
    h75_config c;
    h75_config_default(&c);
    c.offscreen = true;
    c.width = 32;
    c.height = 32;
    h75_runtime *r = NULL;
    h75_error e = {0};
    assert(h75_runtime_create(&c, &r, &e) == H75_OK);
    assert(h75_runtime_start(r, &e) == H75_OK);

    /* 1) Z-buffer: near red cube added BEFORE far blue cube must stay in front. */
    h75_resource *scene = h75_resource_new(H75_SCENE, &e);
    h75_resource *cam = h75_resource_new(H75_CAMERA, &e);
    h75_resource *near_mesh = h75_mesh_primitive("cube", 0, 0, DRAW_FILLED, true, &e);
    h75_resource *far_mesh = h75_mesh_primitive("cube", 0, 0, DRAW_FILLED, true, &e);
    h75_resource *near_xf = h75_resource_new(H75_TRANSFORM, &e);
    h75_resource *far_xf = h75_resource_new(H75_TRANSFORM, &e);
    assert(scene && cam && near_mesh && far_mesh && near_xf && far_xf);
    float white_amb[3] = {1.0f, 1.0f, 1.0f};
    float red[3] = {255.0f, 0.0f, 0.0f}, blue[3] = {0.0f, 0.0f, 255.0f};
    float near_pos[3] = {0.0f, 0.0f, 1.5f}, far_pos[3] = {0.0f, 0.0f, -1.5f};
    float far_scale[3] = {2.0f, 2.0f, 2.0f};
    assert(h75_resource_set(scene, "ambient", white_amb, 3, &e) == H75_OK);
    assert(h75_resource_set(near_mesh, "color", red, 3, &e) == H75_OK);
    assert(h75_resource_set(far_mesh, "color", blue, 3, &e) == H75_OK);
    assert(h75_resource_set(near_xf, "position", near_pos, 3, &e) == H75_OK);
    assert(h75_resource_set(far_xf, "position", far_pos, 3, &e) == H75_OK);
    assert(h75_resource_set(far_xf, "scale", far_scale, 3, &e) == H75_OK);
    uint16_t id = 0;
    assert(h75_scene_add(scene, near_mesh, near_xf, (vec3){0, 0, 0}, &id, &e) == H75_OK);
    assert(h75_scene_add(scene, far_mesh, far_xf, (vec3){0, 0, 0}, &id, &e) == H75_OK);

    assert(h75_frame_acquire(r, 1000, &e) == H75_OK);
    h75_command clear = {.op = H75_CLEAR, .color = {0, 0, 0, 255}};
    h75_command render = {.op = H75_RENDER_SCENE, .a = scene, .b = cam};
    assert(h75_frame_command(r, &clear, &e) == H75_OK);
    assert(h75_frame_command(r, &render, &e) == H75_OK);
    assert(h75_frame_submit(r, &e) == H75_OK);
    assert(h75_runtime_flush(r, 2000, &e) == H75_OK);
    uint8_t rgba[32 * 32 * 4];
    assert(h75_runtime_read(r, rgba, sizeof(rgba), &e) == H75_OK);
    size_t center = (16u * 32u + 16u) * 4u;
    assert(rgba[center + 0] > 200 && rgba[center + 2] < 50);

    h75_resource_release(scene);
    h75_resource_release(near_mesh);
    h75_resource_release(far_mesh);
    h75_resource_release(near_xf);
    h75_resource_release(far_xf);

    /* 2) Custom uploaded mesh must compute face normals for directional lighting. */
    const float quad_v[] = {-1.0f, -1.0f, 0.0f, 1.0f, -1.0f, 0.0f,
                            1.0f,  1.0f,  0.0f, -1.0f, 1.0f, 0.0f};
    const uint32_t quad_f[] = {0, 1, 2, 0, 2, 3};
    h75_resource *quad = h75_mesh_upload(quad_v, 4, NULL, 0, quad_f, 2, &e);
    h75_resource *qxf = h75_resource_new(H75_TRANSFORM, &e);
    h75_resource *qscene = h75_resource_new(H75_SCENE, &e);
    assert(quad && qxf && qscene);
    float zero_amb[3] = {0.0f, 0.0f, 0.0f};
    assert(h75_resource_set(qscene, "ambient", zero_amb, 3, &e) == H75_OK);
    assert(h75_scene_add(qscene, quad, qxf, (vec3){0, 0, 0}, &id, &e) == H75_OK);
    uint16_t lid = 0;
    assert(h75_scene_light(qscene, (vec3){0.0f, 0.0f, -1.0f}, (RGBF){1.0f, 1.0f, 1.0f}, 1.0f,
                           false, &lid, &e) == H75_OK);
    render.a = qscene;
    assert(h75_frame_acquire(r, 1000, &e) == H75_OK);
    assert(h75_frame_command(r, &clear, &e) == H75_OK);
    assert(h75_frame_command(r, &render, &e) == H75_OK);
    assert(h75_frame_submit(r, &e) == H75_OK);
    assert(h75_runtime_flush(r, 2000, &e) == H75_OK);
    assert(h75_runtime_read(r, rgba, sizeof(rgba), &e) == H75_OK);
    assert(rgba[center + 0] > 200 && rgba[center + 1] > 200 && rgba[center + 2] > 200);

    /* Reversing the light behind the face leaves it unlit. */
    float back_dir[3] = {0.0f, 0.0f, 1.0f};
    assert(h75_scene_light_set(qscene, lid, "direction", back_dir, 3, &e) == H75_OK);
    assert(h75_frame_acquire(r, 1000, &e) == H75_OK);
    assert(h75_frame_command(r, &clear, &e) == H75_OK);
    assert(h75_frame_command(r, &render, &e) == H75_OK);
    assert(h75_frame_submit(r, &e) == H75_OK);
    assert(h75_runtime_flush(r, 2000, &e) == H75_OK);
    assert(h75_runtime_read(r, rgba, sizeof(rgba), &e) == H75_OK);
    assert(rgba[center + 0] == 0 && rgba[center + 1] == 0 && rgba[center + 2] == 0);

    h75_resource_release(quad);
    h75_resource_release(qxf);
    h75_resource_release(qscene);
    h75_resource_release(cam);
    assert(h75_runtime_close(r, 2000, &e) == H75_OK);
    h75_runtime_destroy(r);
}
static void phase2_runtime_tests(void) {
    h75_error e = {0};

    /* 2A: Panel calibration validation & weighted preflight plan */
    h75_config c;
    h75_config_default(&c);
    c.offscreen = true;
    c.num_panel_types = MAX_PANEL_TYPES + 1;
    assert(h75_config_validate(&c, &e) == H75_INVALID);
    c.num_panel_types = 2;
    c.ports = 3;
    c.chains = 9; /* 27 > MAX_PANELS(24) */
    assert(h75_config_validate(&c, &e) == H75_INVALID);
    c.ports = 1;
    c.chains = 2;
    c.panel_types[0] = 0;
    c.panel_types[1] = 2; /* >= num_panel_types */
    assert(h75_config_validate(&c, &e) == H75_INVALID);
    c.panel_types[1] = 1;
    c.panel_scale[0] = (panel_rgb_scale){255, 255, 255};
    c.panel_scale[1] = (panel_rgb_scale){128, 128, 128};
    c.panel_offset[1] = (panel_rgb_offset){-4, 0, 4};
    assert(h75_config_validate(&c, &e) == H75_OK);

    h75_weighted_trim_plan plan = {0};
    assert(h75_config_weighted_plan(&c, &plan, &e) == H75_INVALID); /* equal-slot rejected */
    c.output_mode = H75_OUTPUT_WEIGHTED_BCM_PLANE_MAJOR;
    c.brightness = 64;
    c.auto_trim_dark = true;
    assert(h75_config_weighted_plan(&c, NULL, &e) == H75_INVALID);
    assert(h75_config_weighted_plan(&c, &plan, &e) == H75_OK);
    assert(plan.active_bits >= 8 && plan.active_bits < 11);
    assert(plan.effective_drive > 0.0f && plan.effective_drive <= 1.0f);
    assert(plan.max_lut_value > 0 && plan.est_cycle_us > 0);
    c.auto_trim_dark = false;
    assert(h75_config_weighted_plan(&c, &plan, &e) == H75_OK);
    assert(plan.active_bits == 11);

#ifdef H75_TESTING
    /* Exercise panel calibration through real physical RAM scanner (weighted & equal-slot). */
    for (unsigned mode_idx = 0; mode_idx < 2; mode_idx++) {
        h75_config pc;
        h75_config_default(&pc);
        pc.width = 64;
        pc.height = 32;
        pc.panel_width = 32;
        pc.panel_height = 32;
        pc.ports = 1;
        pc.chains = 2;
        pc.queue_depth = 2;
        pc.bit_depth = 32;
        pc.output_mode = mode_idx == 0 ? H75_OUTPUT_EQUAL_SLOT : H75_OUTPUT_WEIGHTED_BCM_PLANE_MAJOR;
        pc.num_panel_types = 2;
        pc.panel_scale[0] = (panel_rgb_scale){255, 255, 255};
        pc.panel_scale[1] = (panel_rgb_scale){128, 64, 32};
        pc.panel_offset[1] = (panel_rgb_offset){2, -2, 0};
        pc.panel_types[0] = 0;
        pc.panel_types[1] = 1;
        h75_test_gpio_model(5);
        h75_runtime *pr = NULL;
        assert(h75_runtime_create(&pc, &pr, &e) == H75_OK);
        assert(h75_runtime_start(pr, &e) == H75_OK);
        uint8_t frame_buf[64 * 32 * 4];
        memset(frame_buf, 200, sizeof(frame_buf));
        assert(h75_runtime_upload_frame(pr, frame_buf, sizeof(frame_buf), 64 * 4, 4, 1000, &e) ==
               H75_OK);
        assert(h75_runtime_flush(pr, 2000, &e) == H75_OK);
        assert(h75_runtime_close(pr, 2000, &e) == H75_OK);
        h75_runtime_destroy(pr);
    }
    h75_test_gpio_model(0);
    h75_fake_affinity_reset();
    h75_fake_rt_reset();
    h75_fake_pio_reset();
#endif

    /* 2B: Single-call full-frame upload fast path */
    h75_config_default(&c);
    c.offscreen = true;
    c.width = 16;
    c.height = 16;
    h75_runtime *r = NULL;
    assert(h75_runtime_create(&c, &r, &e) == H75_OK);
    uint8_t rgba16[16 * 16 * 4];
    for (size_t i = 0; i < 16 * 16; i++) {
        rgba16[i * 4 + 0] = (uint8_t)(i & 255u);
        rgba16[i * 4 + 1] = 42;
        rgba16[i * 4 + 2] = 99;
        rgba16[i * 4 + 3] = 200;
    }
    /* Not started -> H75_STATE */
    assert(h75_runtime_upload_frame(r, rgba16, sizeof(rgba16), 16 * 4, 4, 100, &e) == H75_STATE);
    assert(h75_runtime_start(r, &e) == H75_OK);
    /* Invalid args */
    assert(h75_runtime_upload_frame(r, rgba16, sizeof(rgba16) - 1, 16 * 4, 4, 100, &e) ==
           H75_INVALID);
    assert(h75_runtime_upload_frame(r, rgba16, sizeof(rgba16), 16 * 4, 2, 100, &e) == H75_INVALID);
    /* Valid RGBA upload */
    assert(h75_runtime_upload_frame(r, rgba16, sizeof(rgba16), 16 * 4, 4, 1000, &e) == H75_OK);
    assert(h75_runtime_flush(r, 2000, &e) == H75_OK);
    uint8_t out16[16 * 16 * 4];
    assert(h75_runtime_read(r, out16, sizeof(out16), &e) == H75_OK);
    assert(memcmp(out16, rgba16, sizeof(rgba16)) == 0);
    /* Valid RGB24 with custom padded pitch */
    uint8_t rgb16_padded[16 * (16 * 3 + 5)];
    memset(rgb16_padded, 0xEE, sizeof(rgb16_padded));
    for (size_t y = 0; y < 16; y++) {
        for (size_t x = 0; x < 16; x++) {
            uint8_t *px = rgb16_padded + y * (16 * 3 + 5) + x * 3;
            px[0] = 11;
            px[1] = 22;
            px[2] = 33;
        }
    }
    assert(h75_runtime_upload_frame(r, rgb16_padded, sizeof(rgb16_padded), 16 * 3 + 5, 3, 1000,
                                    &e) == H75_OK);
    assert(h75_runtime_flush(r, 2000, &e) == H75_OK);
    assert(h75_runtime_read(r, out16, sizeof(out16), &e) == H75_OK);
    for (size_t i = 0; i < 16 * 16; i++)
        assert(out16[i * 4 + 0] == 11 && out16[i * 4 + 1] == 22 && out16[i * 4 + 2] == 33 &&
               out16[i * 4 + 3] == 255);
    /* Busy when frame lease active */
    assert(h75_frame_acquire(r, 1000, &e) == H75_OK);
    assert(h75_runtime_upload_frame(r, rgba16, sizeof(rgba16), 16 * 4, 4, 100, &e) == H75_BUSY);
    assert(h75_frame_cancel(r, &e) == H75_OK);

    /* 2E: H75_RECT, H75_CIRCLE, H75_BLIT src_rect, H75_BLIT_SINE, h75_image_save_png */
    assert(h75_frame_acquire(r, 1000, &e) == H75_OK);
    h75_command cmd = {.op = H75_CLEAR, .color = {0, 0, 0, 255}};
    assert(h75_frame_command(r, &cmd, &e) == H75_OK);
    /* Swapped rect coords + negative clip without wrapping */
    cmd = (h75_command){.op = H75_RECT, .color = {200, 100, 50, 255}, .p = {3, 3, -2, -2}};
    assert(h75_frame_command(r, &cmd, &e) == H75_OK);
    /* Semi-transparent rect over (2..4, 2..4) */
    cmd = (h75_command){.op = H75_RECT, .color = {0, 0, 255, 128}, .p = {2, 2, 4, 4}};
    assert(h75_frame_command(r, &cmd, &e) == H75_OK);
    /* Non-integer rect rejected */
    cmd = (h75_command){.op = H75_RECT, .color = {255, 0, 0, 255}, .p = {0.5f, 0, 2, 2}};
    assert(h75_frame_command(r, &cmd, &e) == H75_INVALID);
    /* Filled & outline circle */
    cmd = (h75_command){.op = H75_CIRCLE, .color = {0, 255, 0, 255}, .p = {11, 11, 3, 1}};
    assert(h75_frame_command(r, &cmd, &e) == H75_OK);
    cmd = (h75_command){.op = H75_CIRCLE, .color = {255, 255, 255, 128}, .p = {11, 11, 3, 0}};
    assert(h75_frame_command(r, &cmd, &e) == H75_OK);
    /* Negative radius rejected */
    cmd = (h75_command){.op = H75_CIRCLE, .color = {255, 0, 0, 255}, .p = {8, 8, -1, 0}};
    assert(h75_frame_command(r, &cmd, &e) == H75_INVALID);
    assert(h75_frame_submit(r, &e) == H75_OK);
    assert(h75_runtime_flush(r, 2000, &e) == H75_OK);
    assert(h75_runtime_read(r, out16, sizeof(out16), &e) == H75_OK);
    /* (0,0) inside clipped rect [0..3]x[0..3]; (15,15) must NOT be wrapped into! */
    assert(out16[0] == 200 && out16[1] == 100 && out16[2] == 50);
    assert(out16[(15u * 16u + 15u) * 4u + 0] == 0);
    /* (2,2) alpha-blended blue over orange */
    size_t p22 = (2u * 16u + 2u) * 4u;
    assert(out16[p22 + 0] > 80 && out16[p22 + 0] < 120 && out16[p22 + 2] > 140);
    /* Circle cardinal point (14,11) blended once (not double-blended!) */
    size_t p_card = (11u * 16u + 14u) * 4u;
    size_t p_center = (11u * 16u + 11u) * 4u;
    assert(out16[p_center + 1] == 255 && out16[p_center + 0] == 0);
    assert(out16[p_card + 0] >= 126 && out16[p_card + 0] <= 130 && out16[p_card + 1] == 255);

    /* Sub-rect blit & sine blit */
    h75_resource *atlas = h75_image_new(4, 4, &e);
    assert(atlas);
    uint8_t atlas_px[4 * 4 * 4];
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            uint8_t *px = atlas_px + ((size_t)y * 4u + (size_t)x) * 4u;
            px[0] = (x >= 2 && y >= 2) ? 250 : 10;
            px[1] = (x >= 2 && y >= 2) ? 20 : 250;
            px[2] = 0;
            px[3] = 255;
        }
    }
    assert(h75_image_upload(atlas, atlas_px, sizeof(atlas_px), 4, 4, 16, 4, &e) == H75_OK);
    assert(h75_frame_acquire(r, 1000, &e) == H75_OK);
    cmd = (h75_command){.op = H75_CLEAR, .color = {0, 0, 0, 255}};
    assert(h75_frame_command(r, &cmd, &e) == H75_OK);
    /* Out-of-bounds src_rect rejected */
    cmd = (h75_command){.op = H75_BLIT, .a = atlas, .p = {0, 0, 2, 2, 3, 3, 2, 2}};
    assert(h75_frame_command(r, &cmd, &e) == H75_INVALID);
    /* Valid bottom-right 2x2 sub-rect -> (4, 4) */
    cmd = (h75_command){.op = H75_BLIT, .a = atlas, .p = {4, 4, 0, 0, 2, 2, 2, 2}};
    assert(h75_frame_command(r, &cmd, &e) == H75_OK);
    /* Sine blit */
    cmd = (h75_command){.op = H75_BLIT_SINE, .a = atlas, .p = {10, 6, 1.0f, 2.0f, 1.0f}};
    assert(h75_frame_command(r, &cmd, &e) == H75_OK);
    assert(h75_frame_submit(r, &e) == H75_OK);
    assert(h75_runtime_flush(r, 2000, &e) == H75_OK);
    assert(h75_runtime_read(r, out16, sizeof(out16), &e) == H75_OK);
    size_t p44 = (4u * 16u + 4u) * 4u;
    assert(out16[p44 + 0] > 230 && out16[p44 + 1] < 40);

#ifdef HAVE_LIBPNG
    /* h75_image_save_png roundtrip + export busy check */
    char png_path[] = "/tmp/h75_phase2_img_XXXXXX.png";
    int fd = mkstemps(png_path, 4);
    assert(fd >= 0);
    close(fd);
    image_buffer_t exp_buf;
    assert(h75_image_export(atlas, &exp_buf, &e) == H75_OK);
    assert(h75_image_save_png(atlas, png_path, &e) == H75_BUSY);
    h75_image_unexport(atlas);
    assert(h75_image_save_png(atlas, png_path, &e) == H75_OK);
    h75_resource *reloaded = h75_image_load(png_path, &e);
    assert(reloaded);
    uint8_t rel_px[4 * 4 * 4];
    assert(h75_image_copy(reloaded, rel_px, sizeof(rel_px), &e) == H75_OK);
    assert(memcmp(rel_px, atlas_px, sizeof(atlas_px)) == 0);
    h75_resource_release(reloaded);
    unlink(png_path);
#endif
    h75_resource_release(atlas);

    /* 2D: Mesh colors, zbuffer_enabled, light getters/pose, instance velocity, debug helpers */
    h75_resource *scene = h75_resource_new(H75_SCENE, &e);
    h75_resource *cam = h75_resource_new(H75_CAMERA, &e);
    h75_resource *m1 = h75_mesh_primitive("cube", 0, 0, DRAW_FILLED, true, &e);
    h75_resource *xf1 = h75_resource_new(H75_TRANSFORM, &e);
    assert(scene && cam && m1 && xf1);
    uint8_t cube_colors[12 * 3];
    for (size_t i = 0; i < 12; i++) {
        cube_colors[i * 3 + 0] = (uint8_t)(20 * i + 15);
        cube_colors[i * 3 + 1] = 100;
        cube_colors[i * 3 + 2] = 200;
    }
    assert(h75_mesh_set_colors(m1, cube_colors, 11, &e) == H75_INVALID);
    assert(h75_mesh_set_colors(m1, cube_colors, 12, &e) == H75_OK);

    float vbuf[16];
    size_t vn = 16;
    assert(h75_resource_get(scene, "zbuffer_enabled", vbuf, &vn, &e) == H75_OK && vn == 1 &&
           vbuf[0] == 1.0f);
    float zoff = 0.0f;
    assert(h75_resource_set(scene, "zbuffer_enabled", &zoff, 1, &e) == H75_OK);
    vn = 16;
    assert(h75_resource_get(scene, "zbuffer_enabled", vbuf, &vn, &e) == H75_OK && vbuf[0] == 0.0f);
    float zon = 1.0f;
    assert(h75_resource_set(scene, "zbuffer_enabled", &zon, 1, &e) == H75_OK);

    uint16_t inst_id = 0, light_id = 0;
    assert(h75_scene_add(scene, m1, xf1, (vec3){0.1f, 0.2f, 0.3f}, &inst_id, &e) == H75_OK);
    vec3 vel = {0};
    assert(h75_scene_instance_get_velocity(scene, inst_id, &vel, &e) == H75_OK);
    assert(fabsf(vel.x - 0.1f) < 1e-5f && fabsf(vel.y - 0.2f) < 1e-5f &&
           fabsf(vel.z - 0.3f) < 1e-5f);
    assert(h75_scene_instance_set_velocity(scene, inst_id, (vec3){1.0f, 2.0f, 3.0f}, &e) == H75_OK);
    assert(h75_scene_instance_get_velocity(scene, inst_id, &vel, &e) == H75_OK);
    assert(vel.x == 1.0f && vel.y == 2.0f && vel.z == 3.0f);
    assert(h75_scene_instance_get_velocity(scene, 99, &vel, &e) == H75_INVALID);

    assert(h75_scene_light(scene, (vec3){0.0f, -1.0f, -1.0f}, (RGBF){0.5f, 0.75f, 1.0f}, 1.5f, true,
                           &light_id, &e) == H75_OK);
    vn = 16;
    assert(h75_scene_light_get(scene, light_id, "intensity", vbuf, &vn, &e) == H75_OK && vn == 1 &&
           fabsf(vbuf[0] - 1.5f) < 1e-5f);
    vn = 16;
    assert(h75_scene_light_get(scene, light_id, "casts_shadows", vbuf, &vn, &e) == H75_OK &&
           vbuf[0] == 1.0f);
    vn = 16;
    assert(h75_scene_light_get(scene, light_id, "shadow_enabled", vbuf, &vn, &e) == H75_OK &&
           vbuf[0] == 1.0f);
    vn = 16;
    assert(h75_scene_light_get(scene, light_id, "color", vbuf, &vn, &e) == H75_OK && vn == 3 &&
           fabsf(vbuf[0] - 0.5f) < 1e-5f);
    /* Degenerate pose rejected */
    assert(h75_scene_light_set_pose(scene, light_id, (vec3){1, 2, 3}, (vec3){1, 2, 3}, &e) ==
           H75_INVALID);
    assert(h75_scene_light_set_pose(scene, light_id, (vec3){0, 4, 0}, (vec3){0, 0, 0}, &e) ==
           H75_OK);
    vn = 16;
    assert(h75_scene_light_get(scene, light_id, "direction", vbuf, &vn, &e) == H75_OK && vn == 3 &&
           fabsf(vbuf[0]) < 1e-5f && fabsf(vbuf[1] + 1.0f) < 1e-5f && fabsf(vbuf[2]) < 1e-5f);

    /* Debug checker & shadow vis & shadowmap PNG dump */
    assert(h75_scene_set_debug_checker(scene, true, 4, 0.5f, (RGB){255, 0, 255}, &e) == H75_OK);
    assert(h75_scene_set_debug_checker(scene, true, 4, 1.5f, (RGB){255, 0, 255}, &e) == H75_INVALID);
    assert(h75_scene_set_debug_shadow_vis(scene, true, 5, 0.5f, (RGB){0, 255, 0}, (RGB){255, 0, 0},
                                          &e) == H75_INVALID);
    assert(h75_scene_set_debug_shadow_vis(scene, true, (uint8_t)light_id, 0.5f, (RGB){0, 255, 0},
                                          (RGB){255, 0, 0}, &e) == H75_OK);
#ifdef HAVE_LIBPNG
    char sm_path[] = "/tmp/h75_phase2_sm_XXXXXX.png";
    int sm_fd = mkstemps(sm_path, 4);
    assert(sm_fd >= 0);
    close(sm_fd);
    unlink(sm_path);
    assert(h75_scene_dump_shadowmap_png(scene, 99, sm_path, &e) == H75_INVALID);
    assert(h75_scene_dump_shadowmap_png(scene, light_id, sm_path, &e) == H75_OK);
#endif
    assert(h75_frame_acquire(r, 1000, &e) == H75_OK);
    cmd = (h75_command){.op = H75_CLEAR, .color = {0, 0, 0, 255}};
    assert(h75_frame_command(r, &cmd, &e) == H75_OK);
    cmd = (h75_command){.op = H75_RENDER_SCENE, .a = scene, .b = cam};
    assert(h75_frame_command(r, &cmd, &e) == H75_OK);
    assert(h75_frame_submit(r, &e) == H75_OK);
    assert(h75_runtime_flush(r, 2000, &e) == H75_OK);
#ifdef HAVE_LIBPNG
    FILE *smf = fopen(sm_path, "rb");
    assert(smf != NULL);
    uint8_t sig[8] = {0};
    assert(fread(sig, 1, 8, smf) == 8 && sig[0] == 0x89 && sig[1] == 'P' && sig[2] == 'N' &&
           sig[3] == 'G');
    fclose(smf);
    unlink(sm_path);
#endif
    h75_resource_release(scene);
    h75_resource_release(cam);
    h75_resource_release(m1);
    h75_resource_release(xf1);

#ifdef HAVE_LIBPNG
    /* 2C: SDF font scaling, line_height, text get_string, glow/outline/softness/valign/orient */
    char fdir[] = "/tmp/h75_phase2_font_XXXXXX";
    assert(mkdtemp(fdir) != NULL);
    char glyph_path[256], csv_path[256];
    snprintf(glyph_path, sizeof(glyph_path), "%s/A.png", fdir);
    snprintf(csv_path, sizeof(csv_path), "%s/metrics.csv", fdir);
    uint8_t glyph_px[8 * 8];
    for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++)
            glyph_px[y * 8 + x] = (x >= 2 && x <= 5 && y >= 1 && y <= 6) ? 240 : 20;
    assert(png_write_gray8(glyph_path, glyph_px, 8, 8, 8) == 0);
    FILE *csv = fopen(csv_path, "wb");
    assert(csv != NULL);
    fputs("char,advance_width,bearing_x,bearing_y,width,height,path\nA,8,0,6,8,8,A.png\n", csv);
    fclose(csv);

    h75_resource *font = h75_font_load(fdir, 0, &e);
    assert(font);
    vn = 16;
    assert(h75_resource_get(font, "line_height", vbuf, &vn, &e) == H75_OK && vn == 1 &&
           fabsf(vbuf[0] - 8.0f) < 1e-4f);
    assert(h75_font_scale(font, 0.0f, &e) == NULL);
    h75_resource *scaled_font = h75_font_scale(font, 16.0f, &e);
    assert(scaled_font);
    vn = 16;
    assert(h75_resource_get(scaled_font, "line_height", vbuf, &vn, &e) == H75_OK && vn == 1 &&
           fabsf(vbuf[0] - 16.0f) < 1e-3f);

    h75_resource *txt = h75_text_new(font, "AA", &e);
    assert(txt);
    size_t tlen = 0;
    assert(h75_text_get_string(txt, NULL, &tlen, &e) == H75_OK && tlen == 3);
    char tsmall[2] = {0};
    size_t small_sz = sizeof(tsmall);
    assert(h75_text_get_string(txt, tsmall, &small_sz, &e) == H75_INVALID && small_sz == 3);
    char tbuf[16] = {0};
    size_t buf_sz = sizeof(tbuf);
    assert(h75_text_get_string(txt, tbuf, &buf_sz, &e) == H75_OK && buf_sz == 3 &&
           strcmp(tbuf, "AA") == 0);

    float glow_r = 0.5f, glow_bad = 1.5f, osmooth = 0.2f, soft = 0.15f, valign_top = 1.0f,
          orient_vert = 1.0f;
    float glow_col[4] = {255.0f, 128.0f, 0.0f, 200.0f};
    assert(h75_resource_set(txt, "glow_radius", &glow_bad, 1, &e) == H75_INVALID);
    assert(h75_resource_set(txt, "glow_radius", &glow_r, 1, &e) == H75_OK);
    assert(h75_resource_set(txt, "glow_color", glow_col, 4, &e) == H75_OK);
    assert(h75_resource_set(txt, "outline_smooth", &osmooth, 1, &e) == H75_OK);
    assert(h75_resource_set(txt, "softness", &soft, 1, &e) == H75_OK);
    assert(h75_resource_set(txt, "valign", &valign_top, 1, &e) == H75_OK);
    assert(h75_resource_set(txt, "orientation", &orient_vert, 1, &e) == H75_OK);
    vn = 16;
    assert(h75_resource_get(txt, "line_extents", vbuf, &vn, &e) == H75_OK && vn == 3 &&
           vbuf[2] > 0.0f);
    vn = 16;
    assert(h75_resource_get(txt, "glow_radius", vbuf, &vn, &e) == H75_OK &&
           fabsf(vbuf[0] - 0.5f) < 1e-5f);
    vn = 16;
    assert(h75_resource_get(txt, "valign", vbuf, &vn, &e) == H75_OK && vbuf[0] == 1.0f);
    vn = 16;
    assert(h75_resource_get(txt, "orientation", vbuf, &vn, &e) == H75_OK && vbuf[0] == 1.0f);

    /* Render vertical glowing text with wrap=1 and speed=0 (tests no div-by-zero & vertical cache) */
    float one = 1.0f;
    float pos[2] = {2.0f, 0.0f};
    assert(h75_resource_set(txt, "wrap", &one, 1, &e) == H75_OK);
    assert(h75_resource_set(txt, "position", pos, 2, &e) == H75_OK);
    assert(h75_frame_acquire(r, 1000, &e) == H75_OK);
    cmd = (h75_command){.op = H75_CLEAR, .color = {0, 0, 0, 255}};
    assert(h75_frame_command(r, &cmd, &e) == H75_OK);
    cmd = (h75_command){.op = H75_RENDER_TEXT, .a = txt};
    assert(h75_frame_command(r, &cmd, &e) == H75_OK);
    assert(h75_frame_submit(r, &e) == H75_OK);
    assert(h75_runtime_flush(r, 2000, &e) == H75_OK);
    assert(h75_runtime_read(r, out16, sizeof(out16), &e) == H75_OK);
    bool any_lit = false;
    for (size_t i = 0; i < 16 * 16; i++)
        if (out16[i * 4] || out16[i * 4 + 1] || out16[i * 4 + 2])
            any_lit = true;
    assert(any_lit);

    h75_resource_release(txt);
    h75_resource_release(scaled_font);
    h75_resource_release(font);
    unlink(glyph_path);
    unlink(csv_path);
    rmdir(fdir);
#endif

    assert(h75_runtime_close(r, 2000, &e) == H75_OK);
    h75_runtime_destroy(r);
}
static void video_shader_api(void) {
    h75_config c;
    h75_error e = {0};
    h75_runtime *r = NULL;
    h75_config_default(&c);
    c.offscreen = true;
    c.width = 16;
    c.height = 16;
    assert(h75_runtime_create(&c, &r, &e) == H75_OK);
    assert(h75_runtime_start(r, &e) == H75_OK);
    assert(h75_runtime_play_video_shader(NULL, "a.mp4", "b.glsl", false, 1.f, false, NULL, &e) ==
           H75_INVALID);
    assert(h75_runtime_play_video_shader(r, NULL, "b.glsl", false, 1.f, false, NULL, &e) ==
           H75_INVALID);
    assert(h75_runtime_play_video_shader(r, "", "b.glsl", false, 1.f, false, NULL, &e) ==
           H75_INVALID);
    assert(h75_runtime_play_video_shader(r, "a.mp4", NULL, false, 1.f, false, NULL, &e) ==
           H75_INVALID);
    assert(h75_runtime_play_video_shader(r, "a.mp4", "", false, 1.f, false, NULL, &e) ==
           H75_INVALID);
    assert(h75_runtime_play_video_shader(r, "a.mp4", "b.glsl", false, 0.f, false, NULL, &e) ==
           H75_INVALID);
    /* Pin-free test_runtime links CPU-only librpihub75.so (no media backend). */
    assert(h75_runtime_play_video_shader(r, "a.mp4", "b.glsl", false, 1.f, false, NULL, &e) ==
           H75_UNSUPPORTED);
    assert(h75_runtime_close(r, 2000, &e) == H75_OK);
    h75_runtime_destroy(r);
}
int main(void) {
#ifdef H75_TESTING
    h75_fake_affinity_reset();
    h75_fake_rt_reset();
    h75_fake_pio_reset();
    failures();
    assert(!atomic_load(&h75_fake_sets) && !atomic_load(&h75_fake_gets));
    assert(!atomic_load(&h75_fake_rt_sets) && !atomic_load(&h75_fake_mlock_calls));
    assert(!atomic_load(&h75_fake_pio_opens));
    physical_ram_model();
    weighted_physical_ram_model(H75_OUTPUT_WEIGHTED_BCM);
    weighted_physical_ram_model(H75_OUTPUT_WEIGHTED_BCM_PLANE_MAJOR);
    h75_fake_affinity_reset();
    h75_fake_rt_reset();
    h75_fake_pio_reset();
#endif
    null_arguments();
    queues();
    config();
    stop_before_frame();
    for (unsigned i = 0; i < 10; i++) {
        session(8, 16);
        session(128, 64);
    }
    for (unsigned ports = 1; ports <= 3; ports++)
        mapper_ports(ports);
    scene_zbuffer_and_custom_normals();
    phase2_runtime_tests();
    video_shader_api();
    assert(!atomic_load(&h75_fake_sets) && !atomic_load(&h75_fake_gets));
    puts("native runtime/queue tests passed (no GPIO, fake affinity only)");
    return 0;
}
