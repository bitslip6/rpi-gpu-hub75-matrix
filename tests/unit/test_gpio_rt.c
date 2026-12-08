/* Pin-free unit tests for best-effort RT scheduling, mlockall, and blanked pause. */
#define _GNU_SOURCE
#include "fake_gpio_rt.h"
#include "gpio_rt.h"
#include <assert.h>
#include <errno.h>
#include <sched.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static void run_capture_stderr(bool enable_rt, uint32_t prio, bool lock_mem,
                               uint32_t pause_us, uint32_t est_cycle_us,
                               h75_gpio_rt_state *st, char *buf, size_t buf_sz) {
    int pipefd[2];
    assert(pipe(pipefd) == 0);
    fflush(stderr);
    int saved = dup(STDERR_FILENO);
    assert(saved >= 0);
    assert(dup2(pipefd[1], STDERR_FILENO) >= 0);
    close(pipefd[1]);
    h75_gpio_rt_apply(enable_rt, prio, lock_mem, pause_us, est_cycle_us, st);
    fflush(stderr);
    assert(dup2(saved, STDERR_FILENO) >= 0);
    close(saved);
    ssize_t n = read(pipefd[0], buf, buf_sz - 1);
    close(pipefd[0]);
    buf[n > 0 ? (size_t)n : 0] = '\0';
}

int main(void) {
    char errbuf[1024];

    /* 1. Normal success: SCHED_FIFO + mlockall both succeed, restore works. */
    h75_fake_rt_reset();
    h75_gpio_rt_state st = {0};
    h75_gpio_rt_apply(true, H75_GPIO_RT_DEFAULT_PRIO, true, 100, 0, &st);
    assert(st.rt_attempted && st.rt_enabled && st.rt_errno == 0);
    assert(st.mem_attempted && st.mem_locked && st.mem_errno == 0);
    assert(st.rt_throttled && st.rt_runtime_us == 950000 && st.rt_period_us == 1000000);
    assert(!st.pause_insufficient);
    assert(atomic_load(&h75_fake_rt_sets) == 1);
    assert(atomic_load(&h75_fake_mlock_calls) == 1);
    assert(atomic_load(&h75_fake_last_policy) == SCHED_FIFO);
    assert(atomic_load(&h75_fake_last_prio) == H75_GPIO_RT_DEFAULT_PRIO);
    h75_gpio_rt_restore(&st);
    assert(atomic_load(&h75_fake_rt_restores) == 1);
    assert(atomic_load(&h75_fake_last_policy) == SCHED_OTHER);

    /* 2. RT-throttle pause threshold math across 990000/1000000, 950000/1000000, and -1. */
    /* 2a. 990000/1000000 at 11.1 ms (~90 Hz): min_pause=113 us, recommended=145 us. */
    h75_fake_rt_reset();
    atomic_store(&h75_fake_rt_runtime_us, 990000);
    atomic_store(&h75_fake_rt_period_us, 1000000);
    run_capture_stderr(true, 80, false, 80, 11100, &st, errbuf, sizeof(errbuf));
    assert(st.rt_throttled && st.pause_insufficient);
    assert(st.min_pause_us == 113 && st.recommended_pause_us == 145);
    assert(strstr(errbuf, "frame_pause_us=80") != NULL);
    assert(strstr(errbuf, "recommended >= 145 us") != NULL);

    /* Above threshold (150 us >= 113 us): silent, records same recommended_pause_us. */
    run_capture_stderr(true, 80, false, 150, 11100, &st, errbuf, sizeof(errbuf));
    assert(st.rt_throttled && !st.pause_insufficient);
    assert(st.min_pause_us == 113 && st.recommended_pause_us == 145);
    assert(errbuf[0] == '\0');

    /* 2b. 990000/1000000 at 4.2 ms (~238 Hz, e.g. trimmed): min_pause=43 us, rec=61 us. */
    run_capture_stderr(true, 80, false, 80, 4200, &st, errbuf, sizeof(errbuf));
    assert(st.rt_throttled && !st.pause_insufficient);
    assert(st.min_pause_us == 43 && st.recommended_pause_us == 61);
    assert(errbuf[0] == '\0');

    run_capture_stderr(true, 80, false, 40, 4200, &st, errbuf, sizeof(errbuf));
    assert(st.rt_throttled && st.pause_insufficient);
    assert(strstr(errbuf, "frame_pause_us=40") != NULL);

    /* 2c. 950000/1000000 at 11.1 ms: min_pause=585 us, rec=712 us. */
    atomic_store(&h75_fake_rt_runtime_us, 950000);
    run_capture_stderr(true, 80, false, 150, 11100, &st, errbuf, sizeof(errbuf));
    assert(st.rt_throttled && st.pause_insufficient);
    assert(st.min_pause_us == 585 && st.recommended_pause_us == 712);

    /* 2d. -1/1000000 (throttling disabled): silent, recommended_pause_us == 0. */
    atomic_store(&h75_fake_rt_runtime_us, -1);
    run_capture_stderr(true, 80, false, 0, 11100, &st, errbuf, sizeof(errbuf));
    assert(!st.rt_throttled && !st.pause_insufficient);
    assert(st.min_pause_us == 0 && st.recommended_pause_us == 0);
    assert(errbuf[0] == '\0');

    /* 3. Missing privileges (non-root EPERM): degrades cleanly, never aborts. */
    h75_fake_rt_reset();
    atomic_store(&h75_fake_rt_error, EPERM);
    atomic_store(&h75_fake_mlock_error, EPERM);
    h75_gpio_rt_apply(true, 80, true, 0, 11100, &st);
    assert(st.rt_attempted && !st.rt_enabled && st.rt_errno == EPERM);
    assert(st.mem_attempted && !st.mem_locked && st.mem_errno == EPERM);
    assert(atomic_load(&h75_fake_rt_sets) == 1);
    assert(atomic_load(&h75_fake_mlock_calls) == 1);
    /* Restore must be a no-op when RT was never enabled. */
    h75_gpio_rt_restore(&st);
    assert(atomic_load(&h75_fake_rt_restores) == 0);

    /* 4. Disabled mode (--no-rt): zero RT or mlock calls. */
    h75_fake_rt_reset();
    h75_gpio_rt_apply(false, 80, false, 0, 11100, &st);
    assert(!st.rt_attempted && !st.rt_enabled);
    assert(!st.mem_attempted && !st.mem_locked);
    assert(atomic_load(&h75_fake_rt_sets) == 0);
    assert(atomic_load(&h75_fake_mlock_calls) == 0);

    /* 5. Priority clamping and blanked pause accounting. */
    h75_fake_rt_reset();
    h75_gpio_rt_apply(true, 0, false, 0, 0, &st);
    assert(st.rt_enabled && atomic_load(&h75_fake_last_prio) == 1);
    h75_gpio_rt_apply(true, 200, false, 0, 0, &st);
    assert(st.rt_enabled && atomic_load(&h75_fake_last_prio) == 99);

    h75_gpio_blank_pause(0);
    assert(atomic_load(&h75_fake_pause_calls) == 0);
    h75_gpio_blank_pause(75);
    h75_gpio_blank_pause(125);
    assert(atomic_load(&h75_fake_pause_calls) == 2);
    assert(atomic_load(&h75_fake_pause_us_total) == 200);

    puts("gpio RT/mlock/pause helper tests passed (fake syscalls only)");
    return 0;
}
