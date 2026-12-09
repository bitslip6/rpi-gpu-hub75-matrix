/*
 * Starter 01 (C): Fill an RGBA pixel buffer in C and push frames to the display.
 * Defaults to 64x64 --gpio.
 *
 * Build in-repo:
 *   make examples
 *   taskset -c 0-2 ./build/release/c_pixel_buffer
 *   ./build/release/c_pixel_buffer --offscreen
 *
 * Build standalone (after `sudo make install`):
 *   gcc examples/c_pixel_buffer.c $(pkg-config --cflags --libs rpihub75_gpu) -o my_app
 *   (or use `rpihub75` instead of `rpihub75_gpu` for a CPU-only build)
 */
#define _POSIX_C_SOURCE 200809L
#include <hub75_runtime.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static volatile sig_atomic_t g_stop = 0;
static void on_sigint(int sig) { (void)sig; g_stop = 1; }

/* Simple 0..255 triangle wave (avoids requiring -lm on standalone compile lines). */
static uint8_t tri_wave(unsigned v) {
    v &= 511u;
    return (uint8_t)(v < 256u ? v : 511u - v);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static bool parse_output_mode(const char *s, uint32_t *out) {
    if (!strcmp(s, "plane-major")) { *out = H75_OUTPUT_WEIGHTED_BCM_PLANE_MAJOR; return true; }
    if (!strcmp(s, "row-major"))   { *out = H75_OUTPUT_WEIGHTED_BCM; return true; }
    if (!strcmp(s, "equal-slot"))  { *out = H75_OUTPUT_EQUAL_SLOT; return true; }
    return false;
}

static bool parse_panel_order(const char *s, uint32_t *out) {
    static const char *names[] = {"rgb", "rbg", "grb", "gbr", "brg", "bgr"};
    for (uint32_t i = 0; i < 6u; ++i)
        if (!strcmp(s, names[i])) { *out = i; return true; }
    return false;
}

static bool parse_mapping(const char *s, uint32_t *out) {
    static const char *names[] = {"none", "flip", "mirror", "mirror-flip"};
    for (uint32_t i = 0; i < 4u; ++i)
        if (!strcmp(s, names[i])) { *out = i; return true; }
    return false;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s [options]\n"
        "Hardware & output options (default: -W 64 -H 64 --gpio):\n"
        "  -W, --width N          Total display width in pixels (default: 64)\n"
        "  -H, --height N         Total display height in pixels (default: 64)\n"
        "  --panel-width N        Single panel width (default: inferred, 64)\n"
        "  --panel-height N       Single panel height (default: inferred, 64/32)\n"
        "  -c, --chains N         Chained panels per port (default: width/panel-width)\n"
        "  -p, --ports N          Parallel HUB75 ports 1..3 (default: height/panel-height)\n"
        "  -f, --fps N            Target frame rate 1..200 (default: 60)\n"
        "  -b, --brightness N     LED brightness 0..254 (default: 120)\n"
        "  --output-mode MODE     plane-major | row-major | equal-slot (default: plane-major)\n"
        "  --panel-order ORDER    rgb | rbg | grb | gbr | brg | bgr (default: rgb)\n"
        "  --mapping MAP          none | flip | mirror | mirror-flip (default: none)\n"
        "  --gpio                 Drive physical panels (default; Pi 5: taskset -c 0-2)\n"
        "  --offscreen            Render without GPIO\n"
        "  --seconds N            Duration in seconds (default: Ctrl+C on GPIO, 3s offscreen)\n",
        prog);
}

int main(int argc, char **argv) {
    uint32_t width = 64, height = 64, panel_w = 0, panel_h = 0, chains = 0, ports = 0;
    uint32_t fps = 60, brightness = 120, output_mode = H75_OUTPUT_WEIGHTED_BCM_PLANE_MAJOR;
    uint32_t panel_order = 0, mapping = 0;
    const char *mode_name = "plane-major", *order_name = "rgb";
    bool offscreen = false;
    double seconds = -1.0;

    for (int i = 1; i < argc; ++i) {
        if ((!strcmp(argv[i], "-W") || !strcmp(argv[i], "--width")) && i + 1 < argc)
            width = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if ((!strcmp(argv[i], "-H") || !strcmp(argv[i], "--height")) && i + 1 < argc)
            height = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--panel-width") && i + 1 < argc)
            panel_w = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--panel-height") && i + 1 < argc)
            panel_h = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if ((!strcmp(argv[i], "-c") || !strcmp(argv[i], "--chains")) && i + 1 < argc)
            chains = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if ((!strcmp(argv[i], "-p") || !strcmp(argv[i], "--ports")) && i + 1 < argc)
            ports = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if ((!strcmp(argv[i], "-f") || !strcmp(argv[i], "--fps")) && i + 1 < argc)
            fps = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if ((!strcmp(argv[i], "-b") || !strcmp(argv[i], "--brightness")) && i + 1 < argc)
            brightness = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--output-mode") && i + 1 < argc &&
                 parse_output_mode(argv[i + 1], &output_mode))
            mode_name = argv[++i];
        else if (!strcmp(argv[i], "--panel-order") && i + 1 < argc &&
                 parse_panel_order(argv[i + 1], &panel_order))
            order_name = argv[++i];
        else if (!strcmp(argv[i], "--mapping") && i + 1 < argc &&
                 parse_mapping(argv[i + 1], &mapping))
            ++i;
        else if (!strcmp(argv[i], "--seconds") && i + 1 < argc)
            seconds = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--offscreen")) offscreen = true;
        else if (!strcmp(argv[i], "--gpio")) offscreen = false;
        else {
            print_usage(argv[0]);
            return (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) ? 0 : 2;
        }
    }
    if (seconds < 0.0) seconds = offscreen ? 3.0 : 0.0;

    h75_config cfg;
    h75_config_default(&cfg);
    cfg.width = width;
    cfg.height = height;
    cfg.panel_width = panel_w ? panel_w : ((width >= 64u && width % 64u == 0u) ? 64u : width);
    cfg.panel_height = panel_h ? panel_h : ((height % 64u == 0u) ? 64u : ((height % 32u == 0u) ? 32u : height));
    cfg.chains = chains ? chains : (cfg.panel_width ? width / cfg.panel_width : 1u);
    cfg.ports = ports ? ports : (cfg.panel_height ? height / cfg.panel_height : 1u);
    cfg.output_mode = output_mode;
    cfg.panel_order = panel_order;
    cfg.mapping = mapping;
    cfg.fps = fps;
    cfg.brightness = brightness;
    cfg.offscreen = offscreen;

    printf("Display: %ux%u (%ux%u panels of %ux%u) | %s | %u FPS | brightness=%u/254 | %s | %s\n"
           "Common options: -W/--width -H/--height --panel-width --panel-height -c/--chains -p/--ports\n"
           "                -f/--fps -b/--brightness --output-mode --panel-order --mapping\n"
           "                --gpio (default) | --offscreen  (--help for all)\n",
           cfg.width, cfg.height, cfg.chains, cfg.ports, cfg.panel_width, cfg.panel_height,
           offscreen ? "offscreen" : "gpio", cfg.fps, cfg.brightness, mode_name, order_name);
    fflush(stdout);

    h75_runtime *rt = NULL;
    h75_error err = {0};
    if (h75_runtime_create(&cfg, &rt, &err) || h75_runtime_start(rt, &err)) {
        fprintf(stderr, "hub75 error: %s\n", err.message);
        h75_runtime_destroy(rt);
        return 1;
    }

    size_t bytes = (size_t)width * height * 4u;
    uint8_t *rgba = malloc(bytes);
    if (!rgba) {
        h75_runtime_close(rt, 5000, &err);
        h75_runtime_destroy(rt);
        return 1;
    }

    signal(SIGINT, on_sigint);
    double start = now_sec();
    struct timespec frame_delay = {.tv_sec = 0, .tv_nsec = 1000000000L / (long)(cfg.fps ? cfg.fps : 60u)};
    while (!g_stop && (seconds <= 0.0 || now_sec() - start < seconds)) {
        unsigned phase = (unsigned)((now_sec() - start) * 180.0);
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) {
                size_t idx = ((size_t)y * width + x) * 4u;
                unsigned v = (x * 4u + phase) + (y * 4u - phase / 2u);
                rgba[idx + 0] = tri_wave(v);
                rgba[idx + 1] = tri_wave(v + 170u);
                rgba[idx + 2] = tri_wave(v + 340u);
                rgba[idx + 3] = 255u;
            }
        }
        /* Acquire a ring slot, copy the full RGBA frame, and submit in one call. */
        if (h75_runtime_upload_frame(rt, rgba, bytes, width * 4u, 4, 1000, &err) != H75_OK) {
            fprintf(stderr, "upload error: %s\n", err.message);
            break;
        }
        nanosleep(&frame_delay, NULL);
    }

    h75_stats st;
    h75_runtime_stats(rt, &st);
    printf("Done: submitted=%llu consumed=%llu\n",
           (unsigned long long)st.submitted, (unsigned long long)st.consumed);

    free(rgba);
    h75_runtime_close(rt, 5000, &err);
    h75_runtime_destroy(rt);
    return 0;
}
