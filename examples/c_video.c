/*
 * Starter 03 (C): Loop a local video file (with optional CRT post-process shader).
 * Defaults to 64x64 --gpio.
 *
 * Build in-repo:
 *   make examples
 *   taskset -c 0-2 ./build/release/c_video /path/to/clip.mp4 --preserve-aspect
 *   ./build/release/c_video /path/to/clip.mp4 --offscreen --crt --preserve-aspect
 *
 * Build standalone (after `sudo make install`):
 *   gcc examples/c_video.c $(pkg-config --cflags --libs rpihub75_gpu) -o my_video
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
        "Usage: %s <video_file> [options]\n"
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
        "Playback options:\n"
        "  --crt                  Apply shaders/retro_tv.glsl + FXAA\n"
        "  --shader PATH          Custom GLSL post-process shader (samples iChannel0)\n"
        "  --no-fxaa              Disable FXAA when a post-process shader is active\n"
        "  --preserve-aspect      Letterbox/pillarbox instead of stretching\n"
        "  --no-loop              Stop at end of video instead of looping\n"
        "  --seconds N            Duration in seconds (default: Ctrl+C on GPIO, 3s offscreen)\n",
        prog);
}

int main(int argc, char **argv) {
    uint32_t width = 64, height = 64, panel_w = 0, panel_h = 0, chains = 0, ports = 0;
    uint32_t fps = 60, brightness = 120, output_mode = H75_OUTPUT_WEIGHTED_BCM_PLANE_MAJOR;
    uint32_t panel_order = 0, mapping = 0;
    const char *mode_name = "plane-major", *order_name = "rgb";
    const char *video = NULL, *shader = NULL;
    bool offscreen = false, loop = true, preserve_aspect = false, fxaa = true;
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
        else if (!strcmp(argv[i], "--crt")) shader = "shaders/retro_tv.glsl";
        else if (!strcmp(argv[i], "--shader") && i + 1 < argc) shader = argv[++i];
        else if (!strcmp(argv[i], "--no-fxaa")) fxaa = false;
        else if (!strcmp(argv[i], "--preserve-aspect")) preserve_aspect = true;
        else if (!strcmp(argv[i], "--no-loop")) loop = false;
        else if (!strcmp(argv[i], "--seconds") && i + 1 < argc) seconds = strtod(argv[++i], NULL);
        else if (!strcmp(argv[i], "--offscreen")) offscreen = true;
        else if (!strcmp(argv[i], "--gpio")) offscreen = false;
        else if (argv[i][0] != '-' && !video) video = argv[i];
        else {
            print_usage(argv[0]);
            return (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) ? 0 : 2;
        }
    }
    if (!video) {
        print_usage(argv[0]);
        return 2;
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
    cfg.video_preserve_aspect = preserve_aspect;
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
    int rc = 1;
    if (h75_runtime_create(&cfg, &rt, &err) || h75_runtime_start(rt, &err)) {
        fprintf(stderr, "hub75 error: %s\n", err.message);
        goto cleanup;
    }

    /* Decode directly via FFmpeg, or route decoded frames through a GLSL shader. */
    h75_status st = shader
        ? h75_runtime_play_video_shader(rt, video, shader, loop, 1.0f, fxaa, NULL, &err)
        : h75_runtime_play_file(rt, video, true, loop, 1.0f, NULL, &err);
    if (st != H75_OK || h75_runtime_content_ready(rt, 10000, &err) != H75_OK) {
        fprintf(stderr, "video error: %s\n", err.message);
        goto cleanup;
    }

    signal(SIGINT, on_sigint);
    double start = now_sec();
    while (!g_stop && (seconds <= 0.0 || now_sec() - start < seconds)) {
        h75_status w = h75_runtime_wait_content(rt, 100, &err);
        if (w == H75_OK) break;            /* Reached EOF (when --no-loop is set). */
        if (w != H75_TIMEOUT) {
            fprintf(stderr, "playback error: %s\n", err.message);
            goto cleanup;
        }
    }

    h75_runtime_stop_content(rt, 5000, &err);
    h75_stats stats;
    h75_runtime_stats(rt, &stats);
    printf("Done (%s): submitted=%llu consumed=%llu\n",
           video, (unsigned long long)stats.submitted, (unsigned long long)stats.consumed);
    rc = 0;

cleanup:
    if (rt) {
        h75_runtime_close(rt, 5000, &err);
        h75_runtime_destroy(rt);
    }
    return rc;
}
