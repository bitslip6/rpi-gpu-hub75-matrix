#ifndef H75_RUNTIME_DEMO_H
#define H75_RUNTIME_DEMO_H
/* CLI only. Shared by ./example --runtime and the native runtime demo.
 * Offscreen by default; never use --gpio before verifying wiring/topology. */
#include "hub75_runtime.h"
#include "util.h"
#include "runtime_dashboard_metrics.h"
#include "runtime_text.h"
#include <errno.h>
#include <inttypes.h>
#include <sched.h>
#include <signal.h>
#include <stdarg.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

static volatile sig_atomic_t runtime_demo_stop;
static void runtime_demo_signal(int sig) {
    (void)sig;
    runtime_demo_stop = 1;
}
static uint64_t runtime_demo_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}
static uint64_t runtime_demo_cpu_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}
static int runtime_demo_compare(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}
/* Diagnostic-only UI: no renderer/scanner thread or public ABI changes. */
typedef enum {
    RUNTIME_STYLE_NORMAL, RUNTIME_STYLE_TITLE, RUNTIME_STYLE_GOOD,
    RUNTIME_STYLE_ACCENT, RUNTIME_STYLE_MUTED, RUNTIME_STYLE_WARNING, RUNTIME_STYLE_ERROR
} runtime_demo_style;

typedef struct {
    bool enabled, terminal, color;
    unsigned columns, rows, row;
    uint64_t started, previous_ns, previous_cpu;
    h75_stats previous;
    runtime_demo_cpu_window cpu_window;
} runtime_demo_dashboard;

typedef struct {
    char text[416];
} runtime_demo_value;

typedef struct {
    size_t start, length;
} runtime_demo_span;

static runtime_demo_value runtime_demo_fixed(const char *format, ...) {
    runtime_demo_value value;
    va_list args;
    va_start(args, format);
    vsnprintf(value.text, sizeof(value.text), format, args);
    va_end(args);
    return value;
}

/* Display-cell width of a Unicode code point (0 combining/control, 2 wide, 1 narrow). */
static size_t runtime_demo_cp_width(uint32_t cp) {
    if (cp < 0x20u || (cp >= 0x7Fu && cp < 0xA0u)) return 0;
    if (cp == 0x00ADu || cp == 0x200Bu || cp == 0x200Cu || cp == 0x200Du ||
        cp == 0x2060u || cp == 0xFEFFu ||
        (cp >= 0x0300u && cp <= 0x036Fu) || (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
        (cp >= 0x1DC0u && cp <= 0x1DFFu) || (cp >= 0x20D0u && cp <= 0x20FFu) ||
        (cp >= 0xFE00u && cp <= 0xFE0Fu) || (cp >= 0xFE20u && cp <= 0xFE2Fu) ||
        (cp >= 0xE0100u && cp <= 0xE01EFu))
        return 0;
    if (cp >= 0x1100u && (
        cp <= 0x115Fu || cp == 0x2329u || cp == 0x232Au ||
        (cp >= 0x2E80u && cp <= 0xA4CFu && cp != 0x303Fu) ||
        (cp >= 0xAC00u && cp <= 0xD7A3u) || (cp >= 0xF900u && cp <= 0xFAFFu) ||
        (cp >= 0xFE10u && cp <= 0xFE19u) || (cp >= 0xFE30u && cp <= 0xFE6Fu) ||
        (cp >= 0xFF00u && cp <= 0xFF60u) || (cp >= 0xFFE0u && cp <= 0xFFE6u) ||
        (cp >= 0x1F300u && cp <= 0x1FAFFu) ||
        (cp >= 0x20000u && cp <= 0x2FFFDu) || (cp >= 0x30000u && cp <= 0x3FFFDu)))
        return 2;
    return 1;
}

/* Return the byte prefix of s fitting within max_cols terminal display cells,
 * stopping before any incomplete or invalid UTF-8 sequence. */
static size_t runtime_demo_utf8_clip(const char *s, size_t max_cols) {
    if (max_cols == 0) return 0;
    size_t bytes = 0, cols = 0;
    while (s[bytes]) {
        unsigned char c = (unsigned char)s[bytes];
        size_t char_len;
        uint32_t cp;
        if (c < 0x80u) {
            char_len = 1;
            cp = c;
        } else if ((c & 0xE0u) == 0xC0u) {
            char_len = 2;
            cp = c & 0x1Fu;
        } else if ((c & 0xF0u) == 0xE0u) {
            char_len = 3;
            cp = c & 0x0Fu;
        } else if ((c & 0xF8u) == 0xF0u) {
            char_len = 4;
            cp = c & 0x07u;
        } else {
            break;
        }
        size_t avail = 1;
        while (avail < char_len && (((unsigned char)s[bytes + avail]) & 0xC0u) == 0x80u) {
            cp = (cp << 6) | ((unsigned char)s[bytes + avail] & 0x3Fu);
            ++avail;
        }
        if (avail < char_len) break;
        if ((char_len == 2 && cp < 0x80u) ||
            (char_len == 3 && (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu))) ||
            (char_len == 4 && (cp < 0x10000u || cp > 0x10FFFFu)))
            break;
        size_t width = runtime_demo_cp_width(cp);
        if (width > 0 && cols + width > max_cols) break;
        bytes += char_len;
        cols += width;
    }
    return bytes;
}

static void runtime_demo_dashboard_render(runtime_demo_dashboard *d, runtime_demo_style style,
                                          char *line, const runtime_demo_span *spans, unsigned count) {
    /* Source paths must never inject terminal controls or break snapshot rows. */
    for (char *p = line; *p; ++p)
        if ((unsigned char)*p < 32 || (unsigned char)*p == 127) *p = '?';
    if (!d->terminal) {
        fprintf(stderr, "%s\n", line);
        return;
    }
    if (++d->row >= d->rows) return;
    static const char *const labels[] = {
        "\033[0;37m", "\033[0;1;36m", "\033[0;1;32m", "\033[0;36m", "\033[0;2m",
        "\033[0;1;33m", "\033[0;1;31m"
    };
    /* Clip visible text by UTF-8 codepoints, not raw bytes; never split an
     * ANSI escape sequence or a multi-byte UTF-8 character. Restore label
     * style after each value, including bold/dim attributes. */
    size_t max_cols = d->columns > 1 ? (size_t)(d->columns - 1) : 0;
    size_t visible = runtime_demo_utf8_clip(line, max_cols), offset = 0;
    fputs("\033[2K", stderr);
    if (d->color) fputs(labels[style], stderr);
    for (unsigned i = 0; i < count && spans[i].start < visible; ++i) {
        size_t start = spans[i].start, length = spans[i].length;
        fwrite(line + offset, 1, start - offset, stderr);
        if (length > visible - start) length = visible - start;
        if (d->color) fputs("\033[0;94m", stderr);
        fwrite(line + start, 1, length, stderr);
        if (d->color) fputs(labels[style], stderr);
        offset = start + length;
    }
    fwrite(line + offset, 1, visible - offset, stderr);
    if (d->color) fputs("\033[0m", stderr);
    fputc('\n', stderr);
}

static void runtime_demo_dashboard_line(runtime_demo_dashboard *d, runtime_demo_style style,
                                         const char *format, ...) {
    char line[1024];
    va_list args;
    va_start(args, format);
    vsnprintf(line, sizeof(line), format, args);
    va_end(args);
    runtime_demo_dashboard_render(d, style, line, NULL, 0);
}

/* Internal templates use {} for individually styled values. Templates and
 * control sequences are trusted; all inserted text is sanitized by render. */
static void runtime_demo_dashboard_fields(runtime_demo_dashboard *d, runtime_demo_style style,
                                           const char *format, const runtime_demo_value *values,
                                           unsigned count) {
    char line[1024];
    runtime_demo_span spans[16];
    size_t length = 0;
    unsigned used = 0;
    for (const char *p = format; *p && length < sizeof(line) - 1; ++p) {
        if (p[0] == '{' && p[1] == '}' && used < count && used < 16) {
            size_t n = strlen(values[used].text);
            if (n > sizeof(line) - 1 - length) n = sizeof(line) - 1 - length;
            spans[used] = (runtime_demo_span){length, n};
            memcpy(line + length, values[used].text, n);
            length += n;
            ++used;
            ++p;
        } else line[length++] = *p;
    }
    line[length] = '\0';
    runtime_demo_dashboard_render(d, style, line, spans, used);
}

#define RUNTIME_FIELDS(d, style, text, ...) do { \
    const runtime_demo_value fields_[] = {__VA_ARGS__}; \
    runtime_demo_dashboard_fields((d), (style), (text), fields_, \
        (unsigned)(sizeof(fields_) / sizeof(fields_[0]))); \
} while (0)

static void runtime_demo_dashboard_begin(runtime_demo_dashboard *d, bool enabled,
                                         h75_runtime *r) {
    *d = (runtime_demo_dashboard){.enabled = enabled, .columns = 80, .rows = 24};
    if (!enabled) return;
    const char *term = getenv("TERM");
    d->terminal = isatty(STDERR_FILENO) && term && strcmp(term, "dumb");
    const char *no_color = getenv("NO_COLOR");
    d->color = d->terminal && !(no_color && *no_color);
    d->started = d->previous_ns = runtime_demo_ns();
    d->previous_cpu = runtime_demo_cpu_ns();
    h75_runtime_stats(r, &d->previous);
    if (d->terminal) {
        /* An alternate screen preserves shell scrollback; always restore on exit. */
        struct winsize size;
        if (!ioctl(STDERR_FILENO, TIOCGWINSZ, &size) && size.ws_col && size.ws_row) {
            d->columns = size.ws_col;
            d->rows = size.ws_row;
        }
        fputs("\033[?1049h\033[?25l\033[2J\033[H", stderr);
        runtime_demo_dashboard_line(d, RUNTIME_STYLE_TITLE, "HUB75 / LIVE RUNTIME");
        runtime_demo_dashboard_line(d, RUNTIME_STYLE_MUTED, "Collecting first 0.5 s sample...");
        fflush(stderr);
    }
}

static void runtime_demo_dashboard_update(runtime_demo_dashboard *d, h75_runtime *r,
                                          const h75_config *c, const char *source, float speed,
                                          bool force) {
    if (!d->enabled) return;
    uint64_t now = runtime_demo_ns(), interval = now - d->previous_ns;
    if (!force && interval < RUNTIME_DEMO_REFRESH_NS) return;
    if (!interval) return;
    h75_stats stats;
    h75_runtime_stats(r, &stats);
    uint64_t cpu = runtime_demo_cpu_ns();
    uint64_t submitted = stats.submitted - d->previous.submitted;
    uint64_t consumed = stats.consumed - d->previous.consumed;
    uint64_t mapped = stats.mapped - d->previous.mapped;
    uint64_t scanned = stats.scanned - d->previous.scanned;
    float hz = 1e9f / (float)interval;
    float cpu_percent = runtime_demo_cpu_average(&d->cpu_window, cpu - d->previous_cpu, interval);
    float latency = consumed ? (float)(stats.latency_total_ns - d->previous.latency_total_ns) /
                                   (float)consumed / 1e6f : 0;
    float render = submitted ? (float)(stats.render_ns - d->previous.render_ns) /
                                  (float)submitted / 1e6f : 0;
    float wait = submitted ? (float)(stats.queue_wait_ns - d->previous.queue_wait_ns) /
                                (float)submitted / 1e6f : 0;
    float map = mapped ? (float)(stats.map_ns - d->previous.map_ns) / (float)mapped / 1e6f : 0;
    float copy = consumed ? (float)(stats.copy_ns - d->previous.copy_ns) / (float)consumed / 1e6f : 0;
    char memory[48] = "n/a";
    float resident_mib = 0;
    FILE *statm = fopen("/proc/self/statm", "r");
    unsigned long total_pages, resident_pages;
    long page_size = sysconf(_SC_PAGESIZE);
    if (statm) {
        if (fscanf(statm, "%lu %lu", &total_pages, &resident_pages) == 2 && page_size > 0) {
            resident_mib = (float)resident_pages * (float)page_size / 1048576.f;
            snprintf(memory, sizeof(memory), "%.1f MiB", (double)resident_mib);
        }
        fclose(statm);
    }
    uint64_t uptime = (now - d->started) / 1000000000u;
    const char *state = stats.state == H75_RUNNING ? "RUNNING" :
                        stats.state == H75_STOPPING ? "STOPPING" :
                        stats.state == H75_STOPPED ? "STOPPED" :
                        stats.state == H75_CLOSED ? "CLOSED" : "CREATED";
    if (stats.paused) state = "PAUSED";
    if (d->terminal) {
        struct winsize size;
        if (!ioctl(STDERR_FILENO, TIOCGWINSZ, &size) && size.ws_col && size.ws_row) {
            d->columns = size.ws_col;
            d->rows = size.ws_row;
        }
        d->row = 0;
        fputs("\033[H", stderr);
    }
    runtime_demo_dashboard_line(d, RUNTIME_STYLE_TITLE,
        "HUB75  /  LIVE RUNTIME                              Ctrl+C to stop");
    RUNTIME_FIELDS(d, stats.paused ? RUNTIME_STYLE_WARNING :
        stats.state == H75_RUNNING ? RUNTIME_STYLE_GOOD : RUNTIME_STYLE_MUTED,
        "{}  |  up {}  |  UI {} ms / sample {} s",
        runtime_demo_fixed("%s", state),
        runtime_demo_fixed("%02" PRIu64 ":%02" PRIu64 ":%02" PRIu64,
                           uptime / 3600, uptime / 60 % 60, uptime % 60),
        runtime_demo_fixed("%" PRIu64, RUNTIME_DEMO_REFRESH_NS / UINT64_C(1000000)),
        runtime_demo_fixed("%.2f", (double)((float)interval / 1e9f)));
    RUNTIME_FIELDS(d, RUNTIME_STYLE_MUTED, "Canvas {}  |  panels {}  |  {} chains x {} ports",
        runtime_demo_fixed("%ux%u", c->width, c->height),
        runtime_demo_fixed("%ux%u", c->panel_width, c->panel_height),
        runtime_demo_fixed("%u", c->chains), runtime_demo_fixed("%u", c->ports));
    const bool weighted = h75_output_is_weighted(c->output_mode);
    const char *mode = c->output_mode == H75_OUTPUT_WEIGHTED_BCM_PLANE_MAJOR ? "weighted-bcm (plane-major)" :
                       weighted ? "weighted-bcm (row-major)" : "equal-slot";
    if (weighted) {
        const uint32_t active_bits = stats.active_pwm_bits ? stats.active_pwm_bits : c->pwm_bits;
        RUNTIME_FIELDS(d, RUNTIME_STYLE_MUTED,
            "Output {} |  {} |  curve {}  |  {} bits (active bits {}/{})",
            runtime_demo_fixed("%-9s", c->offscreen ? "offscreen" : "GPIO"),
            runtime_demo_fixed("%-12s", mode),
            runtime_demo_fixed("%s", c->color_curve == H75_COLOR_CIE ? "CIE" : "gamma"),
            runtime_demo_fixed("%u", c->pwm_bits),
            runtime_demo_fixed("%u", active_bits),
            runtime_demo_fixed("%u", c->pwm_bits));
    } else {
        RUNTIME_FIELDS(d, RUNTIME_STYLE_MUTED, "Output {} |  {} |  curve {}  |  {} bits",
            runtime_demo_fixed("%-9s", c->offscreen ? "offscreen" : "GPIO"),
            runtime_demo_fixed("%-12s", mode),
            runtime_demo_fixed("%s", c->color_curve == H75_COLOR_CIE ? "CIE" : "gamma"),
            runtime_demo_fixed("%u", c->bit_depth));
    }
    RUNTIME_FIELDS(d, RUNTIME_STYLE_MUTED, "Brightness {}/254  |  playback speed {}x",
        runtime_demo_fixed("%u", c->brightness), runtime_demo_fixed("%.3g", (double)speed));
    RUNTIME_FIELDS(d, RUNTIME_STYLE_MUTED, "Dither temporal {}  |  spatial {}{}",
        runtime_demo_fixed("%s", weighted ? "n/a" :
                           c->quant_dither ? "on" : "off"),
        runtime_demo_fixed("%.0f", (double)c->dither),
        runtime_demo_fixed("%s", c->offscreen ? " (offscreen: not applied)" : ""));
    RUNTIME_FIELDS(d, (float)consumed * hz < (float)c->fps * .9f ?
        RUNTIME_STYLE_WARNING : RUNTIME_STYLE_GOOD, "Content FPS {}  / target {}  |  submitted {} fps",
        runtime_demo_fixed("%7.1f", (double)((float)consumed * hz)),
        runtime_demo_fixed("%u", c->fps),
        runtime_demo_fixed("%7.1f", (double)((float)submitted * hz)));
    if (c->offscreen) {
        RUNTIME_FIELDS(d, RUNTIME_STYLE_MUTED, "Panel refresh {}  (offscreen: no GPIO scanning)",
            runtime_demo_fixed("    n/a"));
    } else {
        float cycle = scanned ? (float)(stats.scan_ns - d->previous.scan_ns) / (float)scanned / 1e6f : 0;
        RUNTIME_FIELDS(d, RUNTIME_STYLE_ACCENT, "Panel refresh {} Hz  |  cycle {} ms  |  map {} fps",
            runtime_demo_fixed("%7.1f", (double)((float)scanned * hz)),
            runtime_demo_fixed("%.3f", (double)cycle),
            runtime_demo_fixed("%.1f", (double)((float)mapped * hz)));
        RUNTIME_FIELDS(d, stats.rt_active ? RUNTIME_STYLE_GOOD : RUNTIME_STYLE_MUTED,
            "Scanner RT {}  |  mlock {}  |  OE {}  |  camera {}  |  trim {}  |  blank pause {} us",
            runtime_demo_fixed("%s", stats.rt_active ? "FIFO" : "default"),
            runtime_demo_fixed("%s", stats.mem_locked ? "locked" : "unlocked"),
            stats.pio_oe_active && stats.pio_dma_underruns
                ? runtime_demo_fixed("PIO-DMA(u=%" PRIu64 ")", stats.pio_dma_underruns)
                : runtime_demo_fixed("%s", stats.pio_oe_active ? "PIO-DMA" : "RIO-SW"),
            runtime_demo_fixed("%s", c->video_record ? "on" : "off"),
            runtime_demo_fixed("%s", c->auto_trim_dark ? "on" : "off"),
            runtime_demo_fixed("%u", c->frame_pause_us));
    }
    RUNTIME_FIELDS(d, RUNTIME_STYLE_ACCENT, "CPU {}% (2s avg; 100% = 1 core)  |  RSS {}",
        runtime_demo_fixed("%6.1f", (double)cpu_percent), runtime_demo_fixed("%s", memory));
    RUNTIME_FIELDS(d, stats.dropped > d->previous.dropped ? RUNTIME_STYLE_ERROR :
        stats.queue_occupancy == c->queue_depth ? RUNTIME_STYLE_WARNING : RUNTIME_STYLE_NORMAL,
        "Input queue {}/{}  |  map drops +{}  / total {}",
        runtime_demo_fixed("%u", stats.queue_occupancy), runtime_demo_fixed("%u", c->queue_depth),
        runtime_demo_fixed("%" PRIu64, stats.dropped - d->previous.dropped),
        runtime_demo_fixed("%" PRIu64, stats.dropped));
    float last_latency = (float)stats.latency_ns / 1e6f;
    RUNTIME_FIELDS(d, latency > 1000.f / (float)c->fps ? RUNTIME_STYLE_WARNING : RUNTIME_STYLE_NORMAL,
        "Latency avg {} ms  |  last {} ms (submit -> consume)",
        runtime_demo_fixed("%7.3f", (double)latency), runtime_demo_fixed("%7.3f", (double)last_latency));
    RUNTIME_FIELDS(d, RUNTIME_STYLE_MUTED, "Stage ms/frame: render {}  wait {}  map {}  copy {}",
        runtime_demo_fixed("%.3f", (double)render), runtime_demo_fixed("%.3f", (double)wait),
        runtime_demo_fixed("%.3f", (double)map), runtime_demo_fixed("%.3f", (double)copy));
    RUNTIME_FIELDS(d, RUNTIME_STYLE_MUTED, "Totals: submitted {}  consumed {}  scans {}",
        runtime_demo_fixed("%" PRIu64, stats.submitted), runtime_demo_fixed("%" PRIu64, stats.consumed),
        runtime_demo_fixed("%" PRIu64, stats.scanned));
    RUNTIME_FIELDS(d, RUNTIME_STYLE_NORMAL, "Source: {}", runtime_demo_fixed("%.400s", source));
    if (d->terminal) fputs("\033[J", stderr);
    else fputc('\n', stderr);
    fflush(stderr);
    d->previous = stats;
    d->previous_ns = now;
    d->previous_cpu = cpu;
}

static void runtime_demo_dashboard_end(runtime_demo_dashboard *d) {
    if (d->terminal) {
        fputs("\033[?25h\033[?1049l", stderr);
        fflush(stderr);
        d->terminal = false;
    }
    d->enabled = false;
}

#define RUNTIME_DEMO_COMPILE_FRAME_NS UINT64_C(80000000)
#define RUNTIME_DEMO_COMPILE_INLINE_DELAY_NS UINT64_C(150000000)
#define RUNTIME_DEMO_COMPILE_TIMEOUT_MS 120000

typedef struct {
    bool active, shown, terminal, color, verbose, cursor_hidden;
    uint64_t started_ns, last_draw_ns, inline_delay_ns;
    unsigned frame;
    const char *shader;
} runtime_demo_compile_ui;

static void runtime_demo_compile_bar(char *out, size_t size, unsigned frame) {
    static const unsigned width = 24u, wave = 6u;
    const unsigned span = width - wave;
    const unsigned step = frame % (span * 2u);
    const unsigned pos = step <= span ? step : span * 2u - step;
    size_t n = 0;
    if (n + 1 < size) out[n++] = '[';
    for (unsigned i = 0; i < width; ++i) {
        const char *glyph = "\xe2\x96\x91"; /* ░ */
        if (i >= pos && i < pos + wave) {
            unsigned d = i - pos;
            if (d == 0 || d == wave - 1) glyph = "\xe2\x96\x92";      /* ▒ */
            else if (d == 1 || d == wave - 2) glyph = "\xe2\x96\x93"; /* ▓ */
            else glyph = "\xe2\x96\x88";                              /* █ */
        }
        size_t glen = strlen(glyph);
        if (n + glen + 2 >= size) break;
        memcpy(out + n, glyph, glen);
        n += glen;
    }
    if (n + 1 < size) out[n++] = ']';
    out[n] = '\0';
}

static void runtime_demo_compile_begin(runtime_demo_compile_ui *ui,
                                       const runtime_demo_dashboard *d,
                                       const char *shader) {
    *ui = (runtime_demo_compile_ui){0};
    if (!shader || !shader[0]) return;
    ui->active = true;
    ui->verbose = d->enabled;
    ui->shader = shader;
    ui->started_ns = runtime_demo_ns();
    ui->inline_delay_ns = RUNTIME_DEMO_COMPILE_INLINE_DELAY_NS;
    const char *delay_env = getenv("H75_COMPILE_INLINE_DELAY_MS");
    if (delay_env && delay_env[0]) {
        char *end = NULL;
        unsigned long long ms = strtoull(delay_env, &end, 10);
        if (end && *end == '\0' && ms <= 60000ULL)
            ui->inline_delay_ns = (uint64_t)ms * UINT64_C(1000000);
    }
    if (d->enabled) {
        ui->terminal = d->terminal;
        ui->color = d->color;
    } else {
        const char *term = getenv("TERM");
        ui->terminal = isatty(STDERR_FILENO) && term && strcmp(term, "dumb");
        const char *no_color = getenv("NO_COLOR");
        ui->color = ui->terminal && !(no_color && *no_color);
    }
}

static void runtime_demo_compile_tick(runtime_demo_compile_ui *ui, runtime_demo_dashboard *d,
                                      const h75_config *c, bool ready, bool force) {
    if (!ui->active) return;
    uint64_t now = runtime_demo_ns();
    if (!force && ui->shown && (now - ui->last_draw_ns) < RUNTIME_DEMO_COMPILE_FRAME_NS) return;
    static const char *const spinner[] = {
        "\xe2\xa0\x8b", "\xe2\xa0\x99", "\xe2\xa0\xb9", "\xe2\xa0\xb8", "\xe2\xa0\xbc",
        "\xe2\xa0\xb4", "\xe2\xa0\xa6", "\xe2\xa0\xa7", "\xe2\xa0\x87", "\xe2\xa0\x8f"
    };
    const char *spin = spinner[ui->frame % (unsigned)(sizeof(spinner) / sizeof(spinner[0]))];
    const double elapsed_s = (double)(now - ui->started_ns) / 1e9;
    const char *stage = ready ? "Optimizing GPU pipeline (first frame)"
                              : "Compiling GLSL & linking program";
    if (ui->verbose) {
        if (!d->terminal) {
            if (ui->shown) return;
            fprintf(stderr, "Compiling shader: %s...\n", ui->shader);
            fflush(stderr);
            ui->shown = true;
            ui->last_draw_ns = now;
            return;
        }
        struct winsize size;
        if (!ioctl(STDERR_FILENO, TIOCGWINSZ, &size) && size.ws_col && size.ws_row) {
            d->columns = size.ws_col;
            d->rows = size.ws_row;
        }
        char bar[96];
        runtime_demo_compile_bar(bar, sizeof(bar), ui->frame);
        d->row = 0;
        fputs("\033[H", stderr);
        runtime_demo_dashboard_line(d, RUNTIME_STYLE_TITLE,
            "HUB75  /  LIVE RUNTIME                              Ctrl+C to stop");
        RUNTIME_FIELDS(d, RUNTIME_STYLE_WARNING, "{}  |  elapsed {} s",
            runtime_demo_fixed("COMPILING"),
            runtime_demo_fixed("%.1f", elapsed_s));
        runtime_demo_dashboard_line(d, RUNTIME_STYLE_NORMAL, "");
        runtime_demo_dashboard_line(d, RUNTIME_STYLE_TITLE, "  %s  Compiling shader...", spin);
        runtime_demo_dashboard_line(d, RUNTIME_STYLE_ACCENT, "  %s", bar);
        runtime_demo_dashboard_line(d, RUNTIME_STYLE_NORMAL, "");
        RUNTIME_FIELDS(d, RUNTIME_STYLE_MUTED, "Stage:  {}",
            runtime_demo_fixed("%s", stage));
        RUNTIME_FIELDS(d, RUNTIME_STYLE_NORMAL, "Shader: {}",
            runtime_demo_fixed("%.400s", ui->shader));
        RUNTIME_FIELDS(d, RUNTIME_STYLE_MUTED, "Canvas: {}  |  target {} fps  |  {}",
            runtime_demo_fixed("%ux%u", c->width, c->height),
            runtime_demo_fixed("%u", c->fps),
            runtime_demo_fixed("%s", c->offscreen ? "offscreen" : "GPIO"));
        fputs("\033[J", stderr);
        fflush(stderr);
        ui->shown = true;
        ui->last_draw_ns = now;
        ui->frame++;
        return;
    }
    if (!ui->terminal) return;
    if (!force && !ui->shown && (now - ui->started_ns) < ui->inline_delay_ns)
        return;
    unsigned cols = 80;
    struct winsize size;
    if (!ioctl(STDERR_FILENO, TIOCGWINSZ, &size) && size.ws_col)
        cols = size.ws_col;
    char bar[96], clean[256], line[512];
    runtime_demo_compile_bar(bar, sizeof(bar), ui->frame);
    snprintf(clean, sizeof(clean), "%s", ui->shader);
    for (char *p = clean; *p; ++p)
        if ((unsigned char)*p < 32 || (unsigned char)*p == 127) *p = '?';
    snprintf(line, sizeof(line), "%s Compiling shader... %s (%.1fs) %s",
             spin, bar, elapsed_s, clean);
    size_t max_cols = cols > 1 ? (size_t)(cols - 1) : 0;
    size_t bytes = runtime_demo_utf8_clip(line, max_cols);
    if (!ui->cursor_hidden) {
        fputs("\033[?25l", stderr);
        ui->cursor_hidden = true;
    }
    fputs("\r\033[2K", stderr);
    if (ui->color) fputs("\033[0;1;36m", stderr);
    fwrite(line, 1, bytes, stderr);
    if (ui->color) fputs("\033[0m", stderr);
    fflush(stderr);
    ui->shown = true;
    ui->last_draw_ns = now;
    ui->frame++;
}

static void runtime_demo_compile_finish(runtime_demo_compile_ui *ui, runtime_demo_dashboard *d,
                                        h75_runtime *r, bool succeeded) {
    if (!ui->active) return;
    const uint64_t now = runtime_demo_ns();
    const double elapsed_s = (double)(now - ui->started_ns) / 1e9;
    if (!ui->verbose && ui->terminal && ui->shown) {
        fputs("\r\033[2K", stderr);
        if (ui->cursor_hidden) {
            fputs("\033[?25h", stderr);
            ui->cursor_hidden = false;
        }
        fflush(stderr);
    } else if (ui->verbose && succeeded && r) {
        d->previous_ns = now;
        d->previous_cpu = runtime_demo_cpu_ns();
        h75_runtime_stats(r, &d->previous);
        d->cpu_window = (runtime_demo_cpu_window){0};
        if (d->terminal) {
            d->row = 0;
            fputs("\033[H", stderr);
            runtime_demo_dashboard_line(d, RUNTIME_STYLE_TITLE,
                "HUB75  /  LIVE RUNTIME                              Ctrl+C to stop");
            runtime_demo_dashboard_line(d, RUNTIME_STYLE_GOOD,
                "Shader compiled in %.1f s -- collecting first 0.5 s sample...", elapsed_s);
            fputs("\033[J", stderr);
            fflush(stderr);
        }
    }
    ui->active = false;
}

#undef RUNTIME_FIELDS

static int runtime_demo_argument_error(const char *option, const char *value) {
    if (value)
        fprintf(stderr, "runtime: invalid value '%s' for %s; use --help\n", value, option);
    else
        fprintf(stderr, "runtime: missing value for %s; use --help\n", option);
    return 2;
}

static bool runtime_demo_has_shader_ext(const char *path) {
    const char *name = strrchr(path, '/');
    name = name ? name + 1 : path;
    const char *extension = strrchr(name, '.');
    static const char *const shaders[] = {".glsl", ".frag", ".fs"};
    if (!extension)
        return false;
    for (size_t i = 0; i < sizeof(shaders) / sizeof(shaders[0]); ++i)
        if (!strcasecmp(extension, shaders[i]))
            return true;
    return false;
}

static void runtime_demo_print_help(void) {
    puts("HUB75 Runtime Demo - drive LED matrix panels with shaders, video, text, or CPU graphics.\n"
         "\n"
         "Usage:\n"
         "  taskset -c 0-2 example_runtime [OPTIONS]      (Pi 5 GPIO output, default)\n"
         "  example_runtime --offscreen [OPTIONS]         (render offscreen, no GPIO)\n"
         "\n"
         "Display & Topology:\n"
         "      --gpio                  Physical Pi 5 GPIO output (default; requires CPU3 scanner)\n"
         "      --offscreen             Disable GPIO output (safe for testing on any host)\n"
         "  -W, --width N               Total canvas width in pixels (default: 64)\n"
         "  -H, --height N              Total canvas height in pixels (default: 64)\n"
         "      --panel-width N         Single panel width in pixels (default: 64)\n"
         "      --panel-height N        Single panel height in pixels (default: 64)\n"
         "  -p, --ports N               Parallel HUB75 ports, 1..3 (default: height / panel-height)\n"
         "  -c, --chains N              Chained panels per port, 1..16 (default: width / panel-width)\n"
         "  -f, --fps N                 Target content frame rate (default: 60)\n"
         "  -b, --brightness N          LED brightness, 0..254; 0=off, 254=max (default: 200)\n"
         "\n"
         "Media (Shader / Video - requires GPU build):\n"
         "  -i, --file PATH             Play a GLSL shader (.glsl/.frag/.fs) or video (.mp4/.mkv/...)\n"
         "  -l, --loop                  Loop video playback continuously\n"
         "  -s, --speed N               Playback speed multiplier, 0.001..100 (default: 1.0)\n"
         "      --fxaa                  Enable native-resolution FXAA anti-aliasing on shaders\n"
         "      --bloom N               GPU bloom glow strength on shaders, 0..4 (default: 0/off)\n"
         "      --bloom-threshold N     Bloom bright-pass threshold, 0..1 (default: 0.65)\n"
         "\n"
         "Text Overlay (composited on top of background, or black if standalone):\n"
         "  -t, --text TEXT             Message to display; use '-' to read messages from stdin\n"
         "      --font DIR              SDF font directory (default: assets/roboto)\n"
         "      --text-size N           Font height in pixels, 0<N<=256 (default: 16)\n"
         "      --text-color HEX        Fill color as RRGGBB[AA] (default: FFFFFFFF)\n"
         "      --text-position X:Y     Starting X:Y position in pixels (default: 2:2)\n"
         "      --text-speed N          Scroll speed in pixels per second; 0=static (default: 20)\n"
         "\n"
         "Run Control & Help:\n"
         "      --seconds N|forever     Stop after N seconds, or 'forever' (default: forever)\n"
         "  -v, --verbose               Show live runtime stats dashboard on stderr (500 ms)\n"
         "      --doctor                Run read-only environment & Pi 5 readiness check\n"
         "  -h, --help                  Show this quick reference\n"
         "      --help-all              Show all options (BCM tuning, hardware, full text, benchmarks)\n"
         "\n"
         "Examples:\n"
         "  # Play a shader on a 3x3 64px matrix (192x192) with live stats:\n"
         "  taskset -c 0-2 example_runtime -W 192 -H 192 -b 120 -i shaders/cartoon.glsl -v\n"
         "\n"
         "  # Loop a video with scrolling green text overlay:\n"
         "  taskset -c 0-2 example_runtime -W 192 -H 192 -i clip.mp4 -l -t \"Hello HUB75!\" --text-color 00FF80\n"
         "\n"
         "  # Test offscreen without hardware for 5 seconds:\n"
         "  example_runtime --offscreen -W 128 -H 64 -t \"Test\" --seconds 5 -v");
}

static void runtime_demo_print_help_all(void) {
    fputs("HUB75 Runtime Demo - Full Option Reference\n"
          "\n"
          "Usage:\n"
          "  taskset -c 0-2 example_runtime [OPTIONS]      (Pi 5 GPIO output, default)\n"
          "  example_runtime --offscreen [OPTIONS]         (render offscreen, no GPIO)\n"
          "\n"
          "================================================================================\n"
          "DISPLAY & PANEL TOPOLOGY\n"
          "================================================================================\n"
          "      --gpio                  Physical Pi 5 GPIO output (default). The scanner thread\n"
          "                              pins itself to isolated CPU3; launch the process with\n"
          "                              'taskset -c 0-2' so render/mapper threads stay off CPU3.\n"
          "      --offscreen             Render RGBA frames without opening GPIO or scanning.\n"
          "                              Works on any host; BCM/dither/hardware flags are accepted\n"
          "                              and validated but not scanned to pins.\n"
          "  -W, --width N               Total display width in pixels, 1..4096 (default: 64).\n"
          "  -H, --height N              Total display height in pixels, 1..4096 (default: 64).\n"
          "      --panel-width N         Single physical panel width in pixels (default: 64).\n"
          "      --panel-height N        Single physical panel height in pixels (default: 64).\n"
          "  -p, --ports N               Parallel HUB75 output ports, 1..3. When omitted, inferred\n"
          "                              as height / panel-height (height must be divisible).\n"
          "  -c, --chains N              Daisy-chained panels per port, 1..16. When omitted, inferred\n"
          "                              as width / panel-width (width must be divisible).\n"
          "  -f, --fps N                 Target content frame rate in frames/sec (default: 60).\n"
          "                              Independent of physical panel refresh rate (Hz).\n"
          "\n", stdout);
    fputs("================================================================================\n"
          "MEDIA PLAYBACK (GPU BUILD ONLY)\n"
          "================================================================================\n"
          "  -i, --file PATH             Play a shader or local video; type is selected by file\n"
          "                              extension (case-insensitive):\n"
          "                                Shaders: .glsl .frag .fs\n"
          "                                Videos:  .mp4 .m4v .mkv .webm .mov .avi .mpg .mpeg .ts .y4m\n"
          "  -l, --loop                  Repeat video playback at EOF (also resets overlay clock).\n"
          "  -s, --speed N               Time scale for shader/video playback, 0.001..100\n"
          "                              (default: 1.0). Requires --file. Scales text overlay\n"
          "                              animation speed proportionally; independent of --fps.\n"
          "      --preserve-aspect       Fit video with centered black bars instead of stretching\n"
          "                              to fill the display (default: stretch).\n"
          "      --video-shader PATH     Apply a Shadertoy-compatible GLSL post-process shader\n"
          "                              (.glsl/.frag/.fs) to decoded video frames on iChannel0.\n"
          "                              Requires --file with a video. Compatible with --fxaa\n"
          "                              and --bloom.\n"
          "      --fxaa                  Enable native-resolution GPU FXAA anti-aliasing on\n"
          "                              shader output (works with shader --file or --video-shader).\n"
          "      --bloom N               Enable half-resolution GPU bloom glow post-pass on\n"
          "                              shader output with strength N in 0..4 (default: 0/off).\n"
          "                              Compatible with --fxaa and --video-shader.\n"
          "      --bloom-threshold N     Bright-pass extraction threshold for --bloom in 0..1\n"
          "                              (default: 0.65). Lower values bloom more midtones.\n"
          "\n"
          "================================================================================\n"
          "COLOR, BRIGHTNESS & DITHERING\n"
          "================================================================================\n"
          "  -b, --brightness N          Overall LED drive level, 0..254 (default: 200).\n"
          "                              0 = black/off, 254 = maximum drive.\n"
          "  -d, --dither N              Fixed spatial dithering strength, integer 0..10\n"
          "                              (default: 0/off). Perturbs dark tones before LUT lookup\n"
          "                              to smooth low-brightness banding. Works in all output\n"
          "                              modes; GPIO output only.\n"
          "      --color-curve CURVE     Perceptual transfer curve (default: cie):\n"
          "                                cie    Inverse CIE L* perceptual lightness curve\n"
          "                                gamma  Power-law curve using --gamma exponent\n"
          "      --gamma N               Gamma exponent when --color-curve gamma (default: 1.0).\n"
          "      --temporal-dither       Enable temporal quantization dithering across refresh\n"
          "                              cycles (default: off). [equal-slot mode only; GPIO only]\n"
          "\n", stdout);
    fputs("================================================================================\n"
          "HARDWARE SCANNING & WEIGHTED BCM TUNING\n"
          "================================================================================\n"
          "      --output-mode MODE      Bit-modulation & scan order (default: plane-major):\n"
          "                                plane-major  Weighted BCM; scans all row pairs per\n"
          "                                             bitplane before advancing. Best visual\n"
          "                                             uniformity and least banding (recommended).\n"
          "                                row-major    Weighted BCM; scans all bitplanes for a\n"
          "                                             row pair before advancing.\n"
          "                                equal-slot   Legacy fixed-slot BCM using --bit-depth.\n"
          "                              Weighted modes require Pi 5 RIO for physical GPIO output.\n"
          "      --pwm-bits N            PWM color bit depth for weighted BCM, 1..11 (default: 11).\n"
          "                              Lower values raise refresh rate with fewer dark steps.\n"
          "      --pwm-lsb-ns N          Base LSB pulse duration in nanoseconds for weighted BCM\n"
          "                              (default: 130). Higher values brighten/slow scans.\n"
          "      --bit-depth N           Slot count for legacy equal-slot mode, 32..64\n"
          "                              (default: 64). [equal-slot mode only]\n"
          "      --camera-mode           Split and interleave long MSB bitplanes into evenly-\n"
          "                              weighted sub-frames to eliminate rolling-shutter flicker\n"
          "                              and banding when filming panels with a camera\n"
          "                              (default: off). [weighted modes only]\n"
          "      --auto-trim-dark        At low brightness, automatically omit guaranteed-zero\n"
          "                              upper bitplanes and compensate duty cycle to raise panel\n"
          "                              refresh rate while preserving visual brightness\n"
          "                              (default: off). [weighted modes only]\n"
          "      --pio-oe                Use Pi 5 RP1 PIO DMA hardware-timed PIN_OE pulses instead\n"
          "                              of software RIO delays (default: off). Reduces pulse\n"
          "                              jitter; requires /dev/pio0 access (typically 'gpio' group).\n"
          "                              [weighted modes only]\n"
          "      --frame-pause-us N      Optional blanked (OE-high) pause after each complete\n"
          "                              weighted scan cycle, 0..50000 us (default: 0).\n"
          "                              [weighted modes only]\n"
          "      --no-rt                 Disable best-effort SCHED_FIFO real-time priority and\n"
          "                              mlockall() on the weighted GPIO scanner thread.\n"
          "                              Normally runs non-root when CAP_SYS_NICE/CAP_IPC_LOCK\n"
          "                              (or rtprio/memlock ulimits) are granted; otherwise prints\n"
          "                              a notice at startup and continues normally.\n"
          "      --queue-depth N         SPSC frame ring buffer depth (default: 4). Physical\n"
          "                              weighted GPIO requires a power-of-two depth >= 2.\n"
          "\n", stdout);
    fputs("================================================================================\n"
          "TEXT OVERLAY\n"
          "================================================================================\n"
          "Any text option enables the text overlay. Text is composited AFTER the background\n"
          "(shader, video, 3D scene, upload, or CPU lines). With no background selected, the\n"
          "background is solid black (add --lines N to draw CPU lines behind standalone text).\n"
          "\n"
          "  -t, --text TEXT             Message to display (default: \"NATIVE HUB75\" when enabled).\n"
          "                              Pass '-' to stream messages from stdin: blank lines\n"
          "                              delimit records, embedded newlines become spaces, EOF\n"
          "                              commits the last record (max 65535 bytes; non-blocking;\n"
          "                              each new record replaces the active message).\n"
          "      --font DIR              SDF font directory containing metrics.csv + glyph PNGs\n"
          "                              (default: assets/roboto).\n"
          "      --text-size N           Line height in pixels, 0 < N <= 256 (default: 16).\n"
          "      --text-position X:Y     Initial top-left position in pixels (default: 2:2).\n"
          "      --text-y N              Override only the vertical Y position in pixels.\n"
          "      --text-direction X:Y    Scroll direction vector, components -1..1 (default: -1:0,\n"
          "                              scrolling left).\n"
          "      --text-speed N          Scroll speed in pixels per second (default: 20; 0 = static).\n"
          "      --text-color HEX        Fill color as RRGGBB or RRGGBBAA, optional '#' prefix\n"
          "                              (default: FFFFFFFF).\n"
          "      --text-weight N         SDF stroke weight, 0 < N <= 4 (default: 1.0).\n"
          "      --text-tracking N       Extra spacing between glyphs, -256..256 px (default: 0).\n"
          "      --text-outline-color HEX\n"
          "                              Outline color as RRGGBB[AA] (default: 000000FF).\n"
          "      --text-outline-width N  Normalized outline width, 0..1; 0 disables outline\n"
          "                              (default: 0.1).\n"
          "      --text-style SPEC       Compact style tuple 'font:weight:color:outline:width'.\n"
          "                              Empty fields keep current/default values. A bare font\n"
          "                              name (no '/') resolves under assets/.\n"
          "      --text-sine F:A:S       Vertical sine-wave deformation 'freq:amplitude:speed'\n"
          "                              (default: off).\n"
          "      --text-no-wrap          Disable horizontal scroll wraparound (default: wrap on).\n"
          "\n", stdout);
    puts("================================================================================\n"
         "BUILT-IN DEMOS, RUN CONTROL & DIAGNOSTICS\n"
         "================================================================================\n"
         "      --demo MODE             Built-in background when --file is not set (default: lines):\n"
         "                                lines   Animated CPU line stress test (--lines N)\n"
         "                                scene   Rotating 3D cube CPU renderer (--shadows)\n"
         "                                upload  Raw CPU RGBA frame upload benchmark\n"
         "      --lines N               Number of CPU lines in 'lines' demo (default: 512).\n"
         "                              Also adds lines behind standalone text when specified.\n"
         "      --shadows               Enable shadow mapping for '--demo scene'.\n"
         "      --retained              Run CPU/scene/text drawlists on the runtime's internal\n"
         "                              retained playback thread (h75_runtime_play) instead of\n"
         "                              the CLI's manual acquire/draw/submit loop.\n"
         "      --seconds N|forever     Wall-clock run limit in seconds, or 'forever' / '-1'\n"
         "                              (default: forever; stop with Ctrl+C / SIGTERM).\n"
         "  -n, --frames N              Stop after N measured frames (after --warmup).\n"
         "      --warmup N              Warmup frames excluded from JSON benchmark summary\n"
         "                              printed to stdout on exit (default: 50).\n"
         "  -o, --dump-rgba PATH        Write final framebuffer as raw RGBA8 bytes (WxHx4) on exit.\n"
         "      --dump-png PATH         Write final framebuffer as an RGBA PNG image on exit.\n"
         "  -v, --verbose               Live runtime dashboard on stderr (500 ms refresh; honors\n"
         "                              NO_COLOR; uses alternate screen on interactive TTYs).\n"
         "      --doctor                Run a read-only preflight check of build capabilities,\n"
         "                              CPU3 isolation, taskset affinity, /dev/gpiomem0, /dev/pio0,\n"
         "                              and RT/mlock limits, then exit without opening GPIO.\n"
         "  -h, --help                  Show basic help (most common options and examples).\n"
         "      --help-all              Show this full option reference.");
}

static bool runtime_demo_read_text(const char *path, char *buf, size_t size) {
    if (!size) return false;
    buf[0] = '\0';
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    size_t n = fread(buf, 1, size - 1, f);
    fclose(f);
    for (size_t i = 0; i < n; ++i)
        if (buf[i] == '\0') buf[i] = ' ';
    buf[n] = '\0';
    while (n && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' '))
        buf[--n] = '\0';
    return true;
}

static bool runtime_demo_cpulist_has(const char *list, unsigned target) {
    const char *p = list;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',') ++p;
        if (!*p) break;
        char *end = NULL;
        unsigned long a = strtoul(p, &end, 10);
        if (end == p) return false;
        unsigned long b = a;
        if (*end == '-') {
            p = end + 1;
            b = strtoul(p, &end, 10);
            if (end == p) return false;
        }
        if (target >= a && target <= b) return true;
        p = end;
        if (*p && *p != ',' && *p != ' ' && *p != '\t') return false;
    }
    return false;
}

static uint64_t runtime_demo_cap_eff(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    uint64_t caps = 0;
    while (fgets(line, sizeof(line), f)) {
        if (!strncmp(line, "CapEff:", 7)) {
            caps = strtoull(line + 7, NULL, 16);
            break;
        }
    }
    fclose(f);
    return caps;
}

static int runtime_demo_doctor(void) {
    uint32_t caps = hub75_runtime_capabilities();
    const char *build = hub75_runtime_build();
    puts("HUB75 Runtime Doctor (read-only preflight check)\n");
    printf("[OK]   Runtime: ABI %u, build '%s'\n", hub75_runtime_abi(), build ? build : "unknown");
    printf("       Capabilities: cpu=%s shader=%s video=%s png=%s jpeg=%s gpio=%s neon=%s\n",
           (caps & HUB75_CAP_CPU) ? "yes" : "no",
           (caps & HUB75_CAP_SHADER) ? "yes" : "no",
           (caps & HUB75_CAP_VIDEO) ? "yes" : "no",
           (caps & HUB75_CAP_PNG) ? "yes" : "no",
           (caps & HUB75_CAP_JPEG) ? "yes" : "no",
           (caps & HUB75_CAP_GPIO) ? "yes" : "no",
           (caps & HUB75_CAP_NEON) ? "yes" : "no");

    char model[256] = {0};
    struct utsname uts = {0};
    uname(&uts);
    bool have_model = runtime_demo_read_text("/proc/device-tree/model", model, sizeof(model));
    bool is_pi5 = have_model && strstr(model, "Raspberry Pi 5") != NULL;
    if (have_model)
        printf("%s Platform: %s (%s)\n", is_pi5 ? "[OK]  " : "[INFO]", model, uts.machine);
    else
        printf("[INFO] Platform: %s %s (not a Raspberry Pi 5; use --offscreen)\n",
               uts.sysname, uts.machine);

    char isolated[128] = {0};
    bool cpu3_isolated = runtime_demo_read_text("/sys/devices/system/cpu/isolated",
                                                isolated, sizeof(isolated)) &&
                         runtime_demo_cpulist_has(isolated, 3);
    if (cpu3_isolated)
        printf("[OK]   CPU3 isolation: isolated CPUs = '%s'\n", isolated);
    else if (is_pi5)
        printf("[WARN] CPU3 isolation: CPU 3 is not isolated (isolated='%s').\n"
               "       Fix: sudo python3 configure-system.py --dry-run  (then without --dry-run & reboot)\n",
               isolated[0] ? isolated : "none");
    else
        printf("[INFO] CPU3 isolation: not active (isolated='%s'; only required for Pi 5 GPIO)\n",
               isolated[0] ? isolated : "none");

    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        long ncpus = sysconf(_SC_NPROCESSORS_CONF);
        char cpulist[128] = {0};
        size_t pos = 0;
        for (size_t cpu = 0; cpu < (size_t)CPU_SETSIZE && cpu < 64; ++cpu) {
            if (CPU_ISSET(cpu, &mask)) {
                int w = snprintf(cpulist + pos, sizeof(cpulist) - pos, "%s%zu",
                                 pos ? "," : "", cpu);
                if (w > 0 && (size_t)w < sizeof(cpulist) - pos) pos += (size_t)w;
            }
        }
        bool has_cpu3 = CPU_ISSET(3, &mask);
        if (!has_cpu3 && ncpus >= 4)
            printf("[OK]   Process affinity: CPUs {%s} (CPU 3 kept free for scanner)\n", cpulist);
        else if (is_pi5 && has_cpu3)
            printf("[WARN] Process affinity: CPUs {%s} includes CPU 3.\n"
                   "       Fix: launch physical GPIO runs with 'taskset -c 0-2 ./build/release/example_runtime ...'\n",
                   cpulist);
        else
            printf("[INFO] Process affinity: CPUs {%s} (for Pi 5 GPIO, launch with 'taskset -c 0-2')\n",
                   cpulist);
    }

    const char *devs[] = {"/dev/gpiomem0", "/dev/pio0"};
    const char *roles[] = {"Pi 5 RIO GPIO", "Pi 5 RP1 PIO (--pio-oe, optional)"};
    for (size_t i = 0; i < 2; ++i) {
        struct stat st;
        if (stat(devs[i], &st) != 0) {
            printf("[%s] Device %s (%s): not present\n",
                   (i == 0 && is_pi5) ? "WARN" : "INFO", devs[i], roles[i]);
        } else if (access(devs[i], R_OK | W_OK) == 0) {
            printf("[OK]   Device %s (%s): readable & writable\n", devs[i], roles[i]);
        } else {
            printf("[WARN] Device %s (%s): permission denied.\n"
                   "       Fix: sudo usermod -aG gpio $USER  (then log out and back in)\n",
                   devs[i], roles[i]);
        }
    }

    struct rlimit rt_lim = {0}, ml_lim = {0};
    getrlimit(RLIMIT_RTPRIO, &rt_lim);
    getrlimit(RLIMIT_MEMLOCK, &ml_lim);
    uint64_t cap_eff = runtime_demo_cap_eff();
    bool can_rt = (cap_eff & (UINT64_C(1) << 23)) != 0 || rt_lim.rlim_cur > 0;
    bool can_mlock = (cap_eff & (UINT64_C(1) << 14)) != 0 ||
                     ml_lim.rlim_cur == RLIM_INFINITY || ml_lim.rlim_cur >= 64u * 1024u * 1024u;
    if (can_rt && can_mlock)
        puts("[OK]   Real-time scanner: SCHED_FIFO and mlockall available non-root");
    else
        printf("[INFO] Real-time scanner: SCHED_FIFO=%s mlock=%s (best-effort; output still works).\n"
               "       Optional: grant CAP_SYS_NICE/CAP_IPC_LOCK or raise rtprio/memlock ulimits.\n",
               can_rt ? "yes" : "no", can_mlock ? "yes" : "no");

    puts("\nNext steps:\n"
         "  Offscreen test: ./build/release/example_runtime --offscreen -W 128 -H 64 -t \"Hello\" --seconds 3 -v\n"
         "  Pi 5 GPIO run:  taskset -c 0-2 ./build/release/example_runtime -W 192 -H 192 -i shaders/cartoon.glsl -v");
    return 0;
}

/* Inspect only the final path component, not dots in parent directories. */
static int runtime_demo_file_type(const char *path, bool *video) {
    const char *name = strrchr(path, '/');
    name = name ? name + 1 : path;
    const char *extension = strrchr(name, '.');
    static const char *const shaders[] = {".glsl", ".frag", ".fs"};
    static const char *const videos[] = {
        ".mp4", ".m4v", ".mkv", ".webm", ".mov", ".avi", ".mpg", ".mpeg", ".ts", ".y4m"
    };
    if (extension) {
        for (size_t i = 0; i < sizeof(shaders) / sizeof(shaders[0]); ++i)
            if (!strcasecmp(extension, shaders[i])) {
                *video = false;
                return 0;
            }
        for (size_t i = 0; i < sizeof(videos) / sizeof(videos[0]); ++i)
            if (!strcasecmp(extension, videos[i])) {
                *video = true;
                return 0;
            }
    }
    fprintf(stderr, "runtime: unsupported file type for --file '%s'; expected shader "
                    "(.glsl, .frag, .fs) or video "
                    "(.mp4, .m4v, .mkv, .webm, .mov, .avi, .mpg, .mpeg, .ts, .y4m)\n", path);
    return 2;
}

static int hub75_runtime_demo(int argc, char **argv) {
    h75_config c;
    h75_config_default(&c);
    c.offscreen = false;
    c.color_curve = H75_COLOR_CIE;
    c.output_mode = H75_OUTPUT_WEIGHTED_BCM_PLANE_MAJOR;
    unsigned frames = 0, lines = 512, warmup = 50;
    int64_t seconds = -1;
    float speed = 1.f, shader_bloom = 0.f, bloom_threshold = 0.65f;
    bool ports_set = false, chains_set = false, verbose = false, speed_set = false,
         lines_set = false, demo_set = false, bloom_set = false, bloom_threshold_set = false;
    const char *dump = NULL, *dump_png = NULL, *media = NULL, *video_shader = NULL;
    runtime_text_options text_options = runtime_text_defaults();
    bool video = false, loop = false, retained = false, upload = false, scene = false,
         shadows = false, shader_fxaa = false;
    for (int i = 1; i < argc; i++) {
        int text_arg = runtime_text_argument(&text_options, argc, argv, &i);
        if (text_arg < 0) return 2;
        if (text_arg) continue;
        const char *raw = argv[i];
        char opt_buf[64];
        const char *option = raw;
        const char *inline_val = NULL;
        if (!strncmp(raw, "--", 2)) {
            const char *eq = strchr(raw, '=');
            if (eq) {
                size_t len = (size_t)(eq - raw);
                if (len < sizeof(opt_buf)) {
                    memcpy(opt_buf, raw, len);
                    opt_buf[len] = '\0';
                    option = opt_buf;
                    inline_val = eq + 1;
                }
            }
        }
        bool is_bool = false;
        if (!strcmp(option, "-h") || !strcmp(option, "--help")) {
            if (inline_val) return runtime_demo_argument_error(option, inline_val);
            runtime_demo_print_help();
            return 0;
        }
        if (!strcmp(option, "--help-all")) {
            if (inline_val) return runtime_demo_argument_error(option, inline_val);
            runtime_demo_print_help_all();
            return 0;
        }
        if (!strcmp(option, "--doctor")) {
            if (inline_val) return runtime_demo_argument_error(option, inline_val);
            return runtime_demo_doctor();
        }
        if (!strcmp(option, "--verbose") || !strcmp(option, "-v")) {
            verbose = true; is_bool = true;
        } else if (!strcmp(option, "--gpio")) {
            c.offscreen = false; is_bool = true;
        } else if (!strcmp(option, "--offscreen")) {
            c.offscreen = true; is_bool = true;
        } else if (!strcmp(option, "--no-rt")) {
            c.rt_sched = false; is_bool = true;
        } else if (!strcmp(option, "--pio-oe")) {
            c.pio_oe = true; is_bool = true;
        } else if (!strcmp(option, "--camera-mode")) {
            c.video_record = true; is_bool = true;
        } else if (!strcmp(option, "--auto-trim-dark")) {
            c.auto_trim_dark = true; is_bool = true;
        } else if (!strcmp(option, "--temporal-dither")) {
            c.quant_dither = true; is_bool = true;
        } else if (!strcmp(option, "--retained")) {
            retained = true; is_bool = true;
        } else if (!strcmp(option, "--loop") || !strcmp(option, "-l")) {
            loop = true; is_bool = true;
        } else if (!strcmp(option, "--fxaa")) {
            shader_fxaa = true; is_bool = true;
        } else if (!strcmp(option, "--preserve-aspect")) {
            c.video_preserve_aspect = true; is_bool = true;
        } else if (!strcmp(option, "--shadows")) {
            shadows = true; is_bool = true;
        }
        if (is_bool) {
            if (inline_val) {
                fprintf(stderr, "runtime: %s does not take a value; use --help\n", option);
                return 2;
            }
            continue;
        }
        enum {
            OPT_NONE, OPT_FILE, OPT_VIDEO_SHADER, OPT_DUMP, OPT_DUMP_PNG, OPT_DEMO, OPT_OUTPUT_MODE,
            OPT_COLOR_CURVE, OPT_SPEED, OPT_BLOOM, OPT_BLOOM_THRESHOLD, OPT_GAMMA, OPT_SECONDS,
            OPT_WIDTH, OPT_HEIGHT, OPT_PORTS, OPT_CHAINS, OPT_PANEL_WIDTH, OPT_PANEL_HEIGHT,
            OPT_FPS, OPT_BRIGHTNESS, OPT_DITHER, OPT_BIT_DEPTH, OPT_PWM_BITS, OPT_PWM_LSB_NS,
            OPT_FRAME_PAUSE_US, OPT_QUEUE_DEPTH, OPT_FRAMES, OPT_WARMUP, OPT_LINES
        } kind = OPT_NONE;
        if (!strcmp(option, "--file") || !strcmp(option, "-i")) kind = OPT_FILE;
        else if (!strcmp(option, "--video-shader")) kind = OPT_VIDEO_SHADER;
        else if (!strcmp(option, "--dump-rgba") || !strcmp(option, "-o")) kind = OPT_DUMP;
        else if (!strcmp(option, "--dump-png")) kind = OPT_DUMP_PNG;
        else if (!strcmp(option, "--demo")) kind = OPT_DEMO;
        else if (!strcmp(option, "--output-mode")) kind = OPT_OUTPUT_MODE;
        else if (!strcmp(option, "--color-curve")) kind = OPT_COLOR_CURVE;
        else if (!strcmp(option, "--speed") || !strcmp(option, "-s")) kind = OPT_SPEED;
        else if (!strcmp(option, "--bloom")) kind = OPT_BLOOM;
        else if (!strcmp(option, "--bloom-threshold")) kind = OPT_BLOOM_THRESHOLD;
        else if (!strcmp(option, "--gamma")) kind = OPT_GAMMA;
        else if (!strcmp(option, "--seconds")) kind = OPT_SECONDS;
        else if (!strcmp(option, "--width") || !strcmp(option, "-W")) kind = OPT_WIDTH;
        else if (!strcmp(option, "--height") || !strcmp(option, "-H")) kind = OPT_HEIGHT;
        else if (!strcmp(option, "--ports") || !strcmp(option, "-p")) kind = OPT_PORTS;
        else if (!strcmp(option, "--chains") || !strcmp(option, "-c")) kind = OPT_CHAINS;
        else if (!strcmp(option, "--panel-width")) kind = OPT_PANEL_WIDTH;
        else if (!strcmp(option, "--panel-height")) kind = OPT_PANEL_HEIGHT;
        else if (!strcmp(option, "--fps") || !strcmp(option, "-f")) kind = OPT_FPS;
        else if (!strcmp(option, "--brightness") || !strcmp(option, "-b")) kind = OPT_BRIGHTNESS;
        else if (!strcmp(option, "--dither") || !strcmp(option, "-d")) kind = OPT_DITHER;
        else if (!strcmp(option, "--bit-depth")) kind = OPT_BIT_DEPTH;
        else if (!strcmp(option, "--pwm-bits")) kind = OPT_PWM_BITS;
        else if (!strcmp(option, "--pwm-lsb-ns")) kind = OPT_PWM_LSB_NS;
        else if (!strcmp(option, "--frame-pause-us")) kind = OPT_FRAME_PAUSE_US;
        else if (!strcmp(option, "--queue-depth")) kind = OPT_QUEUE_DEPTH;
        else if (!strcmp(option, "--frames") || !strcmp(option, "-n")) kind = OPT_FRAMES;
        else if (!strcmp(option, "--warmup")) kind = OPT_WARMUP;
        else if (!strcmp(option, "--lines")) kind = OPT_LINES;
        else {
            fprintf(stderr, "runtime: unknown option '%s'; use --help\n", raw);
            return 2;
        }
        const char *arg = inline_val;
        if (!arg) {
            if (++i >= argc)
                return runtime_demo_argument_error(option, NULL);
            arg = argv[i];
            if ((kind == OPT_FILE || kind == OPT_VIDEO_SHADER) && !strncmp(arg, "--", 2))
                return runtime_demo_argument_error(option, NULL);
        }
        if (kind == OPT_FILE) {
            media = arg;
            if (runtime_demo_file_type(media, &video))
                return 2;
            continue;
        }
        if (kind == OPT_VIDEO_SHADER) {
            if (!arg[0])
                return runtime_demo_argument_error(option, NULL);
            if (!runtime_demo_has_shader_ext(arg)) {
                fprintf(stderr, "runtime: --video-shader requires a GLSL shader "
                                "(.glsl, .frag, .fs), got '%s'\n", arg);
                return 2;
            }
            video_shader = arg;
            continue;
        }
        if (kind == OPT_DUMP) {
            if (!arg[0])
                return runtime_demo_argument_error(option, NULL);
            dump = arg;
            continue;
        }
        if (kind == OPT_DUMP_PNG) {
            if (!arg[0])
                return runtime_demo_argument_error(option, NULL);
            dump_png = arg;
            continue;
        }
        if (kind == OPT_DEMO) {
            if (!strcmp(arg, "lines")) { scene = false; upload = false; }
            else if (!strcmp(arg, "scene")) { scene = true; upload = false; }
            else if (!strcmp(arg, "upload")) { scene = false; upload = true; }
            else return runtime_demo_argument_error(option, arg);
            demo_set = true;
            continue;
        }
        if (kind == OPT_OUTPUT_MODE) {
            if (!strcmp(arg, "plane-major"))
                c.output_mode = H75_OUTPUT_WEIGHTED_BCM_PLANE_MAJOR;
            else if (!strcmp(arg, "row-major"))
                c.output_mode = H75_OUTPUT_WEIGHTED_BCM;
            else if (!strcmp(arg, "equal-slot"))
                c.output_mode = H75_OUTPUT_EQUAL_SLOT;
            else return runtime_demo_argument_error(option, arg);
            continue;
        }
        if (kind == OPT_COLOR_CURVE) {
            if (!strcmp(arg, "cie")) c.color_curve = H75_COLOR_CIE;
            else if (!strcmp(arg, "gamma")) c.color_curve = H75_COLOR_GAMMA;
            else return runtime_demo_argument_error(option, arg);
            continue;
        }
        errno = 0;
        char *end = NULL;
        if (kind == OPT_SPEED) {
            speed = strtof(arg, &end);
            /* The CLI is built with -ffast-math: use bits, not isfinite(),
             * to reject NaN/Inf reliably before any output/GPIO is started. */
            uint32_t bits;
            memcpy(&bits, &speed, sizeof(bits));
            if (errno || end == arg || *end || (bits & 0x7f800000u) == 0x7f800000u ||
                speed < .001f || speed > 100.f) {
                fprintf(stderr, "runtime: %s must be finite and in 0.001..100 (got '%s')\n",
                        option, arg);
                return 2;
            }
            speed_set = true;
            continue;
        }
        if (kind == OPT_BLOOM) {
            shader_bloom = strtof(arg, &end);
            uint32_t bits;
            memcpy(&bits, &shader_bloom, sizeof(bits));
            if (errno || end == arg || *end || (bits & 0x7f800000u) == 0x7f800000u ||
                shader_bloom < 0.f || shader_bloom > 4.f) {
                fprintf(stderr, "runtime: %s must be finite and in 0..4 (got '%s')\n",
                        option, arg);
                return 2;
            }
            bloom_set = true;
            continue;
        }
        if (kind == OPT_BLOOM_THRESHOLD) {
            bloom_threshold = strtof(arg, &end);
            uint32_t bits;
            memcpy(&bits, &bloom_threshold, sizeof(bits));
            if (errno || end == arg || *end || (bits & 0x7f800000u) == 0x7f800000u ||
                bloom_threshold < 0.f || bloom_threshold > 1.f) {
                fprintf(stderr, "runtime: %s must be finite and in 0..1 (got '%s')\n",
                        option, arg);
                return 2;
            }
            bloom_threshold_set = true;
            continue;
        }
        if (kind == OPT_GAMMA) {
            c.gamma = strtof(arg, &end);
            uint32_t bits;
            memcpy(&bits, &c.gamma, sizeof(bits));
            if (errno || end == arg || *end || (bits & 0x7f800000u) == 0x7f800000u)
                return runtime_demo_argument_error(option, arg);
            continue;
        }
        if (kind == OPT_SECONDS) {
            if (!strcmp(arg, "forever") || !strcmp(arg, "-1")) {
                seconds = -1;
                continue;
            }
            seconds = strtoll(arg, &end, 10);
            if (errno || end == arg || *end || seconds <= 0 || seconds > 1000000)
                return runtime_demo_argument_error(option, arg);
            continue;
        }
        unsigned long value = strtoul(arg, &end, 10);
        if (errno || !end || end == arg || *end || value > UINT32_MAX || arg[0] == '-')
            return runtime_demo_argument_error(option, arg);
        if (kind != OPT_PWM_LSB_NS && value > 1000000)
            return runtime_demo_argument_error(option, arg);
        switch (kind) {
        case OPT_WIDTH: c.width = (uint32_t)value; break;
        case OPT_HEIGHT: c.height = (uint32_t)value; break;
        case OPT_PORTS: c.ports = (uint32_t)value; ports_set = true; break;
        case OPT_CHAINS: c.chains = (uint32_t)value; chains_set = true; break;
        case OPT_PANEL_WIDTH: c.panel_width = (uint32_t)value; break;
        case OPT_PANEL_HEIGHT: c.panel_height = (uint32_t)value; break;
        case OPT_FPS: c.fps = (uint32_t)value; break;
        case OPT_BRIGHTNESS:
            if (value > 254) {
                fprintf(stderr, "runtime: %s must be in 0..254 (got '%s')\n", option, arg);
                return 2;
            }
            c.brightness = (uint32_t)value;
            break;
        case OPT_DITHER:
            if (value > 10) {
                fprintf(stderr, "runtime: %s must be an integer in 0..10 (got '%s')\n", option, arg);
                return 2;
            }
            c.dither = (float)value;
            break;
        case OPT_BIT_DEPTH: c.bit_depth = (uint32_t)value; break;
        case OPT_PWM_BITS: c.pwm_bits = (uint32_t)value; break;
        case OPT_PWM_LSB_NS: c.pwm_lsb_ns = (uint32_t)value; break;
        case OPT_FRAME_PAUSE_US:
            if (value > 50000) {
                fprintf(stderr, "runtime: --frame-pause-us must be in 0..50000 (got '%s')\n", arg);
                return 2;
            }
            c.frame_pause_us = (uint32_t)value;
            break;
        case OPT_QUEUE_DEPTH: c.queue_depth = (uint32_t)value; break;
        case OPT_FRAMES:
            if (!value) return runtime_demo_argument_error(option, arg);
            frames = (unsigned)value;
            break;
        case OPT_WARMUP: warmup = (unsigned)value; break;
        case OPT_LINES: lines = (unsigned)value; lines_set = true; break;
        default: break;
        }
    }
    if (c.output_mode != H75_OUTPUT_EQUAL_SLOT && c.quant_dither) {
        fprintf(stderr, "runtime: --temporal-dither requires --output-mode equal-slot; "
                        "weighted modes support spatial dithering (-d/--dither) only\n");
        return 2;
    }
    if (c.pio_oe && !h75_output_is_weighted(c.output_mode)) {
        fprintf(stderr, "runtime: --pio-oe requires a weighted output mode "
                        "(plane-major or row-major)\n");
        return 2;
    }
    if (c.video_record && !h75_output_is_weighted(c.output_mode)) {
        fprintf(stderr, "runtime: --camera-mode requires a weighted output mode "
                        "(plane-major or row-major)\n");
        return 2;
    }
    if (c.auto_trim_dark && !h75_output_is_weighted(c.output_mode)) {
        fprintf(stderr, "runtime: --auto-trim-dark requires a weighted output mode "
                        "(plane-major or row-major)\n");
        return 2;
    }
    if (speed_set && !media) {
        fprintf(stderr, "runtime: --speed requires --file\n");
        return 2;
    }
    if (video_shader && (!media || !video)) {
        fprintf(stderr, "runtime: --video-shader requires --file with a video\n");
        return 2;
    }
    if (shader_fxaa && (!media || (video && !video_shader))) {
        fprintf(stderr, "runtime: --fxaa requires --file with a GLSL shader (or --video-shader)\n");
        return 2;
    }
    if (bloom_set && (!media || (video && !video_shader))) {
        fprintf(stderr, "runtime: --bloom requires --file with a GLSL shader (or --video-shader)\n");
        return 2;
    }
    if (bloom_threshold_set && shader_bloom <= 0.f) {
        fprintf(stderr, "runtime: --bloom-threshold requires --bloom > 0\n");
        return 2;
    }
    if (demo_set && media) {
        fprintf(stderr, "runtime: --demo cannot be combined with --file\n");
        return 2;
    }
    if (upload && retained) {
        fprintf(stderr, "runtime: --demo upload cannot be combined with --retained\n");
        return 2;
    }
    if (shadows && !scene) {
        fprintf(stderr, "runtime: --shadows requires --demo scene\n");
        return 2;
    }
    if ((!chains_set && (!c.panel_width || !c.width || c.width % c.panel_width)) ||
        (!ports_set && (!c.panel_height || !c.height || c.height % c.panel_height))) {
        fprintf(stderr, "runtime: dimensions must be multiples of panel size to infer chains/ports\n");
        return 2;
    }
    if (!chains_set) c.chains = c.width / c.panel_width;
    if (!ports_set) c.ports = c.height / c.panel_height;
    h75_error e = {0};
    h75_runtime *r = NULL;
    h75_resource *list = NULL, *overlay = NULL, *font_resource = NULL,
                 *text_resource = NULL, *owned[5] = {0};
    runtime_text_input text_input = {.line_empty = true};
    uint8_t *pixels = NULL;
    uint64_t *samples = NULL;
    unsigned measured = 0;
    runtime_demo_dashboard dashboard = {0};
    runtime_demo_compile_ui compile_ui = {0};
    const char *source = media ? media : scene ? "CPU scene" : upload ? "RGBA upload" :
                         text_options.enabled && !lines_set && !demo_set ? text_options.font : "CPU drawlist";
    h75_status s = h75_runtime_create(&c, &r, &e);
    if (s)
        goto done;
    s = h75_runtime_start(r, &e);
    if (s)
        goto done;
    list = h75_resource_new(H75_DRAWLIST, &e);
    if (!list) {
        s = e.code;
        goto done;
    }
    h75_command cmd = {.op = H75_CLEAR, .color = {0, 0, 0, 255}};
    s = h75_drawlist_append(list, &cmd, &e);
    if (s)
        goto done;
    if (scene) {
        owned[0] = h75_mesh_primitive("cube", 0, 0, 1, true, &e);
        owned[1] = h75_resource_new(H75_TRANSFORM, &e);
        owned[2] = h75_resource_new(H75_SCENE, &e);
        owned[3] = h75_resource_new(H75_CAMERA, &e);
        for (unsigned i = 0; i < 4; i++)
            if (!owned[i]) {
                s = H75_MEMORY;
                goto done;
            }
        float color[] = {255, 120, 30}, aspect = (float)c.width / (float)c.height;
        s = h75_resource_set(owned[0], "color", color, 3, &e);
        if (s)
            goto done;
        s = h75_resource_set(owned[3], "aspect", &aspect, 1, &e);
        if (s)
            goto done;
        uint16_t id;
        s = h75_scene_add(owned[2], owned[0], owned[1], retained ? (vec3){.3f, .7f, 0} : (vec3){0},
                          &id, &e);
        if (s)
            goto done;
        s = h75_scene_light(owned[2], (vec3){-1, -1, -1}, (RGBF){1, 1, 1}, 1, shadows, &id, &e);
        if (s)
            goto done;
        cmd = (h75_command){.op = H75_RENDER_SCENE, .a = owned[2], .b = owned[3]};
        s = h75_drawlist_append(list, &cmd, &e);
        if (s)
            goto done;
    } else if (upload) {
        size_t bytes = (size_t)c.width * c.height * 4;
        pixels = malloc(bytes);
        if (!pixels) {
            s = H75_MEMORY;
            goto done;
        }
        for (size_t i = 0; i < bytes / 4; i++) {
            pixels[4 * i] = (uint8_t)(i * 17);
            pixels[4 * i + 1] = (uint8_t)(i * 31);
            pixels[4 * i + 2] = (uint8_t)(i * 47);
            pixels[4 * i + 3] = 255;
        }
    } else if (!media && (!text_options.enabled || lines_set || demo_set))
        for (unsigned i = 0; i < lines; i++) {
            cmd = (h75_command){
                .op = H75_LINE,
                .color = {(uint8_t)(i * 17u), (uint8_t)(i * 31u), (uint8_t)(i * 47u), 255},
                .p = {(float)(i % c.width), (float)((i * 3u) % c.height),
                      (float)((i * 7u) % c.width), (float)((i * 11u) % c.height)}};
            s = h75_drawlist_append(list, &cmd, &e);
            if (s)
                goto done;
        }
    if (text_options.enabled) {
        font_resource = h75_font_load(text_options.font, text_options.size, &e);
        if (!font_resource) {
            s = e.code;
            goto done;
        }
        text_resource = h75_text_new(font_resource, text_options.message, &e);
        if (!text_resource) {
            s = e.code;
            goto done;
        }
        s = runtime_text_configure(text_resource, &text_options, &e);
        if (s) goto done;
        overlay = h75_resource_new(H75_DRAWLIST, &e);
        if (!overlay) {
            s = e.code;
            goto done;
        }
        /* No CLEAR here: this list must preserve the already rendered frame. */
        cmd = (h75_command){.op = H75_RENDER_TEXT, .a = text_resource};
        s = h75_drawlist_append(overlay, &cmd, &e);
        if (s) goto done;
        /* Retained CPU playback executes one list: append text after its background. */
        if (retained && !media) {
            s = h75_drawlist_append(list, &cmd, &e);
            if (s) goto done;
        }
    }
    /* Bound latency storage even during an indefinite run. */
    unsigned sample_capacity = frames ? frames : 65536;
    samples = calloc(sample_capacity, sizeof(*samples));
    if (!samples) {
        s = H75_MEMORY;
        goto done;
    }
    runtime_demo_stop = 0;
    struct sigaction old_int, old_term, action = {0};
    action.sa_handler = runtime_demo_signal;
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, &old_int);
    sigaction(SIGTERM, &action, &old_term);
    uint64_t start = runtime_demo_ns(), cpu_start = runtime_demo_cpu_ns();
    uint64_t deadline = seconds < 0 ? UINT64_MAX : start + (uint64_t)seconds * 1000000000u;
    h75_stats before = {0}, after = {0};
    const char *shader_path = video_shader ? video_shader : (media && !video ? media : NULL);
    runtime_demo_dashboard_begin(&dashboard, verbose, r);
    if (media || retained) {
        runtime_demo_compile_begin(&compile_ui, &dashboard, shader_path);
        if (compile_ui.active && verbose)
            runtime_demo_compile_tick(&compile_ui, &dashboard, &c, false, true);
        if (video_shader)
            s = h75_runtime_play_video_shader_ex(r, media, video_shader, loop, speed, shader_fxaa,
                                                 shader_bloom, bloom_threshold, overlay, &e);
        else if (shader_fxaa || shader_bloom > 0.f)
            s = h75_runtime_play_shader_ex(r, media, speed, shader_fxaa, shader_bloom,
                                           bloom_threshold, overlay, &e);
        else if (media)
            s = h75_runtime_play_file(r, media, video, loop, speed, overlay, &e);
        else
            s = h75_runtime_play(r, list, &e);
        if (!s) {
            if (compile_ui.active) {
                uint64_t ready_deadline = runtime_demo_ns() +
                    (uint64_t)RUNTIME_DEMO_COMPILE_TIMEOUT_MS * UINT64_C(1000000);
                for (;;) {
                    runtime_demo_compile_tick(&compile_ui, &dashboard, &c, false, false);
                    s = h75_runtime_content_ready(r, 40, &e);
                    if (s != H75_TIMEOUT)
                        break;
                    uint64_t now = runtime_demo_ns();
                    if (runtime_demo_stop || now >= deadline) {
                        s = H75_OK;
                        break;
                    }
                    if (now >= ready_deadline)
                        break;
                }
            } else {
                s = h75_runtime_content_ready(r, 10000, &e);
            }
        }
        bool warmed = warmup == 0;
        if (warmed) {
            h75_runtime_stats(r, &before);
            start = runtime_demo_ns();
            cpu_start = runtime_demo_cpu_ns();
        }
        while (!s && !runtime_demo_stop && runtime_demo_ns() < deadline) {
            if (text_options.stdin_text) {
                s = runtime_text_poll(&text_input, text_resource, &e);
                if (s) break;
            }
            h75_stats stats;
            h75_runtime_stats(r, &stats);
            if (compile_ui.active) {
                if (stats.submitted > 0 || stats.consumed > 0) {
                    runtime_demo_compile_finish(&compile_ui, &dashboard, r, true);
                } else {
                    runtime_demo_compile_tick(&compile_ui, &dashboard, &c, stats.ready, false);
                }
            } else {
                runtime_demo_dashboard_update(&dashboard, r, &c, source, speed, false);
            }
            if (!warmed && stats.consumed >= warmup) {
                before = stats;
                start = runtime_demo_ns();
                cpu_start = runtime_demo_cpu_ns();
                warmed = true;
            }
            if ((frames && warmed && stats.consumed >= before.consumed + frames) || !stats.playing)
                break;
            struct timespec delay = {0, 1000000};
            nanosleep(&delay, NULL);
        }
        if (!s)
            s = h75_runtime_stop_content(r, 5000, &e);
    } else
        for (uint64_t i = 0; (!frames || i < (uint64_t)frames + warmup) &&
                             !runtime_demo_stop && runtime_demo_ns() < deadline; i++) {
            if (text_options.stdin_text) {
                s = runtime_text_poll(&text_input, text_resource, &e);
                if (s) break;
            }
            runtime_demo_dashboard_update(&dashboard, r, &c, source, speed, false);
            if (i == warmup) {
                s = h75_runtime_flush(r, 5000, &e);
                if (s)
                    break;
                h75_runtime_stats(r, &before);
                start = runtime_demo_ns();
                cpu_start = runtime_demo_cpu_ns();
            }
            uint64_t begin = runtime_demo_ns();
            s = h75_frame_acquire(r, 1000, &e);
            if (s)
                break;
            s = upload ? h75_frame_upload(r, pixels, (size_t)c.width * c.height * 4, c.width * 4, 4,
                                          &e)
                       : h75_frame_draw(r, list, (float)i / (float)c.fps, &e);
            if (!s && overlay)
                s = h75_frame_draw(r, overlay, (float)i / (float)c.fps, &e);
            if (s) {
                h75_frame_cancel(r, NULL);
                break;
            }
            s = h75_frame_submit(r, &e);
            if (s)
                break;
            if (i >= warmup && measured < sample_capacity)
                samples[measured++] = runtime_demo_ns() - begin;
        }
    if (!s)
        s = h75_runtime_flush(r, 5000, &e);
    uint64_t elapsed = runtime_demo_ns() - start, cpu_elapsed = runtime_demo_cpu_ns() - cpu_start;
    h75_runtime_stats(r, &after);
    if (!compile_ui.active)
        runtime_demo_dashboard_update(&dashboard, r, &c, source, speed, true);
    runtime_demo_compile_finish(&compile_ui, &dashboard, r, false);
    runtime_demo_dashboard_end(&dashboard);
    sigaction(SIGINT, &old_int, NULL);
    sigaction(SIGTERM, &old_term, NULL);
    if (!s && (dump || dump_png)) {
        size_t bytes = (size_t)c.width * c.height * 4;
        void *rgba = malloc(bytes);
        if (!rgba)
            s = H75_MEMORY;
        else {
            s = h75_runtime_read(r, rgba, bytes, &e);
            if (!s && dump) {
                FILE *file = fopen(dump, "wb");
                if (!file)
                    s = H75_IO;
                else {
                    if (fwrite(rgba, 1, bytes, file) != bytes)
                        s = H75_IO;
                    if (fclose(file))
                        s = H75_IO;
                }
            }
            if (!s && dump_png) {
                if (!(hub75_runtime_capabilities() & HUB75_CAP_PNG)) {
                    snprintf(e.message, sizeof(e.message), "PNG support not built in");
                    s = H75_UNSUPPORTED;
                } else if (png_write_rgba8(dump_png, (const uint8_t *)rgba,
                                           (int)c.width, (int)c.height, (int)c.width * 4) != 0) {
                    snprintf(e.message, sizeof(e.message), "failed to write PNG '%s'", dump_png);
                    s = H75_IO;
                }
            }
            free(rgba);
        }
    }
    uint64_t shutdown_start = runtime_demo_ns();
    if (!s)
        s = h75_runtime_close(r, 5000, &e);
    uint64_t shutdown_ns = runtime_demo_ns() - shutdown_start;
    if (!s) {
        qsort(samples, measured, sizeof(*samples), runtime_demo_compare);
        printf("{\"frames\":%" PRIu64 ",\"elapsed_ns\":%" PRIu64
               ",\"width\":%u,\"height\":%u,\"lines\":%u,"
               "\"p50_ns\":%" PRIu64 ",\"p95_ns\":%" PRIu64 ",\"p99_ns\":%" PRIu64
               ",\"render_ns\":%" PRIu64 ",\"queue_wait_ns\":%" PRIu64 ",\"map_ns\":%" PRIu64
               ",\"copy_ns\":%" PRIu64 ",\"scan_ns\":%" PRIu64 ",\"cpu_ns\":%" PRIu64
               ",\"shutdown_ns\":%" PRIu64 ",\"latency_ns\":%" PRIu64
               ",\"mean_latency_ns\":%" PRIu64 "}\n",
               after.consumed - before.consumed, elapsed, c.width, c.height, lines,
               measured ? samples[(measured - 1) * 50 / 100] : 0,
               measured ? samples[(measured - 1) * 95 / 100] : 0,
               measured ? samples[(measured - 1) * 99 / 100] : 0,
               after.render_ns - before.render_ns, after.queue_wait_ns - before.queue_wait_ns,
               after.map_ns - before.map_ns, after.copy_ns - before.copy_ns,
               after.scan_ns - before.scan_ns, cpu_elapsed, shutdown_ns, after.latency_ns,
               (after.latency_total_ns - before.latency_total_ns) /
                   (after.consumed > before.consumed ? after.consumed - before.consumed : 1));
    }
done:
    runtime_demo_compile_finish(&compile_ui, &dashboard, r, false);
    runtime_demo_dashboard_end(&dashboard);
    if (s)
        fprintf(stderr, "runtime: %s (status %d)\n", e.message, s);
    free(samples);
    free(pixels);
    h75_resource_release(list);
    h75_resource_release(overlay);
    h75_resource_release(text_resource);
    h75_resource_release(font_resource);
    for (unsigned i = 0; i < 5; i++)
        h75_resource_release(owned[i]);
    h75_runtime_destroy(r);
    return s ? 1 : 0;
}
#endif
