#ifndef H75_RUNTIME_TEXT_H
#define H75_RUNTIME_TEXT_H
/* CLI text configuration only; rendering/caching stays in the runtime. */
#include "hub75_runtime.h"
#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    bool enabled, stdin_text;
    const char *message;
    char font[1024];
    float size, position[2], direction[2], speed, weight, tracking;
    float color[4], outline_color[4], outline_width, sine[3], wrap;
} runtime_text_options;

static runtime_text_options runtime_text_defaults(void) {
    return (runtime_text_options){
        .message = "NATIVE HUB75", .font = "assets/roboto", .size = 16,
        .position = {2, 2}, .direction = {-1, 0}, .speed = 20, .weight = 1,
        .color = {255, 255, 255, 255}, .outline_color = {0, 0, 0, 255},
        .outline_width = .1f, .wrap = 1};
}

/* Check IEEE bits: this CLI is compiled with -ffast-math. */
static bool runtime_text_numbers(const char *value, float *out, unsigned count,
                                  float low, float high) {
    const char *p = value;
    for (unsigned i = 0; i < count; ++i) {
        char *end;
        errno = 0;
        float v = strtof(p, &end);
        uint32_t bits;
        memcpy(&bits, &v, sizeof(bits));
        if (errno || end == p || (bits & 0x7f800000u) == 0x7f800000u ||
            v < low || v > high || (i + 1 < count ? *end != ':' : *end != '\0'))
            return false;
        out[i] = v;
        if (i + 1 < count) p = end + 1;
    }
    return true;
}

static bool runtime_text_color(const char *value, float out[4]) {
    if (*value == '#') ++value;
    size_t n = strlen(value);
    if (n != 6 && n != 8) return false;
    for (size_t i = 0; i < n; ++i)
        if (!((value[i] >= '0' && value[i] <= '9') ||
              (value[i] >= 'a' && value[i] <= 'f') ||
              (value[i] >= 'A' && value[i] <= 'F'))) return false;
    unsigned long rgba = strtoul(value, NULL, 16);
    if (n == 6) rgba = (rgba << 8) | 255u;
    for (unsigned i = 0; i < 4; ++i)
        out[i] = (float)((rgba >> (24 - i * 8)) & 255u);
    return true;
}

static bool runtime_text_font(runtime_text_options *t, const char *value, bool name) {
    if (!*value) return false;
    int n = snprintf(t->font, sizeof(t->font), "%s%s",
                     name && !strchr(value, '/') ? "assets/" : "", value);
    return n >= 0 && (size_t)n < sizeof(t->font);
}

/* Legacy -F fields may be empty. Reject extra fields rather than truncating. */
static bool runtime_text_style(runtime_text_options *t, const char *value) {
    char buffer[1200];
    if (strlen(value) >= sizeof(buffer)) return false;
    strcpy(buffer, value);
    char *rest = buffer;
    for (unsigned i = 0; rest; ++i) {
        char *field = strsep(&rest, ":");
        if (i >= 5) return false;
        if (!*field) continue;
        switch (i) {
        case 0: if (!runtime_text_font(t, field, true)) return false; break;
        case 1: if (!runtime_text_numbers(field, &t->weight, 1, .001f, 4)) return false; break;
        case 2: if (!runtime_text_color(field, t->color)) return false; break;
        case 3: if (!runtime_text_color(field, t->outline_color)) return false; break;
        case 4: if (!runtime_text_numbers(field, &t->outline_width, 1, 0, 1)) return false; break;
        }
    }
    return true;
}

/* 0: not a text option, 1: handled, -1: argument error. */
static int runtime_text_argument(runtime_text_options *t, int argc, char **argv, int *index) {
    const char *raw = argv[*index];
    char opt_buf[64];
    const char *option = raw;
    const char *inline_val = NULL;
    if (!strncmp(raw, "--", 2)) {
        const char *eq = strchr(raw, '=');
        if (eq) {
            size_t len = (size_t)(eq - raw);
            if (len >= sizeof(opt_buf)) return 0;
            memcpy(opt_buf, raw, len);
            opt_buf[len] = '\0';
            option = opt_buf;
            inline_val = eq + 1;
        }
    }
    if (!strcmp(option, "--text-no-wrap")) {
        if (inline_val) {
            fprintf(stderr, "runtime: %s does not take a value; use --help\n", option);
            return -1;
        }
        t->enabled = true;
        t->wrap = 0;
        return 1;
    }
    enum { FONT, MESSAGE, SIZE, Y, POSITION, DIRECTION, SPEED, STYLE, SINE,
           COLOR, OUTLINE_COLOR, OUTLINE_WIDTH, WEIGHT, TRACKING } kind;
    if (!strcmp(option, "--font")) kind = FONT;
    else if (!strcmp(option, "--text") || !strcmp(option, "-t")) kind = MESSAGE;
    else if (!strcmp(option, "--text-size")) kind = SIZE;
    else if (!strcmp(option, "--text-y")) kind = Y;
    else if (!strcmp(option, "--text-position")) kind = POSITION;
    else if (!strcmp(option, "--text-direction")) kind = DIRECTION;
    else if (!strcmp(option, "--text-speed")) kind = SPEED;
    else if (!strcmp(option, "--text-style")) kind = STYLE;
    else if (!strcmp(option, "--text-sine")) kind = SINE;
    else if (!strcmp(option, "--text-color")) kind = COLOR;
    else if (!strcmp(option, "--text-outline-color")) kind = OUTLINE_COLOR;
    else if (!strcmp(option, "--text-outline-width")) kind = OUTLINE_WIDTH;
    else if (!strcmp(option, "--text-weight")) kind = WEIGHT;
    else if (!strcmp(option, "--text-tracking")) kind = TRACKING;
    else return 0;
    const char *value = inline_val;
    if (!value) {
        if (++*index >= argc || !strncmp(argv[*index], "--", 2)) {
            fprintf(stderr, "runtime: missing value for %s; use --help\n", option);
            return -1;
        }
        value = argv[*index];
    }
    bool valid = false;
    switch (kind) {
    case FONT: valid = runtime_text_font(t, value, false); break;
    case MESSAGE:
        valid = strlen(value) <= 65535;
        t->stdin_text = !strcmp(value, "-");
        t->message = t->stdin_text ? "" : value;
        break;
    case SIZE: valid = runtime_text_numbers(value, &t->size, 1, .001f, 256); break;
    case Y: valid = runtime_text_numbers(value, &t->position[1], 1, -65535, 65535); break;
    case POSITION: valid = runtime_text_numbers(value, t->position, 2, -65535, 65535); break;
    case DIRECTION: valid = runtime_text_numbers(value, t->direction, 2, -1, 1); break;
    case SPEED: valid = runtime_text_numbers(value, &t->speed, 1, -65535, 65535); break;
    case STYLE: valid = runtime_text_style(t, value); break;
    case SINE:
        valid = runtime_text_numbers(value, t->sine, 3, -4096, 4096) &&
                t->sine[0] >= -100 && t->sine[0] <= 100;
        break;
    case COLOR: valid = runtime_text_color(value, t->color); break;
    case OUTLINE_COLOR: valid = runtime_text_color(value, t->outline_color); break;
    case OUTLINE_WIDTH: valid = runtime_text_numbers(value, &t->outline_width, 1, 0, 1); break;
    case WEIGHT: valid = runtime_text_numbers(value, &t->weight, 1, .001f, 4); break;
    case TRACKING: valid = runtime_text_numbers(value, &t->tracking, 1, -256, 256); break;
    }
    if (!valid) {
        fprintf(stderr, "runtime: invalid value '%s' for %s; use --help\n", value, option);
        return -1;
    }
    t->enabled = true;
    return 1;
}

static h75_status runtime_text_configure(h75_resource *text, const runtime_text_options *t,
                                          h75_error *e) {
    struct { const char *name; const float *v; size_t n; } properties[] = {
        {"position", t->position, 2}, {"direction", t->direction, 2},
        {"speed", &t->speed, 1}, {"weight", &t->weight, 1},
        {"tracking", &t->tracking, 1}, {"color", t->color, 4},
        {"outline_color", t->outline_color, 4}, {"outline_width", &t->outline_width, 1},
        {"sine", t->sine, 3}, {"wrap", &t->wrap, 1}};
    for (size_t i = 0; i < sizeof(properties) / sizeof(properties[0]); ++i) {
        h75_status s = h75_resource_set(text, properties[i].name, properties[i].v,
                                       properties[i].n, e);
        if (s) return s;
    }
    return H75_OK;
}

/* Only the CLI thread reads stdin. Bounded polling never waits for an idle pipe
 * or partial record. Blank lines delimit records, newlines become spaces, EOF
 * commits the final record. New complete records replace the current message. */
typedef struct {
    char record[65536];
    size_t length;
    bool eof, line_empty;
} runtime_text_input;

static h75_status runtime_text_poll(runtime_text_input *input, h75_resource *text, h75_error *e) {
    if (input->eof) return H75_OK;
    struct pollfd fd = {.fd = STDIN_FILENO, .events = POLLIN};
    int ready = poll(&fd, 1, 0);
    if (ready < 0 && errno == EINTR) return H75_OK;
    if (ready < 0 || (fd.revents & (POLLERR | POLLNVAL))) goto io_error;
    if (!ready) return H75_OK;
    char bytes[4096];
    ssize_t n = read(STDIN_FILENO, bytes, sizeof(bytes));
    if (n < 0 && (errno == EINTR || errno == EAGAIN)) return H75_OK;
    if (n < 0) goto io_error;
    input->eof = n == 0;
    for (ssize_t i = 0; i <= n; ++i) {
        if (i == n && !input->eof) break;
        char ch = i == n ? '\n' : bytes[i];
        if (ch == '\r') continue;
        if ((ch == '\n' && input->line_empty) || (i == n && input->eof)) {
            if (input->length) {
                input->record[input->length] = '\0';
                h75_status s = h75_text_string(text, input->record, e);
                if (s) return s;
                input->length = 0;
            }
        } else {
            if (input->length == sizeof(input->record) - 1 || ch == '\0') {
                e->code = H75_INVALID;
                snprintf(e->message, sizeof(e->message), "stdin text record exceeds 65535 bytes or contains NUL");
                return e->code;
            }
            input->record[input->length++] = ch == '\n' ? ' ' : ch;
        }
        input->line_empty = ch == '\n';
    }
    return H75_OK;
io_error:
    e->code = H75_IO;
    snprintf(e->message, sizeof(e->message), "reading stdin text failed");
    return e->code;
}
#endif
