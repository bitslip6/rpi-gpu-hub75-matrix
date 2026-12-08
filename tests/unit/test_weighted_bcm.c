/* Standalone, hardware-free weighted encoder tests. */
#include "weighted_bcm.h"
#include "rpihub75.h"
#include <math.h>
#include <stdio.h>

static hub75_display_t config(void) {
    return (hub75_display_t){.width = 32, .height = 32, .panel_width = 16,
        .panel_height = 32, .num_ports = 1, .num_chains = 2, .stride = 4,
        .pwm_bits = 11, .brightness = 254, .gamma = 1.0f,
        .color_curve = H75_COLOR_CIE, .panel_order = PANEL_RGB};
}

static void unexpected_tone(const RGBF *in, RGBF *out, float level) {
    (void)in; (void)out; (void)level;
    assert(!"weighted LUT must not invoke the legacy tone mapper");
}

static void curves(void) {
    hub75_display_t d = config();
    h75_weighted_lut lut, full;
    for (unsigned bits = 1; bits <= 11; bits++) {
        d.pwm_bits = bits;
        for (unsigned curve = 0; curve < 2; curve++) {
            d.color_curve = (h75_color_curve)curve;
            d.gamma = 2.2f;
            assert(h75_weighted_lut_build(&d, &lut) == H75_OK);
            for (unsigned c = 0; c < 3; c++) {
                assert(lut.channel[c][0] == 0);
                assert(lut.channel[c][255] == (1u << bits) - 1);
                for (unsigned i = 1; i < 256; i++)
                    assert(lut.channel[c][i] >= lut.channel[c][i-1]);
            }
        }
    }
    d = config();
    assert(h75_weighted_lut_build(&d, &full) == H75_OK);
    const unsigned input[] = {0, 1, 2, 3, 4, 10, 20, 21, 64, 128, 192, 255};
    const unsigned expected[] = {0, 1, 2, 3, 4, 9, 18, 19, 91, 380, 998, 2047};
    for (unsigned c = 0; c < 3; c++)
        for (unsigned i = 0; i < sizeof(input)/sizeof(*input); i++)
            assert(full.channel[c][input[i]] == expected[i]);
    /* Inputs 1..4 remain distinct: no corrected 8-bit intermediate. */
    for (unsigned i = 1; i <= 4; i++)
        assert(full.channel[0][i] == i);
    for (unsigned brightness = 0; brightness <= 254; brightness++) {
        d.brightness = (uint8_t)brightness;
        assert(h75_weighted_lut_build(&d, &lut) == H75_OK);
        assert(lut.channel[0][255] == (uint16_t)floorf(2047.0f * (float)brightness / 254.0f + 0.5f));
        for (unsigned i = 0; i < 256; i++) {
            assert(lut.channel[0][i] <= full.channel[0][i]);
            /* brightness scales the unrounded mapped drive, not rounded PWM */
            const double l = (double)i / 255.0 * 100.0;
            const double drive = l <= 8 ? l * 27.0 / 24389.0 : pow((l + 16.0) / 116.0, 3);
            assert(lut.channel[0][i] == (unsigned)floor(drive * brightness / 254.0 * 2047.0 + 0.5));
        }
    }
    d = config();
    d.color_curve = H75_COLOR_GAMMA;
    d.gamma = 2.0f;
    assert(h75_weighted_lut_build(&d, &lut) == H75_OK);
    assert(lut.channel[0][128] == 516);
    d.gamma = 1.0f;
    assert(h75_weighted_lut_build(&d, &full) == H75_OK);
    /* Legacy-only settings/callbacks have no effect, nor does output_mode. */
    d.jitter_brightness = true; d.quant_dither = true; d.dither = 10;
    d.tone_level = 99; d.tone_mapper = unexpected_tone;
    d.output_mode = H75_OUTPUT_WEIGHTED_BCM;
    assert(h75_weighted_lut_build(&d, &lut) == H75_OK);
    assert(!memcmp(&lut, &full, sizeof(lut)));
}

static const unsigned pins[3][2][3] = {
    {{ADDRESS_P0_R1, ADDRESS_P0_G1, ADDRESS_P0_B1}, {ADDRESS_P0_R2, ADDRESS_P0_G2, ADDRESS_P0_B2}},
    {{ADDRESS_P1_R1, ADDRESS_P1_G1, ADDRESS_P1_B1}, {ADDRESS_P1_R2, ADDRESS_P1_G2, ADDRESS_P1_B2}},
    {{ADDRESS_P2_R1, ADDRESS_P2_G1, ADDRESS_P2_B1}, {ADDRESS_P2_R2, ADDRESS_P2_G2, ADDRESS_P2_B2}}
};
/* Independent wire-name strings, not encoder source-index tables. */
static const char *orders[] = {"RGB", "RBG", "GRB", "GBR", "BRG", "BGR"};
static unsigned logical_channel(char color) {
    return color == 'R' ? 0u : color == 'G' ? 1u : 2u;
}
static unsigned reconstruct(const hub75_display_t *d, const uint32_t *output,
                            size_t pos, unsigned pin) {
    unsigned value = 0;
    const size_t plane_words = (size_t)d->width * (d->panel_height / 2u);
    for (unsigned plane = 0; plane < d->pwm_bits; plane++)
        value |= ((output[plane * plane_words + pos] >> pin) & 1u) << plane;
    return value;
}

static void layout(void) {
    /* All permutations, 1..3 ports, 32/64 rows, RGB/RGBA, 1 and 3 chains.
     * Every pixel/channel is reconstructed independently, including boundaries. */
#ifdef ADA_HAT
    const unsigned max_ports = 1;
#else
    const unsigned max_ports = 3;
#endif
    for (unsigned ports = 1; ports <= max_ports; ports++)
    for (unsigned height = 32; height <= 64; height += 32)
    for (unsigned stride = 3; stride <= 4; stride++)
    for (unsigned chains = 1; chains <= 3; chains += 2)
    for (unsigned order = 0; order < 6; order++) {
        hub75_display_t d = config();
        d.num_ports = (uint8_t)ports; d.panel_height = (uint16_t)height;
        d.height = (uint16_t)(height * ports); d.stride = (uint8_t)stride;
        d.num_chains = (uint8_t)chains; d.width = (uint16_t)(16 * chains);
        d.panel_order = (panel_order_t)order;
        size_t words;
        assert(h75_weighted_word_count(&d, &words) == H75_OK);
        assert(words == (size_t)11 * (height / 2) * d.width);
        size_t bytes = (size_t)d.width * d.height * stride;
        uint8_t *image = malloc(bytes), *saved = malloc(bytes);
        uint32_t *output = malloc((words + 1) * sizeof(*output));
        assert(image && saved && output);
        for (size_t i = 0; i < bytes; i++) image[i] = (uint8_t)(i * 71u + i / 19u);
        memcpy(saved, image, bytes);
        output[words] = 0xdeadbeef;
        h75_weighted_lut lut;
        assert(h75_weighted_lut_build(&d, &lut) == H75_OK);
        /* Distinguish channel-specific LUT addressing as well as ordering. */
        for (unsigned c = 0; c < 3; c++)
            for (unsigned i = 0; i < 256; i++)
                lut.channel[c][i] = (uint16_t)((lut.channel[c][i] + c * 157u) & 2047u);
        assert(h75_weighted_encode(&d, &lut, image, bytes, output, words) == H75_OK);
        uint32_t active = 0;
        for (unsigned port = 0; port < ports; port++)
        for (unsigned half = 0; half < 2; half++)
        for (unsigned wire = 0; wire < 3; wire++) {
            active |= 1u << pins[port][half][wire];
            const unsigned c = logical_channel(orders[order][wire]);
            for (unsigned y = 0; y < height / 2; y++)
            for (unsigned x = 0; x < d.width; x++) {
                size_t image_y = port * height + half * height / 2 + y;
                uint8_t input = image[(image_y * d.width + x) * stride + c];
                assert(reconstruct(&d, output, (size_t)y * d.width + x,
                                   pins[port][half][wire]) == lut.channel[c][input]);
            }
        }
        for (size_t i = 0; i < words; i++) assert(!(output[i] & ~active));
        assert(output[words] == 0xdeadbeef && !memcmp(image, saved, bytes));
        free(output); free(saved); free(image);
    }
}

/* Independent reference for the existing legacy hash/noise convention. */
static uint8_t spatial_reference(uint8_t input, unsigned x, unsigned y,
                                  unsigned channel, unsigned strength) {
    if (input >= 80) return input;
    uint32_t h = (uint32_t)x * 0x9E3779B1u ^ ((uint32_t)y + 0x7F4A7C15u);
    h ^= h >> 16; h *= 0x7FEB352Du;
    h ^= h >> 15; h *= 0x846CA68Bu;
    h ^= h >> 16;
    int noise = (int)((h >> (channel * 6)) & 63u) - 31;
    int offset = (int)((float)noise * ((float)strength / 31.f) + .5f);
    int adjusted = input + offset;
    return (uint8_t)(adjusted < 0 ? 0 : adjusted > 254 ? 254 : adjusted);
}

static void spatial(void) {
#ifdef ADA_HAT
    const unsigned max_ports = 1;
#else
    const unsigned max_ports = 3;
#endif
    const unsigned strengths[] = {0, 1, 2, 10};
    const uint8_t inputs[] = {0, 1, 5, 16, 32, 64, 79, 80, 81, 128, 254, 255};
    bool changed = false;
    for (unsigned ports = 1; ports <= max_ports; ++ports)
    for (unsigned height = 32; height <= 64; height += 32)
    for (unsigned stride = 3; stride <= 4; ++stride)
    for (unsigned order = 0; order < 6; ++order) {
        hub75_display_t d = config();
        d.num_ports = (uint8_t)ports;
        d.panel_height = (uint16_t)height;
        d.height = (uint16_t)(height * ports);
        d.stride = (uint8_t)stride;
        d.panel_order = (panel_order_t)order;
        d.brightness = 32;
        size_t words;
        assert(h75_weighted_word_count(&d, &words) == H75_OK);
        size_t pixels = (size_t)d.width * d.height, bytes = pixels * stride;
        size_t pattern_bytes = pixels * 3;
        uint8_t *image = malloc(bytes), *saved = malloc(bytes);
        int8_t *pattern = malloc(pattern_bytes + 1), *second = malloc(pattern_bytes);
        uint32_t *plain = malloc(words * sizeof(*plain));
        uint32_t *output = malloc((words + 1) * sizeof(*output));
        assert(image && saved && pattern && second && plain && output);
        for (size_t p = 0; p < pixels; ++p)
            for (unsigned c = 0; c < stride; ++c)
                image[p * stride + c] = inputs[(p + c * 3) % (sizeof(inputs) / sizeof(*inputs))];
        memcpy(saved, image, bytes);
        h75_weighted_lut lut;
        assert(h75_weighted_lut_build(&d, &lut) == H75_OK);
        assert(h75_weighted_encode(&d, &lut, image, bytes, plain, words) == H75_OK);
        for (unsigned s = 0; s < sizeof(strengths) / sizeof(*strengths); ++s) {
            unsigned strength = strengths[s];
            d.dither = (float)strength;
            pattern[pattern_bytes] = 99;
            output[words] = 0xdeadbeef;
            assert(h75_weighted_spatial_build(&d, pattern, pattern_bytes) == H75_OK);
            assert(h75_weighted_spatial_build(&d, second, pattern_bytes) == H75_OK);
            assert(!memcmp(pattern, second, pattern_bytes));
            assert(pattern[pattern_bytes] == 99);
            assert(h75_weighted_encode_spatial(&d, &lut, image, bytes, output, words,
                                               pattern, pattern_bytes) == H75_OK);
            if (!strength) assert(!memcmp(plain, output, words * sizeof(*plain)));
            else if (memcmp(plain, output, words * sizeof(*plain))) changed = true;
            for (unsigned port = 0; port < ports; ++port)
            for (unsigned half = 0; half < 2; ++half)
            for (unsigned wire = 0; wire < 3; ++wire)
            for (unsigned y = 0; y < height / 2; ++y)
            for (unsigned x = 0; x < d.width; ++x) {
                unsigned image_y = port * height + half * height / 2 + y;
                unsigned c = logical_channel(orders[order][wire]);
                uint8_t input = image[((size_t)image_y * d.width + x) * stride + c];
                uint8_t adjusted = spatial_reference(input, x, image_y, c, strength);
                assert(reconstruct(&d, output, (size_t)y * d.width + x, pins[port][half][wire]) ==
                       lut.channel[c][adjusted]);
            }
            /* Encoding never advances the pattern and never mutates RGBA. */
            assert(h75_weighted_encode_spatial(&d, &lut, image, bytes, plain, words,
                                               pattern, pattern_bytes) == H75_OK);
            assert(!memcmp(plain, output, words * sizeof(*plain)));
            assert(!memcmp(image, saved, bytes) && !memcmp(pattern, second, pattern_bytes));
            assert(output[words] == 0xdeadbeef);
            /* The old direct entry point remains non-dithered even with the flag set. */
            assert(h75_weighted_encode(&d, &lut, image, bytes, plain, words) == H75_OK);
        }
        d.brightness = 0;
        assert(h75_weighted_lut_build(&d, &lut) == H75_OK);
        assert(h75_weighted_encode_spatial(&d, &lut, image, bytes, output, words,
                                           pattern, pattern_bytes) == H75_OK);
        for (size_t i = 0; i < words; ++i) assert(!output[i]);
        free(output); free(plain); free(second); free(pattern); free(saved); free(image);
    }
    assert(changed);
}

static void single_bits(void) {
    hub75_display_t d = config();
    size_t words;
    assert(h75_weighted_word_count(&d, &words) == H75_OK);
    uint32_t *output = malloc(words * sizeof(*output));
    size_t bytes = (size_t)d.width * d.height * d.stride;
    uint8_t *image = calloc(bytes, 1);
    assert(output && image);
    /* Synthetic LUT lets each individual PWM bit be checked even when no
     * input byte happens to map to that exact power of two under the curve. */
    for (unsigned bits = 1; bits <= 11; bits++) {
        d.pwm_bits = bits;
        for (unsigned plane = 0; plane < bits; plane++) {
            h75_weighted_lut lut = {.pwm_bits = bits};
            lut.channel[0][1] = (uint16_t)(1u << plane);
            image[0] = 1;
            assert(h75_weighted_encode(&d, &lut, image, bytes, output, words) == H75_OK);
            const size_t plane_words = (size_t)d.width * d.panel_height / 2;
            for (size_t i = 0; i < bits * plane_words; i++)
                assert(output[i] == (i == plane * plane_words ? 1u << ADDRESS_P0_R1 : 0));
        }
    }
    free(image); free(output);
}

static void invalid(void) {
    hub75_display_t d = config();
    h75_weighted_lut lut;
    assert(h75_weighted_lut_build(NULL, &lut) == H75_INVALID);
    assert(h75_weighted_lut_build(&d, NULL) == H75_INVALID);
    const float bad_gamma[] = {NAN, INFINITY, -1, 0, 9};
    for (unsigned i = 0; i < sizeof(bad_gamma)/sizeof(*bad_gamma); i++) {
        d.gamma = bad_gamma[i];
        assert(h75_weighted_lut_build(&d, &lut) == H75_INVALID);
    }
    d = config(); d.color_curve = (h75_color_curve)-1;
    assert(h75_weighted_lut_build(&d, &lut) == H75_INVALID);
    d = config(); d.brightness = 255;
    assert(h75_weighted_lut_build(&d, &lut) == H75_INVALID);
    d = config();
    size_t words;
    assert(h75_weighted_word_count(NULL, &words) == H75_INVALID && words == 0);
    assert(h75_weighted_word_count(&d, NULL) == H75_INVALID);
#define BAD(field, value) do { \
    d = config(); d.field = (value); \
    assert(h75_weighted_word_count(&d, &words) == H75_INVALID && words == 0); \
} while (0)
    BAD(pwm_bits, 0); BAD(pwm_bits, 12); BAD(width, 0); BAD(width, 31);
    BAD(height, 64); BAD(panel_height, 16); BAD(num_ports, 0); BAD(num_ports, 4);
    BAD(num_chains, 0); BAD(num_chains, 17); BAD(stride, 2); BAD(panel_order, PANEL_BGR+1);
#undef BAD
    d = config();
    assert(h75_weighted_word_count(&d, &words) == H75_OK);
    size_t bytes = (size_t)d.width * d.height * d.stride;
    uint8_t *image = calloc(bytes, 1);
    uint32_t *output = malloc(words * sizeof(*output));
    assert(image && output);
    for (size_t i = 0; i < words; i++) output[i] = 0xdeadbeef;
    assert(h75_weighted_lut_build(&d, &lut) == H75_OK);
    assert(h75_weighted_encode(&d, &lut, image, bytes-1, output, words) == H75_INVALID);
    assert(h75_weighted_encode(&d, &lut, image, bytes, output, words-1) == H75_INVALID);
    assert(h75_weighted_encode(&d, NULL, image, bytes, output, words) == H75_INVALID);
    assert(h75_weighted_encode(&d, &lut, NULL, bytes, output, words) == H75_INVALID);
    assert(h75_weighted_encode(&d, &lut, image, bytes, NULL, words) == H75_INVALID);
    lut.pwm_bits = 10;
    assert(h75_weighted_encode(&d, &lut, image, bytes, output, words) == H75_INVALID);
    lut.pwm_bits = 11; lut.channel[2][255] = 2048;
    assert(h75_weighted_encode(&d, &lut, image, bytes, output, words) == H75_INVALID);
    for (size_t i = 0; i < words; i++) assert(output[i] == 0xdeadbeef);
    /* Malformed patterns/strengths fail before any output is touched. */
    size_t pattern_bytes = (size_t)d.width * d.height * 3;
    int8_t *pattern = malloc(pattern_bytes);
    assert(pattern);
    memset(pattern, 42, pattern_bytes);
    const float bad_strengths[] = {NAN, INFINITY, -1, 11};
    for (unsigned i = 0; i < sizeof(bad_strengths) / sizeof(*bad_strengths); ++i) {
        d.dither = bad_strengths[i];
        assert(h75_weighted_spatial_build(&d, pattern, pattern_bytes) == H75_INVALID);
        for (size_t j = 0; j < pattern_bytes; ++j) assert(pattern[j] == 42);
    }
    d.dither = 2;
    assert(h75_weighted_spatial_build(NULL, pattern, pattern_bytes) == H75_INVALID);
    assert(h75_weighted_spatial_build(&d, NULL, pattern_bytes) == H75_INVALID);
    assert(h75_weighted_spatial_build(&d, pattern, pattern_bytes - 1) == H75_INVALID);
    assert(h75_weighted_lut_build(&d, &lut) == H75_OK);
    assert(h75_weighted_encode_spatial(&d, &lut, image, bytes, output, words,
                                       NULL, pattern_bytes) == H75_INVALID);
    assert(h75_weighted_encode_spatial(&d, &lut, image, bytes, output, words,
                                       pattern, pattern_bytes - 1) == H75_INVALID);
    for (size_t i = 0; i < words; ++i) assert(output[i] == 0xdeadbeef);
    free(pattern); free(output); free(image);
}

static void scan_order(void) {
    hub75_display_t d = config();
    d.num_ports = 3;
    d.height = (uint16_t)(d.panel_height * d.num_ports);
    d.width = 48;
    d.num_chains = 3;
    d.dither = 3.0f;
    h75_weighted_lut lut;
    assert(h75_weighted_lut_build(&d, &lut) == H75_OK);
    size_t words = 0;
    assert(h75_weighted_word_count(&d, &words) == H75_OK);
    const size_t rows = d.panel_height / 2u;
    const size_t bytes = (size_t)d.width * d.height * d.stride;
    const size_t pattern_bytes = (size_t)d.width * d.height * 3u;
    uint8_t *image = malloc(bytes);
    int8_t *pattern = malloc(pattern_bytes);
    uint32_t *plain = malloc(words * sizeof(*plain));
    uint32_t *direct = malloc(words * sizeof(*direct));
    assert(image && pattern && plain && direct);
    for (size_t i = 0; i < bytes; i++)
        image[i] = (uint8_t)((i * 37u + 13u) & 255u);
    assert(h75_weighted_spatial_build(&d, pattern, pattern_bytes) == H75_OK);
    uint32_t blank_addr[32] = {0};
    const uint32_t preserved = 1u << 31;
    for (size_t y = 0; y < rows; y++) {
        uint32_t addr = 0;
        if (y & 1) addr |= 1u << ADDRESS_A;
        if (y & 2) addr |= 1u << ADDRESS_B;
        if (y & 4) addr |= 1u << ADDRESS_C;
        if (y & 8) addr |= 1u << ADDRESS_D;
        blank_addr[y] = preserved | addr | PIN_OE;
    }
    for (int spatial = 0; spatial < 2; spatial++) {
        if (spatial)
            assert(h75_weighted_encode_spatial(&d, &lut, image, bytes, plain, words,
                                               pattern, pattern_bytes) == H75_OK);
        else
            assert(h75_weighted_encode(&d, &lut, image, bytes, plain, words) == H75_OK);
        for (int plane_major = 0; plane_major < 2; plane_major++) {
            assert(h75_weighted_encode_scan_order(&d, &lut, image, bytes, blank_addr,
                                                  plane_major != 0,
                                                  spatial ? pattern : NULL,
                                                  spatial ? pattern_bytes : 0,
                                                  direct, words) == H75_OK);
            for (unsigned p = 0; p < d.pwm_bits; p++) {
                for (size_t y = 0; y < rows; y++) {
                    for (size_t x = 0; x < d.width; x++) {
                        uint32_t expected = plain[(p * rows + y) * d.width + x] | blank_addr[y];
                        size_t idx = plane_major
                            ? ((size_t)p * rows + y) * d.width + x
                            : (y * d.pwm_bits + p) * d.width + x;
                        assert(direct[idx] == expected);
                    }
                }
            }
        }
    }
    /* Reject NULL/corrupted blank_addresses (missing OE or colliding with data/clk). */
    assert(h75_weighted_encode_scan_order(&d, &lut, image, bytes, NULL, false,
                                          NULL, 0, direct, words) == H75_INVALID);
    blank_addr[0] &= ~(uint32_t)PIN_OE;
    assert(h75_weighted_encode_scan_order(&d, &lut, image, bytes, blank_addr, false,
                                          NULL, 0, direct, words) == H75_INVALID);
    blank_addr[0] |= PIN_OE | PIN_CLK;
    assert(h75_weighted_encode_scan_order(&d, &lut, image, bytes, blank_addr, true,
                                          NULL, 0, direct, words) == H75_INVALID);
    free(direct); free(plain); free(pattern); free(image);
}

static void plane_slices(void) {
    h75_weighted_plane_slice slices[H75_WEIGHTED_MAX_PLANE_SWEEPS];
    uint32_t count = 0;

    /* Invalid inputs. */
    assert(h75_weighted_build_plane_slices(0, 130, 192, true, slices, &count) == H75_INVALID);
    assert(h75_weighted_build_plane_slices(12, 130, 192, true, slices, &count) == H75_INVALID);
    assert(h75_weighted_build_plane_slices(11, 0, 192, true, slices, &count) == H75_INVALID);
    assert(h75_weighted_build_plane_slices(11, 130, 0, true, slices, &count) == H75_INVALID);
    assert(h75_weighted_build_plane_slices(11, 130, 192, true, NULL, &count) == H75_INVALID);
    assert(h75_weighted_build_plane_slices(11, 130, 192, true, slices, NULL) == H75_INVALID);

    /* Exact total duration per plane across bit depths, LSB sizes, and chain widths. */
    const uint32_t lsbs[] = {1, 65, 130, 260, 10000};
    const uint32_t widths[] = {16, 64, 128, 192, 256};
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(*widths); wi++) {
        for (size_t li = 0; li < sizeof(lsbs) / sizeof(*lsbs); li++) {
            const uint32_t lsb = lsbs[li];
            for (uint32_t bits = 1; bits <= 11; bits++) {
                for (int vr = 0; vr < 2; vr++) {
                    assert(h75_weighted_build_plane_slices(bits, lsb, widths[wi],
                                                           vr != 0, slices, &count) == H75_OK);
                    assert(count >= bits && count <= H75_WEIGHTED_MAX_PLANE_SWEEPS);
                    uint64_t plane_sum[11] = {0};
                    for (uint32_t i = 0; i < count; i++) {
                        assert(slices[i].plane < bits);
                        assert(slices[i].duration_ns > 0);
                        plane_sum[slices[i].plane] += slices[i].duration_ns;
                    }
                    for (uint32_t p = 0; p < bits; p++)
                        assert(plane_sum[p] == ((uint64_t)lsb << p));
                }
            }
        }
    }

    /* 11-bit @ 130 ns width=16: split_floor=6080 ns -> split_base=6, 16 sub-frames, 37 sweeps. */
    assert(h75_weighted_build_plane_slices(11, 130, 16, true, slices, &count) == H75_OK);
    assert(count == 37);
    for (uint32_t sf = 0; sf < 15; sf++) {
        assert(slices[sf * 2u].plane == 10);
        assert(slices[sf * 2u].duration_ns == (130ULL << 6));
        assert(slices[sf * 2u + 1u].duration_ns == (130ULL << 6));
    }
    assert(slices[30].plane == 10 && slices[30].duration_ns == (130ULL << 6));
    for (uint32_t p = 0; p < 6; p++) {
        assert(slices[31u + p].plane == p);
        assert(slices[31u + p].duration_ns == (130ULL << p));
    }

    /* 11-bit @ 130 ns width=64 (1 chain): split_floor=12320 ns -> split_base=7, 8 sub-frames, 22 sweeps. */
    assert(h75_weighted_build_plane_slices(11, 130, 64, true, slices, &count) == H75_OK);
    assert(count == 22);
    assert(slices[0].plane == 10 && slices[0].duration_ns == (130ULL << 7));

    /* 11-bit @ 130 ns width=192 (3 chains): split_floor=28960 ns -> split_base=8, 4 sub-frames, 15 sweeps. */
    assert(h75_weighted_build_plane_slices(11, 130, 192, true, slices, &count) == H75_OK);
    assert(count == 15);
    assert(slices[0].plane == 10 && slices[0].duration_ns == (130ULL << 8));
    assert(slices[1].plane == 9 && slices[1].duration_ns == (130ULL << 8));
    assert(slices[2].plane == 10 && slices[2].duration_ns == (130ULL << 8));
    assert(slices[3].plane == 8 && slices[3].duration_ns == (130ULL << 8));
    assert(slices[4].plane == 10 && slices[4].duration_ns == (130ULL << 8));
    assert(slices[5].plane == 9 && slices[5].duration_ns == (130ULL << 8));
    assert(slices[6].plane == 10 && slices[6].duration_ns == (130ULL << 8));
    for (uint32_t p = 0; p < 8; p++) {
        assert(slices[7u + p].plane == p);
        assert(slices[7u + p].duration_ns == (130ULL << p));
    }
}

static void auto_trim(void) {
    hub75_display_t d = config();
    d.width = 192;
    d.panel_width = 64;
    d.num_chains = 3;
    d.panel_height = 64;
    d.num_ports = 3;
    d.height = 192;
    d.pwm_bits = 11;
    d.pwm_lsb_ns = 130;
    d.brightness = 64;
    d.auto_trim_dark = false;

    /* Invalid inputs. */
    h75_weighted_trim_plan plan = {0};
    assert(h75_weighted_compute_trim(NULL, &plan) == H75_INVALID);
    assert(h75_weighted_compute_trim(&d, NULL) == H75_INVALID);
    d.pwm_bits = 0;
    assert(h75_weighted_compute_trim(&d, &plan) == H75_INVALID);
    d.pwm_bits = 12;
    assert(h75_weighted_compute_trim(&d, &plan) == H75_INVALID);
    d.pwm_bits = 11;
    d.brightness = 255;
    assert(h75_weighted_compute_trim(&d, &plan) == H75_INVALID);
    d.brightness = 64;
    d.auto_trim_dark = true;
    d.pwm_lsb_ns = 0;
    assert(h75_weighted_compute_trim(&d, &plan) == H75_INVALID);
    d.pwm_lsb_ns = 130;
    d.width = 0;
    assert(h75_weighted_compute_trim(&d, &plan) == H75_INVALID);
    d.width = 192;

    /* Identity when auto_trim_dark == false. */
    d.auto_trim_dark = false;
    assert(h75_weighted_compute_trim(&d, &plan) == H75_OK);
    assert(plan.active_bits == 11);
    assert(fabsf(plan.effective_drive - (64.0f / 254.0f)) < 1e-6f);
    assert(plan.max_lut_value == 516);
    assert(plan.est_cycle_us > 10500 && plan.est_cycle_us < 12500);
    h75_weighted_lut base_lut;
    assert(h75_weighted_lut_build(&d, &base_lut) == H75_OK);
    assert(base_lut.active_bits == 11 && base_lut.channel[0][255] == 516);

    /* 192x192, 11-bit @ 130ns, brightness=64 trims to 8 active bits (~4.1 ms active,
     * ~235 Hz with 150 us pause) with period-compensated duty matching baseline. */
    const uint32_t base_cycle_us = plan.est_cycle_us;
    const uint32_t pauses[] = {0, 150, 600};
    for (size_t pi = 0; pi < sizeof(pauses) / sizeof(*pauses); pi++) {
        d.frame_pause_us = pauses[pi];
        for (int vr = 0; vr < 2; vr++) {
            d.video_record = vr != 0;
            d.auto_trim_dark = false;
            h75_weighted_trim_plan bp = {0};
            assert(h75_weighted_compute_trim(&d, &bp) == H75_OK);
            d.auto_trim_dark = true;
            h75_weighted_trim_plan tp = {0};
            assert(h75_weighted_compute_trim(&d, &tp) == H75_OK);
            assert(tp.active_bits == 8);
            assert(tp.est_cycle_us < base_cycle_us / 2u);
            h75_weighted_lut tlut;
            assert(h75_weighted_lut_build(&d, &tlut) == H75_OK);
            assert(tlut.pwm_bits == 11 && tlut.active_bits == tp.active_bits);
            assert(tlut.channel[0][255] == tp.max_lut_value);
            const double base_duty = (double)bp.max_lut_value * 130.0 /
                                     (double)(bp.est_cycle_us + d.frame_pause_us);
            const double trim_duty = (double)tp.max_lut_value * 130.0 /
                                     (double)(tp.est_cycle_us + d.frame_pause_us);
            assert(fabs(trim_duty - base_duty) / base_duty < 0.02);
        }
    }
    d.frame_pause_us = 0;

    /* Full sweep: brightness=0..254, pwm_bits=1..11, CIE & gamma, video_record off/on. */
    for (unsigned curve = 0; curve < 2; curve++) {
        d.color_curve = (h75_color_curve)curve;
        d.gamma = 2.2f;
        for (int vr = 0; vr < 2; vr++) {
            d.video_record = vr != 0;
            for (unsigned bits = 1; bits <= 11; bits++) {
                d.pwm_bits = bits;
                for (unsigned brightness = 0; brightness <= 254; brightness++) {
                    d.brightness = (uint8_t)brightness;
                    d.auto_trim_dark = false;
                    h75_weighted_trim_plan bp = {0};
                    assert(h75_weighted_compute_trim(&d, &bp) == H75_OK);
                    d.auto_trim_dark = true;
                    h75_weighted_trim_plan tp = {0};
                    assert(h75_weighted_compute_trim(&d, &tp) == H75_OK);
                    assert(tp.active_bits >= 1 && tp.active_bits <= bits);
                    if (brightness == 0) {
                        assert(tp.active_bits == 1 && tp.max_lut_value == 0);
                    } else if (bits >= 8) {
                        assert(tp.active_bits >= 8);
                    } else {
                        assert(tp.active_bits == bits);
                    }
                    h75_weighted_lut lut;
                    assert(h75_weighted_lut_build(&d, &lut) == H75_OK);
                    assert(lut.pwm_bits == bits && lut.active_bits == tp.active_bits);
                    const uint16_t max_allowed = (uint16_t)((1u << tp.active_bits) - 1u);
                    for (unsigned c = 0; c < 3; c++) {
                        assert(lut.channel[c][0] == 0);
                        assert(lut.channel[c][255] == tp.max_lut_value);
                        for (unsigned i = 0; i < 256; i++) {
                            assert(lut.channel[c][i] <= max_allowed);
                            if (i > 0)
                                assert(lut.channel[c][i] >= lut.channel[c][i - 1]);
                        }
                    }
                    if (brightness > 0) {
                        /* Continuous compensated duty matches target to <0.2%;
                         * quantized peak duty matches continuous target within +-2%
                         * whenever peak >= 26 LSB (0.5 LSB rounding) and matches
                         * quantized baseline within +-2% whenever peak >= 50 LSB. */
                        const double d_base = (double)bp.effective_drive * (double)((1u << bits) - 1u) /
                                              (double)bp.est_cycle_us;
                        const double d_trim = (double)tp.effective_drive * (double)max_allowed /
                                              (double)tp.est_cycle_us;
                        assert(fabs(d_trim - d_base) / d_base < 0.002);
                        const double q_base = (double)bp.max_lut_value / (double)bp.est_cycle_us;
                        const double q_trim = (double)tp.max_lut_value / (double)tp.est_cycle_us;
                        if (tp.max_lut_value >= 26)
                            assert(fabs(q_trim - d_base) / d_base < 0.02);
                        if (tp.max_lut_value >= 50 && bp.max_lut_value >= 50)
                            assert(fabs(q_trim - q_base) / q_base < 0.02);
                    }
                }
            }
        }
    }

    /* Word count and scan-order encoding use active_bits in lockstep. */
    d = config();
    d.width = 192; d.panel_width = 64; d.num_chains = 3;
    d.panel_height = 64; d.num_ports = 1; d.height = 64;
    d.pwm_bits = 11; d.pwm_lsb_ns = 130; d.brightness = 64;
    d.auto_trim_dark = true;
    h75_weighted_trim_plan tp = {0};
    assert(h75_weighted_compute_trim(&d, &tp) == H75_OK);
    assert(tp.active_bits == 8);
    size_t words = 0;
    assert(h75_weighted_word_count(&d, &words) == H75_OK);
    assert(words == (size_t)tp.active_bits * 32u * 192u);
    h75_weighted_lut tlut;
    assert(h75_weighted_lut_build(&d, &tlut) == H75_OK);
    const size_t bytes = (size_t)d.width * d.height * d.stride;
    uint8_t *image = malloc(bytes);
    uint32_t *direct = malloc(words * sizeof(*direct));
    assert(image && direct);
    memset(image, 255, bytes);
    uint32_t blank_addr[32] = {0};
    for (unsigned y = 0; y < 32; y++)
        blank_addr[y] = PIN_OE;
    for (int pm = 0; pm < 2; pm++) {
        assert(h75_weighted_encode_scan_order(&d, &tlut, image, bytes, blank_addr,
                                              pm != 0, NULL, 0, direct, words) == H75_OK);
        for (unsigned p = 0; p < tp.active_bits; p++) {
            const size_t idx = pm ? (size_t)p * 32u * 192u : (size_t)p * 192u;
            const bool expect_bit = (((unsigned)tlut.channel[0][255] >> p) & 1u) != 0;
            assert((((direct[idx] >> ADDRESS_P0_R1) & 1u) != 0) == expect_bit);
        }
    }
    /* Mismatched untrimmed LUT is rejected when auto_trim_dark is enabled. */
    tlut.active_bits = 11;
    assert(h75_weighted_encode_scan_order(&d, &tlut, image, bytes, blank_addr,
                                          true, NULL, 0, direct, words) == H75_INVALID);
    free(direct);
    free(image);
}

static uint32_t pack_rgb10a2(uint32_t r, uint32_t g, uint32_t b, uint32_t a) {
    return (r & 0x3FFu) | ((g & 0x3FFu) << 10) | ((b & 0x3FFu) << 20) | ((a & 0x3u) << 30);
}

static void rgb10a2(void) {
    hub75_display_t d = config();
    d.width = 64; d.panel_width = 64; d.num_chains = 1;
    d.panel_height = 64; d.num_ports = 1; d.height = 64;
    d.stride = 4; d.pwm_bits = 11; d.pwm_lsb_ns = 130;
    d.color_curve = H75_COLOR_CIE; d.brightness = 64;

    h75_weighted_lut10 lut10;
    assert(h75_weighted_lut10_build(&d, &lut10) == H75_OK);
    assert(lut10.pwm_bits == 11 && lut10.active_bits == 11);
    assert(lut10.channel[0][0] == 0);
    assert(lut10.channel[0][1023] == 516);
    /* Verify monotonicity and significantly finer PWM coverage than 8-bit (>450 vs 211). */
    bool seen[2048] = {0};
    unsigned unique = 0;
    for (unsigned i = 0; i < 1024; i++) {
        uint16_t v = lut10.channel[0][i];
        assert(v <= 2047);
        assert(lut10.channel[1][i] == v && lut10.channel[2][i] == v);
        if (i > 0) assert(v >= lut10.channel[0][i - 1]);
        if (!seen[v]) { seen[v] = true; unique++; }
    }
    assert(unique >= 450);

    /* Encode 10-bit image with distinct sub-8-bit values across channels and panel orders. */
    size_t words = 0;
    assert(h75_weighted_word_count(&d, &words) == H75_OK);
    const size_t pixels = (size_t)d.width * d.height;
    const size_t bytes = pixels * sizeof(uint32_t);
    uint32_t *img = calloc(pixels, sizeof(uint32_t));
    uint32_t *out_plain = calloc(words, sizeof(uint32_t));
    uint32_t *out_scan = calloc(words, sizeof(uint32_t));
    assert(img && out_plain && out_scan);

    /* Pixel (0, 0) -> upper half; pixel (0, 32) -> lower half. */
    img[0] = pack_rgb10a2(501, 703, 917, 3);
    img[32u * d.width] = pack_rgb10a2(125, 250, 1023, 2);
    uint32_t blank_addr[32];
    for (unsigned y = 0; y < 32; y++)
        blank_addr[y] = PIN_OE;

    static const uint8_t source[6][3] = {
        {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
    };
    const uint32_t ch_top[3] = {501, 703, 917};
    const uint32_t ch_bot[3] = {125, 250, 1023};
    const uint8_t pins_top[3] = {ADDRESS_P0_R1, ADDRESS_P0_G1, ADDRESS_P0_B1};
    const uint8_t pins_bot[3] = {ADDRESS_P0_R2, ADDRESS_P0_G2, ADDRESS_P0_B2};

    for (unsigned order = 0; order < 6; order++) {
        d.panel_order = (panel_order_t)order;
        assert(h75_weighted_encode_rgb10a2(&d, &lut10, img, bytes, NULL, 0,
                                           out_plain, words) == H75_OK);
        for (int pm = 0; pm < 2; pm++) {
            assert(h75_weighted_encode_scan_order_rgb10a2(
                       &d, &lut10, img, bytes, blank_addr, pm != 0,
                       NULL, 0, out_scan, words) == H75_OK);
            for (unsigned p = 0; p < 11; p++) {
                const size_t idx_plain = (size_t)p * 32u * d.width;
                const size_t idx_scan = pm ? idx_plain : (size_t)p * d.width;
                assert((out_plain[idx_plain] | PIN_OE) == out_scan[idx_scan]);
                for (unsigned wire = 0; wire < 3; wire++) {
                    const unsigned ch = source[order][wire];
                    const bool exp_top = ((lut10.channel[ch][ch_top[ch]] >> p) & 1u) != 0;
                    const bool exp_bot = ((lut10.channel[ch][ch_bot[ch]] >> p) & 1u) != 0;
                    assert((((out_plain[idx_plain] >> pins_top[wire]) & 1u) != 0) == exp_top);
                    assert((((out_plain[idx_plain] >> pins_bot[wire]) & 1u) != 0) == exp_bot);
                }
            }
        }
    }

    /* Spatial dithering path and stride!=4 / mismatched LUT rejection. */
    d.panel_order = PANEL_RGB;
    d.dither = 3.0f;
    int8_t *offsets = malloc(pixels * 3);
    assert(offsets);
    assert(h75_weighted_spatial_build(&d, offsets, pixels * 3) == H75_OK);
    assert(h75_weighted_encode_scan_order_rgb10a2(
               &d, &lut10, img, bytes, blank_addr, true,
               offsets, pixels * 3, out_scan, words) == H75_OK);

    d.stride = 3;
    assert(h75_weighted_encode_rgb10a2(&d, &lut10, img, bytes, NULL, 0,
                                       out_plain, words) == H75_INVALID);
    d.stride = 4;
    lut10.channel[0][10] = 2048;
    assert(h75_weighted_encode_rgb10a2(&d, &lut10, img, bytes, NULL, 0,
                                       out_plain, words) == H75_INVALID);

    free(offsets);
    free(out_scan);
    free(out_plain);
    free(img);
}

int main(void) {
    curves(); layout(); spatial(); single_bits(); invalid(); scan_order(); plane_slices(); auto_trim(); rgb10a2();
    puts("Weighted BCM LUT/plane tests passed (no GPIO).");
    return 0;
}
