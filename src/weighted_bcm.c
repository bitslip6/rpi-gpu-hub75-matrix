#include "weighted_bcm.h"
#include "rpihub75.h" /* same compile-time GPIO wiring as the legacy encoder */
#include <math.h>

static bool valid_bits(uint32_t bits) {
    return bits >= 1 && bits <= 11;
}

/* Hardware-calibrated Pi 5 PCIe->RP1 RIO row-shift model: ~80 ns/pixel +
 * ~500 ns step handshake overhead (calibrated against 192x192 3x3 hardware:
 * 8-bit trimmed ~4.10 ms active + 0.15 ms pause = 235 Hz; 11-bit ~11.7 ms).
 * Uses the exact slice list from h75_weighted_build_plane_slices() so standard
 * and --video-record schedules share one cycle-time model. */
static double estimate_cycle_ns(uint32_t bits, uint32_t lsb_ns,
                                uint32_t width, uint32_t rows,
                                bool video_record) {
    h75_weighted_plane_slice slices[H75_WEIGHTED_MAX_PLANE_SWEEPS];
    uint32_t count = 0;
    if (h75_weighted_build_plane_slices(bits, lsb_ns, width, video_record,
                                        slices, &count) != H75_OK)
        return 0.0;
    const double t_shift = (double)width * 80.0;
    double per_row = 0.0;
    for (uint32_t i = 0; i < count; i++) {
        const double dur = (double)slices[i].duration_ns;
        per_row += (dur > t_shift ? dur : t_shift) + 500.0;
    }
    return (double)rows * per_row;
}

static uint32_t ns_to_us_clamped(double ns) {
    if (!(ns > 0.0))
        return 0u;
    double us = floor(ns / 1000.0 + 0.5);
    if (us < 1.0)
        return 1u;
    if (us >= (double)UINT32_MAX)
        return UINT32_MAX;
    return (uint32_t)us;
}

h75_status h75_weighted_compute_trim(const hub75_display_t *d,
                                     h75_weighted_trim_plan *plan) {
    if (!d || !plan || !valid_bits(d->pwm_bits) || d->brightness > 254)
        return H75_INVALID;
    *plan = (h75_weighted_trim_plan){0};

    const double drive = (double)d->brightness / 254.0;
    const uint32_t rows = d->panel_height / 2u;

    if (!d->auto_trim_dark) {
        const uint32_t max_pwm = (1u << d->pwm_bits) - 1u;
        plan->active_bits = d->pwm_bits;
        plan->effective_drive = (float)drive;
        uint32_t vmax = (uint32_t)floorf(
            fminf(1.0f, fmaxf(0.0f, plan->effective_drive)) * (float)max_pwm + 0.5f);
        plan->max_lut_value = vmax > max_pwm ? max_pwm : vmax;
        if (d->pwm_lsb_ns > 0 && d->width > 0 && rows > 0) {
            plan->est_cycle_us = ns_to_us_clamped(
                estimate_cycle_ns(d->pwm_bits, d->pwm_lsb_ns, d->width, rows, d->video_record));
        }
        return H75_OK;
    }

    if (!d->pwm_lsb_ns || !d->width || !rows)
        return H75_INVALID;

    if (d->brightness == 0) {
        plan->active_bits = 1u;
        plan->effective_drive = 0.0f;
        plan->max_lut_value = 0u;
        plan->est_cycle_us = ns_to_us_clamped(
            estimate_cycle_ns(1u, d->pwm_lsb_ns, d->width, rows, d->video_record));
        return H75_OK;
    }

    const double t_full = estimate_cycle_ns(d->pwm_bits, d->pwm_lsb_ns,
                                            d->width, rows, d->video_record);
    if (!(t_full > 0.0))
        return H75_INVALID;
    /* Visual average duty cycle divides on-time by total period (active scan +
     * blanked inter-frame pause), while est_cycle_us reports active scan time
     * for RT-throttle budget checks. */
    const double pause_ns = (double)d->frame_pause_us * 1000.0;
    const double t_full_period = t_full + pause_ns;

    const uint32_t full_max = (1u << d->pwm_bits) - 1u;
    const uint32_t min_active_bits = d->pwm_bits < 8u ? d->pwm_bits : 8u;
    uint32_t active_bits = d->pwm_bits;
    double eff_drive = drive;
    double t_active = t_full;

    for (uint32_t b = min_active_bits; b < d->pwm_bits; b++) {
        const double t_b = estimate_cycle_ns(b, d->pwm_lsb_ns, d->width, rows, d->video_record);
        const double v_exact = drive * (double)full_max * ((t_b + pause_ns) / t_full_period);
        const uint32_t max_b = (1u << b) - 1u;
        if (v_exact <= (double)max_b) {
            active_bits = b;
            eff_drive = v_exact / (double)max_b;
            t_active = t_b;
            break;
        }
    }

    if (eff_drive < 0.0)
        eff_drive = 0.0;
    if (eff_drive > 1.0)
        eff_drive = 1.0;

    const uint32_t max_pwm = (1u << active_bits) - 1u;
    plan->active_bits = active_bits;
    plan->effective_drive = (float)eff_drive;
    uint32_t vmax = (uint32_t)floorf(
        fminf(1.0f, fmaxf(0.0f, plan->effective_drive)) * (float)max_pwm + 0.5f);
    plan->max_lut_value = vmax > max_pwm ? max_pwm : vmax;
    plan->est_cycle_us = ns_to_us_clamped(t_active);
    return H75_OK;
}

static inline uint16_t eval_curve_pwm(const hub75_display_t *d, float input,
                                      float drive, uint32_t max_pwm_u) {
    float mapped;
    if (d->color_curve == H75_COLOR_CIE) {
        const float lightness = input * 100.0f;
        /* Exact CIE constants: epsilon=216/24389, kappa=24389/27.
         * The linear branch meets the cubic branch at L*=8. */
        if (lightness <= 8.0f) {
            mapped = lightness * (27.0f / 24389.0f);
        } else {
            const float t = (lightness + 16.0f) / 116.0f;
            mapped = t * t * t;
        }
    } else {
        mapped = powf(input, d->gamma);
    }
    const float scaled = fminf(1.0f, fmaxf(0.0f, mapped * drive)) * (float)max_pwm_u;
    uint32_t pwm_u = (uint32_t)floorf(scaled + 0.5f);
    if (pwm_u > max_pwm_u)
        pwm_u = max_pwm_u;
    return (uint16_t)pwm_u;
}

h75_status h75_weighted_lut_build(const hub75_display_t *d, h75_weighted_lut *lut) {
    if (!d || !lut || !valid_bits(d->pwm_bits) || d->brightness > 254 ||
        (d->color_curve != H75_COLOR_CIE && d->color_curve != H75_COLOR_GAMMA) ||
        !isfinite(d->gamma) || d->gamma <= 0.0f || d->gamma > 8.0f)
        return H75_INVALID;

    h75_weighted_trim_plan plan = {0};
    h75_status status = h75_weighted_compute_trim(d, &plan);
    if (status != H75_OK)
        return status;

    const uint32_t max_pwm_u = (1u << plan.active_bits) - 1u;
    const float drive = plan.effective_drive;
    lut->pwm_bits = d->pwm_bits;
    lut->active_bits = plan.active_bits;
    for (unsigned i = 0; i < 256; i++) {
        const uint16_t pwm = eval_curve_pwm(d, (float)i / 255.0f, drive, max_pwm_u);
        for (unsigned channel = 0; channel < 3; channel++)
            lut->channel[channel][i] = pwm;
    }
    return H75_OK;
}

h75_status h75_weighted_lut10_build(const hub75_display_t *d, h75_weighted_lut10 *lut) {
    if (!d || !lut || !valid_bits(d->pwm_bits) || d->brightness > 254 ||
        (d->color_curve != H75_COLOR_CIE && d->color_curve != H75_COLOR_GAMMA) ||
        !isfinite(d->gamma) || d->gamma <= 0.0f || d->gamma > 8.0f)
        return H75_INVALID;

    h75_weighted_trim_plan plan = {0};
    h75_status status = h75_weighted_compute_trim(d, &plan);
    if (status != H75_OK)
        return status;

    const uint32_t max_pwm_u = (1u << plan.active_bits) - 1u;
    const float drive = plan.effective_drive;
    lut->pwm_bits = d->pwm_bits;
    lut->active_bits = plan.active_bits;
    for (unsigned i = 0; i < 1024; i++) {
        const uint16_t pwm = eval_curve_pwm(d, (float)i / 1023.0f, drive, max_pwm_u);
        for (unsigned channel = 0; channel < 3; channel++)
            lut->channel[channel][i] = pwm;
    }
    return H75_OK;
}

static bool multiply_size(size_t a, size_t b, size_t *result) {
    if (a && b > SIZE_MAX / a)
        return false;
    *result = a * b;
    return true;
}

h75_status h75_weighted_word_count(const hub75_display_t *d, size_t *words) {
    if (!words)
        return H75_INVALID;
    *words = 0;
    if (!d || !valid_bits(d->pwm_bits) || !d->width || !d->panel_width ||
        d->num_ports < 1 || d->num_ports > 3 ||
        d->num_chains < 1 || d->num_chains > 16 ||
        (d->panel_height != 32 && d->panel_height != 64) ||
        (uint32_t)d->width != (uint32_t)d->panel_width * d->num_chains ||
        (uint32_t)d->height != (uint32_t)d->panel_height * d->num_ports ||
        (d->stride != 3 && d->stride != 4) ||
        (unsigned)d->panel_order > PANEL_BGR)
        return H75_INVALID;
#ifdef ADA_HAT
    /* This wiring only defines a real set of data pins for port 0. */
    if (d->num_ports != 1)
        return H75_UNSUPPORTED;
#endif
    uint32_t active_bits = d->pwm_bits;
    if (d->auto_trim_dark) {
        h75_weighted_trim_plan plan = {0};
        h75_status st = h75_weighted_compute_trim(d, &plan);
        if (st != H75_OK)
            return st;
        active_bits = plan.active_bits;
    }
    size_t count, bytes;
    if (!multiply_size(d->width, d->panel_height / 2u, &count) ||
        !multiply_size(count, active_bits, &count) ||
        !multiply_size(count, sizeof(uint32_t), &bytes))
        return H75_INVALID;
    *words = count;
    return H75_OK;
}

h75_status h75_weighted_spatial_build(const hub75_display_t *d,
                                      int8_t *offsets, size_t offset_bytes) {
    size_t words, pixels, bytes;
    h75_status status = h75_weighted_word_count(d, &words);
    if (status != H75_OK) return status;
    if (!offsets || !isfinite(d->dither) || d->dither < 0.f || d->dither > 10.f ||
        !multiply_size(d->width, d->height, &pixels) ||
        !multiply_size(pixels, 3, &bytes) || offset_bytes < bytes)
        return H75_INVALID;
    int8_t amplitudes[64];
    for (unsigned i = 0; i < 64; ++i)
        amplitudes[i] = (int8_t)((float)((int)i - 31) * (d->dither / 31.f) + .5f);
    for (uint32_t y = 0; y < d->height; ++y) {
        for (uint32_t x = 0; x < d->width; ++x) {
            /* Same fixed coordinate hash and channel decorrelation as
             * dither_spatial_hash_low(); compute only when cache is rebuilt. */
            uint32_t hash = x * 0x9E3779B1u ^ (y + 0x7F4A7C15u);
            hash ^= hash >> 16; hash *= 0x7FEB352Du;
            hash ^= hash >> 15; hash *= 0x846CA68Bu;
            hash ^= hash >> 16;
            const size_t pixel = ((size_t)y * d->width + x) * 3;
            for (unsigned c = 0; c < 3; ++c)
                offsets[pixel + c] = amplitudes[(hash >> (c * 6)) & 63u];
        }
    }
    return H75_OK;
}

static h75_status validate_encode(const hub75_display_t *d, const h75_weighted_lut *lut,
                                  const uint8_t *image, size_t image_bytes,
                                  uint32_t *output, size_t output_words) {
    size_t words, pixels, bytes;
    h75_status status = h75_weighted_word_count(d, &words);
    if (status != H75_OK)
        return status;
    uint32_t expected_active = d->pwm_bits;
    if (d->auto_trim_dark) {
        h75_weighted_trim_plan plan = {0};
        status = h75_weighted_compute_trim(d, &plan);
        if (status != H75_OK)
            return status;
        expected_active = plan.active_bits;
    }
    if (!lut || !image || !output || lut->pwm_bits != d->pwm_bits)
        return H75_INVALID;
    const uint32_t lut_active = lut->active_bits ? lut->active_bits : lut->pwm_bits;
    if (lut_active != expected_active || !valid_bits(lut_active) ||
        !multiply_size(d->width, d->height, &pixels) ||
        !multiply_size(pixels, d->stride, &bytes) ||
        image_bytes < bytes || output_words < words)
        return H75_INVALID;
    const uint32_t max_pwm = (1u << expected_active) - 1u;
    for (unsigned c = 0; c < 3; c++)
        for (unsigned i = 0; i < 256; i++)
            if (lut->channel[c][i] > max_pwm)
                return H75_INVALID;

    return H75_OK;
}

/* Specialize both entry points: disabled mode retains the original hot loop,
 * with no per-channel dither branch, scratch allocation or extra image pass. */
static inline __attribute__((always_inline))
void encode_pixels(const hub75_display_t *d, const h75_weighted_lut *lut,
                    const uint8_t *image, uint32_t *output,
                    const int8_t *offsets, bool spatial,
                    const uint32_t *blank_addresses, bool scan_order,
                    bool plane_major) {
    /* source[order][wire] matches legacy build_idx_remap(), including the
     * non-self-inverse GBR/BRG permutations. No shared mutable LUT cache. */
    static const uint8_t source[6][3] = {
        {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
    };
    static const uint8_t pin[3][2][3] = {
        {{ADDRESS_P0_R1, ADDRESS_P0_G1, ADDRESS_P0_B1},
         {ADDRESS_P0_R2, ADDRESS_P0_G2, ADDRESS_P0_B2}},
        {{ADDRESS_P1_R1, ADDRESS_P1_G1, ADDRESS_P1_B1},
         {ADDRESS_P1_R2, ADDRESS_P1_G2, ADDRESS_P1_B2}},
        {{ADDRESS_P2_R1, ADDRESS_P2_G1, ADDRESS_P2_B1},
         {ADDRESS_P2_R2, ADDRESS_P2_G2, ADDRESS_P2_B2}}
    };
    const size_t rows = d->panel_height / 2u;
    const size_t bits = lut->active_bits ? lut->active_bits : lut->pwm_bits;
    const size_t plane_words = rows * d->width;
    const size_t row_words = bits * d->width;
    for (size_t y = 0; y < rows; y++) {
        const uint32_t prefix = scan_order ? blank_addresses[y] : 0u;
        for (size_t x = 0; x < d->width; x++) {
            uint32_t packed[11] = {0};
            for (unsigned port = 0; port < d->num_ports; port++) {
                for (unsigned half = 0; half < 2; half++) {
                    const size_t image_y = (size_t)port * d->panel_height + half * rows + y;
                    const size_t pixel_index = image_y * d->width + x;
                    const uint8_t *pixel = image + pixel_index * d->stride;
                    for (unsigned wire = 0; wire < 3; wire++) {
                        const unsigned channel = source[d->panel_order][wire];
                        unsigned input = pixel[channel];
                        if (spatial && input < 80) {
                            int adjusted = (int)input + offsets[pixel_index * 3 + channel];
                            input = (unsigned)(adjusted < 0 ? 0 : adjusted > 254 ? 254 : adjusted);
                        }
                        const uint16_t value = lut->channel[channel][input];
                        const uint32_t mask = 1u << pin[port][half][wire];
                        for (unsigned plane = 0; plane < bits; plane++)
                            if (value & (1u << plane))
                                packed[plane] |= mask;
                    }
                }
            }
            if (!scan_order || plane_major) {
                for (unsigned plane = 0; plane < bits; plane++)
                    output[plane * plane_words + y * d->width + x] = packed[plane] | prefix;
            } else {
                for (unsigned plane = 0; plane < bits; plane++)
                    output[y * row_words + plane * d->width + x] = packed[plane] | prefix;
            }
        }
    }
}

h75_status h75_weighted_encode(const hub75_display_t *d, const h75_weighted_lut *lut,
                               const uint8_t *image, size_t image_bytes,
                               uint32_t *output, size_t output_words) {
    h75_status status = validate_encode(d, lut, image, image_bytes, output, output_words);
    if (status != H75_OK) return status;
    encode_pixels(d, lut, image, output, NULL, false, NULL, false, true);
    return H75_OK;
}

h75_status h75_weighted_encode_spatial(const hub75_display_t *d, const h75_weighted_lut *lut,
                                      const uint8_t *image, size_t image_bytes,
                                      uint32_t *output, size_t output_words,
                                      const int8_t *offsets, size_t offset_bytes) {
    h75_status status = validate_encode(d, lut, image, image_bytes, output, output_words);
    if (status != H75_OK) return status;
    size_t pixels, bytes;
    if (!offsets || !multiply_size(d->width, d->height, &pixels) ||
        !multiply_size(pixels, 3, &bytes) || offset_bytes < bytes)
        return H75_INVALID;
    encode_pixels(d, lut, image, output, offsets, true, NULL, false, true);
    return H75_OK;
}

h75_status h75_weighted_encode_scan_order(const hub75_display_t *d, const h75_weighted_lut *lut,
                                          const uint8_t *image, size_t image_bytes,
                                          const uint32_t *blank_addresses, bool plane_major,
                                          const int8_t *offsets, size_t offset_bytes,
                                          uint32_t *output, size_t output_words) {
    h75_status status = validate_encode(d, lut, image, image_bytes, output, output_words);
    if (status != H75_OK) return status;
    if (!blank_addresses)
        return H75_INVALID;
    const size_t rows = d->panel_height / 2u;
    for (size_t y = 0; y < rows; y++) {
        if ((blank_addresses[y] & (uint32_t)MASK_DATA) != 0u ||
            (blank_addresses[y] & (uint32_t)MASK_CTRL) != (uint32_t)PIN_OE)
            return H75_INVALID;
    }
    if (offsets) {
        size_t pixels, bytes;
        if (!multiply_size(d->width, d->height, &pixels) ||
            !multiply_size(pixels, 3, &bytes) || offset_bytes < bytes)
            return H75_INVALID;
        if (plane_major)
            encode_pixels(d, lut, image, output, offsets, true, blank_addresses, true, true);
        else
            encode_pixels(d, lut, image, output, offsets, true, blank_addresses, true, false);
    } else {
        if (plane_major)
            encode_pixels(d, lut, image, output, NULL, false, blank_addresses, true, true);
        else
            encode_pixels(d, lut, image, output, NULL, false, blank_addresses, true, false);
    }
    return H75_OK;
}

static h75_status validate_encode_rgb10a2(const hub75_display_t *d, const h75_weighted_lut10 *lut,
                                          const uint32_t *image, size_t image_bytes,
                                          uint32_t *output, size_t output_words) {
    size_t words, pixels, bytes;
    h75_status status = h75_weighted_word_count(d, &words);
    if (status != H75_OK)
        return status;
    if (d->stride != 4)
        return H75_INVALID;
    uint32_t expected_active = d->pwm_bits;
    if (d->auto_trim_dark) {
        h75_weighted_trim_plan plan = {0};
        status = h75_weighted_compute_trim(d, &plan);
        if (status != H75_OK)
            return status;
        expected_active = plan.active_bits;
    }
    if (!lut || !image || !output || lut->pwm_bits != d->pwm_bits)
        return H75_INVALID;
    const uint32_t lut_active = lut->active_bits ? lut->active_bits : lut->pwm_bits;
    if (lut_active != expected_active || !valid_bits(lut_active) ||
        !multiply_size(d->width, d->height, &pixels) ||
        !multiply_size(pixels, sizeof(uint32_t), &bytes) ||
        image_bytes < bytes || output_words < words)
        return H75_INVALID;
    const uint32_t max_pwm = (1u << expected_active) - 1u;
    for (unsigned c = 0; c < 3; c++)
        for (unsigned i = 0; i < 1024; i++)
            if (lut->channel[c][i] > max_pwm)
                return H75_INVALID;

    return H75_OK;
}

static inline __attribute__((always_inline))
void encode_pixels_rgb10a2(const hub75_display_t *d, const h75_weighted_lut10 *lut,
                           const uint32_t *image, uint32_t *output,
                           const int8_t *offsets, bool spatial,
                           const uint32_t *blank_addresses, bool scan_order,
                           bool plane_major) {
    static const uint8_t source[6][3] = {
        {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
    };
    static const uint8_t pin[3][2][3] = {
        {{ADDRESS_P0_R1, ADDRESS_P0_G1, ADDRESS_P0_B1},
         {ADDRESS_P0_R2, ADDRESS_P0_G2, ADDRESS_P0_B2}},
        {{ADDRESS_P1_R1, ADDRESS_P1_G1, ADDRESS_P1_B1},
         {ADDRESS_P1_R2, ADDRESS_P1_G2, ADDRESS_P1_B2}},
        {{ADDRESS_P2_R1, ADDRESS_P2_G1, ADDRESS_P2_B1},
         {ADDRESS_P2_R2, ADDRESS_P2_G2, ADDRESS_P2_B2}}
    };
    const size_t rows = d->panel_height / 2u;
    const size_t bits = lut->active_bits ? lut->active_bits : lut->pwm_bits;
    const size_t plane_words = rows * d->width;
    const size_t row_words = bits * d->width;
    for (size_t y = 0; y < rows; y++) {
        const uint32_t prefix = scan_order ? blank_addresses[y] : 0u;
        for (size_t x = 0; x < d->width; x++) {
            uint32_t packed[11] = {0};
            for (unsigned port = 0; port < d->num_ports; port++) {
                for (unsigned half = 0; half < 2; half++) {
                    const size_t image_y = (size_t)port * d->panel_height + half * rows + y;
                    const size_t pixel_index = image_y * d->width + x;
                    const uint32_t px = image[pixel_index];
                    for (unsigned wire = 0; wire < 3; wire++) {
                        const unsigned channel = source[d->panel_order][wire];
                        unsigned input = (px >> (channel * 10u)) & 0x3FFu;
                        if (spatial && input < 320u) {
                            int adjusted = (int)input + (int)offsets[pixel_index * 3 + channel] * 4;
                            input = (unsigned)(adjusted < 0 ? 0 : adjusted > 1023 ? 1023 : adjusted);
                        }
                        const uint16_t value = lut->channel[channel][input];
                        const uint32_t mask = 1u << pin[port][half][wire];
                        for (unsigned plane = 0; plane < bits; plane++)
                            if (value & (1u << plane))
                                packed[plane] |= mask;
                    }
                }
            }
            if (!scan_order || plane_major) {
                for (unsigned plane = 0; plane < bits; plane++)
                    output[plane * plane_words + y * d->width + x] = packed[plane] | prefix;
            } else {
                for (unsigned plane = 0; plane < bits; plane++)
                    output[y * row_words + plane * d->width + x] = packed[plane] | prefix;
            }
        }
    }
}

h75_status h75_weighted_encode_rgb10a2(const hub75_display_t *d, const h75_weighted_lut10 *lut,
                                       const uint32_t *image, size_t image_bytes,
                                       const int8_t *offsets, size_t offset_bytes,
                                       uint32_t *output, size_t output_words) {
    h75_status status = validate_encode_rgb10a2(d, lut, image, image_bytes, output, output_words);
    if (status != H75_OK) return status;
    if (offsets) {
        size_t pixels, bytes;
        if (!multiply_size(d->width, d->height, &pixels) ||
            !multiply_size(pixels, 3, &bytes) || offset_bytes < bytes)
            return H75_INVALID;
        encode_pixels_rgb10a2(d, lut, image, output, offsets, true, NULL, false, true);
    } else {
        encode_pixels_rgb10a2(d, lut, image, output, NULL, false, NULL, false, true);
    }
    return H75_OK;
}

h75_status h75_weighted_encode_scan_order_rgb10a2(const hub75_display_t *d,
                                                  const h75_weighted_lut10 *lut,
                                                  const uint32_t *image, size_t image_bytes,
                                                  const uint32_t *blank_addresses,
                                                  bool plane_major,
                                                  const int8_t *offsets, size_t offset_bytes,
                                                  uint32_t *output, size_t output_words) {
    h75_status status = validate_encode_rgb10a2(d, lut, image, image_bytes, output, output_words);
    if (status != H75_OK) return status;
    if (!blank_addresses)
        return H75_INVALID;
    const size_t rows = d->panel_height / 2u;
    for (size_t y = 0; y < rows; y++) {
        if ((blank_addresses[y] & (uint32_t)MASK_DATA) != 0u ||
            (blank_addresses[y] & (uint32_t)MASK_CTRL) != (uint32_t)PIN_OE)
            return H75_INVALID;
    }
    if (offsets) {
        size_t pixels, bytes;
        if (!multiply_size(d->width, d->height, &pixels) ||
            !multiply_size(pixels, 3, &bytes) || offset_bytes < bytes)
            return H75_INVALID;
        if (plane_major)
            encode_pixels_rgb10a2(d, lut, image, output, offsets, true, blank_addresses, true, true);
        else
            encode_pixels_rgb10a2(d, lut, image, output, offsets, true, blank_addresses, true, false);
    } else {
        if (plane_major)
            encode_pixels_rgb10a2(d, lut, image, output, NULL, false, blank_addresses, true, true);
        else
            encode_pixels_rgb10a2(d, lut, image, output, NULL, false, blank_addresses, true, false);
    }
    return H75_OK;
}

h75_status h75_weighted_build_plane_slices(uint32_t bits, uint32_t lsb_ns,
                                           uint32_t width, bool video_record,
                                           h75_weighted_plane_slice *slices,
                                           uint32_t *count_out) {
    if (!slices || !count_out || !valid_bits(bits) || !lsb_ns || !width)
        return H75_INVALID;
    if (!video_record) {
        for (uint32_t p = 0; p < bits; p++) {
            slices[p] = (h75_weighted_plane_slice){
                .plane = (uint8_t)p,
                .duration_ns = (uint64_t)lsb_ns << p
            };
        }
        *count_out = bits;
        return H75_OK;
    }

    /* Scale the minimum split-slice duration by chain width (~112 ns/pixel RIO
     * PCIe shift on Pi 5 + burst/handshake margin) so split sub-sweeps stay
     * fully shift-overlapped instead of spilling into blank time. Cap max splits
     * at 16x so total plane sweeps stay <= H75_WEIGHTED_MAX_PLANE_SWEEPS (37). */
    const uint64_t split_floor_ns = (uint64_t)width * 130ULL + 4000ULL;
    uint32_t split_base = 0;
    while (split_base + 1u < bits && ((uint64_t)lsb_ns << split_base) < split_floor_ns)
        split_base++;
    if (bits > split_base + 5u)
        split_base = bits - 5u;

    const uint32_t num_subframes = 1u << (bits - 1u - split_base);
    if (num_subframes == 1u) {
        for (uint32_t p = 0; p < bits; p++) {
            slices[p] = (h75_weighted_plane_slice){
                .plane = (uint8_t)p,
                .duration_ns = (uint64_t)lsb_ns << p
            };
        }
        *count_out = bits;
        return H75_OK;
    }

    /* Binary-tree sub-frame interleaving: every sub-frame sf in [0..M-1] gets
     * one slice of MSB (bits-1) plus one slice of plane (bits-2-ctz(~sf)) of
     * identical weight (1 << split_base), except the final sub-frame (sf=M-1)
     * which pairs MSB with all unsplit low planes 0..split_base-1 (weight
     * (1 << split_base) - 1). Every sub-frame emits equal light (W*2 vs W*2-1)
     * and every plane's slice durations sum EXACTLY to lsb_ns << plane. */
    const uint64_t slice_ns = (uint64_t)lsb_ns << split_base;
    uint32_t n = 0;
    for (uint32_t sf = 0; sf < num_subframes; sf++) {
        slices[n++] = (h75_weighted_plane_slice){
            .plane = (uint8_t)(bits - 1u),
            .duration_ns = slice_ns
        };
        if (sf == num_subframes - 1u) {
            for (uint32_t p = 0; p < split_base; p++) {
                slices[n++] = (h75_weighted_plane_slice){
                    .plane = (uint8_t)p,
                    .duration_ns = (uint64_t)lsb_ns << p
                };
            }
        } else {
            uint32_t z = 0;
            uint32_t v = sf;
            while (v & 1u) {
                z++;
                v >>= 1;
            }
            slices[n++] = (h75_weighted_plane_slice){
                .plane = (uint8_t)(bits - 2u - z),
                .duration_ns = slice_ns
            };
        }
    }
    *count_out = n;
    return H75_OK;
}
