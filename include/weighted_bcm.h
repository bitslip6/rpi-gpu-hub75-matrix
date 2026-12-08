#ifndef H75_WEIGHTED_BCM_H
#define H75_WEIGHTED_BCM_H

#include <stddef.h>
#include "hub75_runtime.h"

/* Caller-owned, immutable during encoding. No globals, allocations or GPIO I/O.
 * Rebuild when pwm_bits, color_curve, gamma, brightness or auto_trim_dark changes.
 * Each logical channel has its own byte -> final-precision PWM table. */
typedef struct {
    uint32_t pwm_bits;
    uint32_t active_bits;     /* 1..pwm_bits; equals pwm_bits unless auto_trim_dark trimmed upper planes */
    uint16_t channel[3][256]; /* logical R, G, B; values <= (1 << active_bits)-1 */
} h75_weighted_lut;

/* 10-bit perceptual input -> final-precision PWM LUT (6 KiB, fits in L1D).
 * Used for GL_RGB10_A2 (GL_UNSIGNED_INT_2_10_10_10_REV) shader frames so
 * 11-bit weighted BCM receives true 10-bit CIE/gamma gradations without an
 * intermediate 8-bit quantization step. */
typedef struct {
    uint32_t pwm_bits;
    uint32_t active_bits;      /* 1..pwm_bits */
    uint16_t channel[3][1024]; /* logical R, G, B; values <= (1 << active_bits)-1 */
} h75_weighted_lut10;

/* h75_weighted_trim_plan is declared in hub75_runtime.h (included above). */

/* Compute active_bits, duty-compensated drive, max LUT value and estimated
 * Pi 5 active scan cycle duration (~80 ns/pixel shift + 500 ns/step handshake,
 * with frame_pause_us included in total duty-cycle period compensation).
 * Shared single source of truth across LUT, encoder, RIO scanner, PIO OE,
 * and RT pause threshold validation. */
h75_status h75_weighted_compute_trim(const hub75_display_t *display,
                                     h75_weighted_trim_plan *plan);

/* Uses pwm_bits, color_curve, gamma and brightness from display (plus
 * pwm_lsb_ns, width, panel_height, video_record when auto_trim_dark is true).
 * CIE interprets byte/255 as normalized perceptual L* (inverse CIE L*).
 * GAMMA uses powf(byte/255, gamma). Brightness is linear drive * effective_drive
 * AFTER the curve; clamp and round (nearest, ties up) only at PWM precision.
 * Tone mapping, jitter and dithering do not affect LUT construction. */
h75_status h75_weighted_lut_build(const hub75_display_t *display, h75_weighted_lut *lut);
h75_status h75_weighted_lut10_build(const hub75_display_t *display, h75_weighted_lut10 *lut);

/* Geometry: width=panel_width*num_chains; height=panel_height*num_ports;
 * 1..3 ports, 1..16 chains, 32/64-row panels, stride 3 (RGB) or 4 (RGBA).
 * Returns active_bits * (panel_height/2) * width uint32_t words, checked for
 * size_t overflow. No equal-slot alignment requirement is imposed here. */
h75_status h75_weighted_word_count(const hub75_display_t *display, size_t *words);

/* Input is tightly packed, already image/panel-mapped RGB(A), with logical
 * port images stacked vertically and chained panels laid out left-to-right.
 * Alpha is ignored, as in the legacy encoder. Image mapping/panel calibration
 * may be done by existing preprocessing before this call; no curve is applied
 * to an intermediate 8-bit image here. No input or display state is mutated.
 * Output: [plane LSB first][scanned row][x], containing DATA bits ONLY.
 * LUT must match pwm_bits and contain in-range values. Buffers must not overlap.
 * Byte/word capacities are checked before any output is written. */
h75_status h75_weighted_encode(const hub75_display_t *display,
                               const h75_weighted_lut *lut,
                               const uint8_t *image, size_t image_bytes,
                               uint32_t *output, size_t output_words);

/* Optional fixed spatial pattern, caller-owned RGB int8 offsets (3*width*height
 * bytes). Build once per geometry/strength change using dither in [0,10]. The
 * coordinate hash and dark-pixel cutoff match legacy spatial dithering; no
 * frame number/random state is used. No allocation or GPIO access occurs. */
h75_status h75_weighted_spatial_build(const hub75_display_t *display,
                                      int8_t *offsets, size_t offset_bytes);

/* Fused spatial variant of encode: applies cached offsets to source channels
 * below 80 (clamped 0..254), then uses the final-precision PWM LUT. Source pixels,
 * alpha, LUT and offsets are never modified. The plain encode above retains its
 * original non-dithered behavior regardless of display->dither. */
h75_status h75_weighted_encode_spatial(const hub75_display_t *display,
                                      const h75_weighted_lut *lut,
                                      const uint8_t *image, size_t image_bytes,
                                      uint32_t *output, size_t output_words,
                                      const int8_t *offsets, size_t offset_bytes);

/* Fused scan-order encoder: writes GPIO words directly in scanner order
 * (row-major [row][plane][x] or plane-major [plane][row][x]) with each row's
 * precomputed blank_addresses[row] prefix (preserved | address[row] | PIN_OE)
 * already OR'd in. Optional spatial offsets (NULL disables spatial dither).
 * Eliminates consumer-side transpose/staging on the GPIO scanner core. */
h75_status h75_weighted_encode_scan_order(const hub75_display_t *display,
                                          const h75_weighted_lut *lut,
                                          const uint8_t *image, size_t image_bytes,
                                          const uint32_t *blank_addresses,
                                          bool plane_major,
                                          const int8_t *offsets, size_t offset_bytes,
                                          uint32_t *output, size_t output_words);

/* 10-bit RGB10_A2 (GL_UNSIGNED_INT_2_10_10_10_REV: R=bits 0..9, G=10..19,
 * B=20..29, A=30..31) weighted BCM encoders. Requires display->stride == 4.
 * Optional spatial offsets (NULL disables spatial dither) apply the same
 * dark-region threshold (<320/1023) and scaled +/-4*offset strength as 8-bit. */
h75_status h75_weighted_encode_rgb10a2(const hub75_display_t *display,
                                       const h75_weighted_lut10 *lut,
                                       const uint32_t *image, size_t image_bytes,
                                       const int8_t *offsets, size_t offset_bytes,
                                       uint32_t *output, size_t output_words);

h75_status h75_weighted_encode_scan_order_rgb10a2(const hub75_display_t *display,
                                                  const h75_weighted_lut10 *lut,
                                                  const uint32_t *image, size_t image_bytes,
                                                  const uint32_t *blank_addresses,
                                                  bool plane_major,
                                                  const int8_t *offsets, size_t offset_bytes,
                                                  uint32_t *output, size_t output_words);

enum {
    /* 11-bit video_record splits MSB up to 16x: 16+8+4+2+1+6 = 37 plane sweeps. */
    H75_WEIGHTED_MAX_PLANE_SWEEPS = 37u,
    H75_WEIGHTED_MAX_SCHEDULE_STEPS = 32u * H75_WEIGHTED_MAX_PLANE_SWEEPS
};

typedef struct {
    uint8_t plane;        /* source bitplane index 0..bits-1 */
    uint64_t duration_ns; /* exact exposure duration in nanoseconds */
} h75_weighted_plane_slice;

/* Build the plane-sweep sequence for one full weighted BCM cycle.
 * video_record == false: returns `bits` slices (plane 0..bits-1, lsb_ns << p).
 * video_record == true: splits long MSB planes whose slice duration meets the
 * width-scaled row-shift overlap floor (width * 130 ns + 4000 ns, up to 16x)
 * into evenly-interleaved sub-frames so emitted light is uniform across the
 * frame without spilling shifting into blank time. Shared by both the CPU3 RIO
 * scanner and the RP1 PIO OE table. */
h75_status h75_weighted_build_plane_slices(uint32_t bits, uint32_t lsb_ns,
                                           uint32_t width, bool video_record,
                                           h75_weighted_plane_slice *slices,
                                           uint32_t *count_out);

#endif
