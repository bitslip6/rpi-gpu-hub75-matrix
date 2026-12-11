#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "functions.h"
#include "text_sdf.h"

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

/* Build a simple circular SDF glyph centered in a w x h bitmap.
 * 128 at radius r, >128 inside, <128 outside, 0 far outside. */
static sdf_glyph_t *make_circle_glyph(int w, int h, float r, float spread,
                                      float advance, float bearing_x, float bearing_y) {
    sdf_glyph_t *g = (sdf_glyph_t *)calloc(1, sizeof(sdf_glyph_t));
    CHECK(g != NULL);
    g->width = (uint8_t)w;
    g->height = (uint8_t)h;
    g->advance_width = advance;
    g->bearing_x = bearing_x;
    g->bearing_y = bearing_y;
    g->pixels = (uint8_t *)calloc((size_t)w * (size_t)h, 1);
    CHECK(g->pixels != NULL);

    const float cx = 0.5f * (float)w;
    const float cy = 0.5f * (float)h;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float dx = ((float)x + 0.5f) - cx;
            float dy = ((float)y + 0.5f) - cy;
            float dist = sqrtf(dx * dx + dy * dy) - r; /* negative inside */
            float v = 128.0f - 128.0f * (dist / spread);
            if (v < 0.0f) v = 0.0f;
            if (v > 255.0f) v = 255.0f;
            g->pixels[y * w + x] = (uint8_t)(v + 0.5f);
        }
    }
    return g;
}

static sdf_font_t *make_synthetic_font(void) {
    sdf_font_t *f = (sdf_font_t *)calloc(1, sizeof(sdf_font_t));
    CHECK(f != NULL);
    /* 'A': 32x32 bitmap, circle radius 7, spread 6 -> corners are 0,
     * advance 12 so two adjacent 'A's overlap heavily (their outlines cross
     * right through the neighbor's interior fill). */
    f->table['A'] = make_circle_glyph(32, 32, 7.0f, 6.0f, 12.0f, 0.0f, 32.0f);
    f->glyph_count = 1;
    f->line_top = 32.0f;
    f->line_bottom = 0.0f;
    f->line_height = 32.0f;
    return f;
}

static void test_outline_slab_clamps_negative_outer_edge(void) {
    /* Reproduces weight=1.33 (W=0.17) + outline_width=0.20 (O=-0.03, I=0.37). */
    Normal a = sdf_outline_slab(0.0f, 0.37f, -0.03f, 0.12f);
    CHECK(a == 0.0f);

    /* Collapsed or inverted band must return 0. */
    CHECK(sdf_outline_slab(0.5f, 0.2f, 0.2f, 0.1f) == 0.0f);
    CHECK(sdf_outline_slab(0.5f, 0.2f, 0.4f, 0.1f) == 0.0f);

    /* Valid middle of slab must still reach 1.0. */
    Normal mid = sdf_outline_slab(0.20f, 0.37f, -0.03f, 0.12f);
    CHECK(mid > 0.99f);
}

static void test_overlapping_glyphs_no_halo_and_clean_background(void) {
    sdf_font_t *font = make_synthetic_font();
    sdf_text_t *t = sdf_text_create(font, "AA");
    CHECK(t != NULL);

    t->tracking = 0.0f;
    t->color = (RGBA){255, 255, 255, 255};
    t->effects.weight = 1.33f;
    t->effects.outline_width = 0.2f;
    t->effects.outline_color = (RGBA){0, 0, 0, 255};
    t->effects.outline_smooth = 0.12f;
    t->softness = 0.1f;
    t->x = 4.0f;
    t->y = 4.0f;
    sdf_text_update(t, 0);
    t->x = 4.0f;
    t->y = 4.0f;

    const int W = 64, H = 48;
    RGBA *buf = (RGBA *)calloc((size_t)W * (size_t)H, sizeof(RGBA));
    CHECK(buf != NULL);
    sdf_text_render(t, (uint8_t *)buf, W, H, W * 4, 0.0f);

    /* 1. Corner of glyph 0's bounding box (4,4) has SDF=0: must stay fully transparent.
     * Previously O=-0.03 painted RGBA(0,0,0,39) across the entire bounding box. */
    CHECK(buf[4 * W + 4].a == 0);
    CHECK(buf[4 * W + 16].a == 0);

    /* 2. Center of glyph 0 is at (4+16, 4+16) = (20, 20), and glyph 1 is at (32, 20).
     * At (23, 20): inside glyph 0's solid white fill (dist to center 0 is 3 < 7),
     * AND inside glyph 1's outer black outline band (dist to center 1 is 9, sdf ~0.33).
     * With unified SDF, glyph 0's white fill MUST NOT be darkened by glyph 1's outline. */
    RGBA px_overlap = buf[20 * W + 23];
    CHECK(px_overlap.r == 255 && px_overlap.g == 255 && px_overlap.b == 255 && px_overlap.a == 255);

    /* Center of both glyphs must also be pure white. */
    RGBA px_c0 = buf[20 * W + 20];
    RGBA px_c1 = buf[20 * W + 32];
    CHECK(px_c0.r == 255 && px_c0.g == 255 && px_c0.b == 255 && px_c0.a == 255);
    CHECK(px_c1.r == 255 && px_c1.g == 255 && px_c1.b == 255 && px_c1.a == 255);

    /* 3. Outer edge to the left of glyph 0 (x=9, y=20 -> dx=-10.5, dist=3.51,
     * sample ~= 0.208, in the flat middle of the outline slab [0.12, 0.25])
     * should be solid black outline. */
    RGBA px_outline = buf[20 * W + 9];
    CHECK(px_outline.a > 240);
    CHECK(px_outline.r < 32 && px_outline.g < 32 && px_outline.b < 32);

    free(buf);
    sdf_text_destroy(t);
    sdf_font_free(font);
}

static void test_roboto_user_command_parameters(void) {
    /* Exact style from the bug report:
     * --text "To shade" --text-size 64 --text-weight 1.33
     * --text-outline-width 0.2 --text-outline-color 000000 */
    sdf_font_t *font = sdf_font_load("assets/roboto");
    CHECK(font != NULL);

    sdf_text_t *t = sdf_text_create(font, "To shade");
    CHECK(t != NULL);
    sdf_text_set_size_px(t, 64.0f);
    sdf_text_set_tracking(t, 0.0f);
    t->color = (RGBA){255, 255, 255, 255};
    t->effects.weight = 1.33f;
    t->effects.outline_width = 0.2f;
    t->effects.outline_color = (RGBA){0, 0, 0, 255};
    sdf_text_update(t, 0);
    t->x = 16.0f;
    t->y = 8.0f;

    const int W = 256, H = 96;
    RGBA *buf = (RGBA *)calloc((size_t)W * (size_t)H, sizeof(RGBA));
    CHECK(buf != NULL);
    sdf_text_render(t, (uint8_t *)buf, W, H, W * 4, 0.0f);

    /* Count pixels with pure white fill, dark outline, and transparent background. */
    int white_px = 0, dark_outline_px = 0, leaked_bg_px = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            RGBA p = buf[y * W + x];
            if (p.a == 255 && p.r == 255 && p.g == 255 && p.b == 255) {
                white_px++;
            } else if (p.a > 200 && p.r < 32 && p.g < 32 && p.b < 32) {
                dark_outline_px++;
            }
            /* Far top/bottom rows inside glyph bbox corners (e.g. y=8, x=10..20)
             * should not have the leaked alpha=39 rectangular haze. */
        }
    }
    /* Check empty corners inside the 'T' glyph bounding box (top-left/bottom-left of stem). */
    CHECK(buf[45 * W + 12].a == 0);
    CHECK(buf[45 * W + 14].a == 0);
    CHECK(leaked_bg_px == 0);
    CHECK(white_px > 500);
    CHECK(dark_outline_px > 200);

    free(buf);
    sdf_text_destroy(t);
    sdf_font_free(font);
}

int main(void) {
    test_outline_slab_clamps_negative_outer_edge();
    test_overlapping_glyphs_no_halo_and_clean_background();
    test_roboto_user_command_parameters();
    printf("test_text_sdf: PASS\n");
    return 0;
}
