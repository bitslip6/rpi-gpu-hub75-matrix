#define _GNU_SOURCE
/* Recoverable media adapter shared by native runtime and Python. It does not
 * call the legacy CLI shader/video loops (which retain fatal CLI policies). */
#include "runtime_internal.h"
#include "util.h"
#include "video_fit.h"
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <gbm.h>
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libswscale/swscale.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

extern const char *shadertoy_header, *vertex_shader_source;
extern char *h75_shader_preprocess(const char *src);
struct h75_media {
    bool video, has_shader, rgb10a2, flushing, shader_claim, preserve_aspect;
    bool video_loaded, video_pending, video_eof;
    uint32_t width, height, frame_index, video_frame_index;
    const atomic_bool *stop;
    int fd, stream;
    struct gbm_device *gbm;
    EGLDisplay display;
    EGLContext context;
    EGLSurface surface;
    GLuint program, texture, fbo, vbo, channels[4];
    GLuint post_program, post_fbo, post_color;
    GLuint bloom_thresh_program, bloom_blur_program;
    GLuint bloom_tex[2], bloom_fbo[2];
    GLint bloom_blur_src_loc, bloom_blur_dir_loc;
    uint32_t bloom_w, bloom_h;
    GLint time_loc, global_time_loc, delta_loc, frame_loc, channel_time0_loc;
    uint8_t *pixels, *video_rgba;
    char *video_path;
    AVFormatContext *format;
    AVCodecContext *codec;
    AVFrame *frame;
    AVPacket *packet;
    struct SwsContext *scaler;
    int64_t first_pts;
    float fallback_fps, last_pts, pending_pts, eof_pts;
};
static atomic_bool shader_active = false;
static int interrupted(void *arg) {
    h75_media *m = arg;
    return atomic_load(m->stop);
}
static char *read_shader(const char *path, h75_error *e) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        h75_fail(e, H75_IO, "opening shader %s: %s", path, strerror(errno));
        return NULL;
    }
    struct stat st;
    if (fstat(fileno(f), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        st.st_size > 4 * 1024 * 1024) {
        fclose(f);
        h75_fail(e, H75_INVALID, "shader must be a regular nonempty file <=4MiB");
        return NULL;
    }
    size_t n = (size_t)st.st_size;
    char *src = malloc(n + 1);
    if (!src) {
        fclose(f);
        h75_fail(e, H75_MEMORY, "allocating shader source");
        return NULL;
    }
    if (fread(src, 1, n, f) != n) {
        free(src);
        fclose(f);
        h75_fail(e, H75_IO, "reading shader");
        return NULL;
    }
    fclose(f);
    src[n] = 0;
    if (strlen(src) != n) {
        free(src);
        h75_fail(e, H75_INVALID, "embedded NUL in shader");
        return NULL;
    }
    char *processed = h75_shader_preprocess(src);
    if (processed) {
        free(src);
        src = processed;
    }
    return src;
}
static GLuint compile_parts(const char *const *srcs, GLsizei count, GLenum type, h75_error *e) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, count, srcs, NULL);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[440];
        glGetShaderInfoLog(shader, sizeof(log), NULL, log);
        h75_fail(e, H75_INVALID, "shader compilation: %s", log);
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}
static GLuint compile(const char *src, GLenum type, h75_error *e) {
    return compile_parts(&src, 1, type, e);
}
static GLuint link_program(GLuint vs, GLuint fs, h75_error *e) {
    GLuint program = glCreateProgram();
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);
    GLint ok = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[440];
        glGetProgramInfoLog(program, sizeof(log), NULL, log);
        h75_fail(e, H75_INVALID, "shader linking: %s", log);
        glDeleteProgram(program);
        return 0;
    }
    return program;
}

/* Shared fullscreen triangle vertex shader for GPU post-processing passes. */
static const char post_vertex[] =
    "#version 310 es\n"
    "precision mediump float;\n"
    "void main() {\n"
    "    vec2 p = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));\n"
    "    gl_Position = vec4(p * 4.0 - 1.0, 0.0, 1.0);\n"
    "}\n";

/* Compact FXAA: estimate the edge direction from diagonal luma, then choose
 * between two directional blends based on the local luma range. Skip that
 * work away from contrast edges. Cap the span for small LED matrices.
 * Optionally fuses the upsampled bloom composite in the same full-res pass. */
static const char fxaa_body[] =
    "precision mediump float;\n"
    "uniform mediump sampler2D source;\n"
    "#ifdef WITH_BLOOM\n"
    "uniform mediump sampler2D bloom_tex;\n"
    "uniform float bloom_strength;\n"
    "#endif\n"
    "uniform vec2 texel;\n"
    "out vec4 color;\n"
    "float luma(vec3 rgb) { return dot(rgb, vec3(0.299, 0.587, 0.114)); }\n"
    "void main() {\n"
    "    vec2 uv = gl_FragCoord.xy * texel;\n"
    "    vec4 center = texture(source, uv);\n"
    "    float nw = luma(textureOffset(source, uv, ivec2(-1,  1)).rgb);\n"
    "    float ne = luma(textureOffset(source, uv, ivec2( 1,  1)).rgb);\n"
    "    float sw = luma(textureOffset(source, uv, ivec2(-1, -1)).rgb);\n"
    "    float se = luma(textureOffset(source, uv, ivec2( 1, -1)).rgb);\n"
    "    float mid = luma(center.rgb);\n"
    "    float lo = min(mid, min(min(nw, ne), min(sw, se)));\n"
    "    float hi = max(mid, max(max(nw, ne), max(sw, se)));\n"
    "    vec3 rgb;\n"
    "    if (hi - lo < max(1.0 / 32.0, hi * 0.125)) {\n"
    "        rgb = center.rgb;\n"
    "    } else {\n"
    "        vec2 dir = vec2((sw + se) - (nw + ne), (ne + se) - (nw + sw));\n"
    "        float reduce = max((nw + ne + sw + se) * (0.25 / 8.0), 1.0 / 128.0);\n"
    "        dir = clamp(dir / (min(abs(dir.x), abs(dir.y)) + reduce), -4.0, 4.0) * texel;\n"
    "        vec3 a = 0.5 * (textureLod(source, uv - dir / 6.0, 0.0).rgb\n"
    "                      + textureLod(source, uv + dir / 6.0, 0.0).rgb);\n"
    "        vec3 b = 0.5 * a + 0.25 * (textureLod(source, uv - dir * 0.5, 0.0).rgb\n"
    "                                 + textureLod(source, uv + dir * 0.5, 0.0).rgb);\n"
    "        float lb = luma(b);\n"
    "        rgb = lb < lo || lb > hi ? a : b;\n"
    "    }\n"
    "#ifdef WITH_BLOOM\n"
    "    rgb = clamp(rgb + texture(bloom_tex, uv).rgb * bloom_strength, 0.0, 1.0);\n"
    "#endif\n"
    "    color = vec4(rgb, center.a);\n"
    "}\n";

/* Half-res 2x2 per-texel bright-pass extraction. Thresholding each full-res
 * sample before averaging preserves single-pixel highlights and thin neon
 * lines; using max(r, g, b) lets saturated primaries bloom as strongly as white. */
static const char bloom_thresh_fragment[] =
    "#version 310 es\n"
    "precision mediump float;\n"
    "uniform mediump sampler2D source;\n"
    "uniform vec2 half_texel;\n"
    "uniform vec2 texel;\n"
    "uniform float threshold;\n"
    "out vec4 color;\n"
    "vec3 extract_bright(vec3 rgb) {\n"
    "    float peak = max(rgb.r, max(rgb.g, rgb.b));\n"
    "    float w = threshold <= 0.0\n"
    "        ? 1.0\n"
    "        : smoothstep(max(0.0, threshold - 0.20), min(1.0, threshold + 0.20), peak);\n"
    "    return rgb * w;\n"
    "}\n"
    "void main() {\n"
    "    vec2 uv = gl_FragCoord.xy * half_texel;\n"
    "    vec2 o = 0.5 * texel;\n"
    "    vec3 sum = extract_bright(texture(source, uv + vec2(-o.x, -o.y)).rgb)\n"
    "             + extract_bright(texture(source, uv + vec2( o.x, -o.y)).rgb)\n"
    "             + extract_bright(texture(source, uv + vec2(-o.x,  o.y)).rgb)\n"
    "             + extract_bright(texture(source, uv + vec2( o.x,  o.y)).rgb);\n"
    "    color = vec4(sum * 0.25, 1.0);\n"
    "}\n";

/* 9-tap separable Gaussian blur using 5 hardware-linear texture fetches. */
static const char bloom_blur_fragment[] =
    "#version 310 es\n"
    "precision mediump float;\n"
    "uniform mediump sampler2D source;\n"
    "uniform vec2 half_texel;\n"
    "uniform vec2 dir;\n"
    "out vec4 color;\n"
    "void main() {\n"
    "    vec2 uv = gl_FragCoord.xy * half_texel;\n"
    "    vec2 d1 = dir * 1.38461538;\n"
    "    vec2 d2 = dir * 3.23076923;\n"
    "    vec3 sum = texture(source, uv).rgb * 0.22702703\n"
    "             + (texture(source, uv + d1).rgb + texture(source, uv - d1).rgb) * 0.31621622\n"
    "             + (texture(source, uv + d2).rgb + texture(source, uv - d2).rgb) * 0.07027027;\n"
    "    color = vec4(sum, 1.0);\n"
    "}\n";

/* Full-res bloom composite used when bloom is active without FXAA. */
static const char bloom_composite_fragment[] =
    "#version 310 es\n"
    "precision mediump float;\n"
    "uniform mediump sampler2D source;\n"
    "uniform mediump sampler2D bloom_tex;\n"
    "uniform vec2 texel;\n"
    "uniform float bloom_strength;\n"
    "out vec4 color;\n"
    "void main() {\n"
    "    vec2 uv = gl_FragCoord.xy * texel;\n"
    "    vec4 base = texture(source, uv);\n"
    "    vec3 glow = texture(bloom_tex, uv).rgb;\n"
    "    color = vec4(clamp(base.rgb + glow * bloom_strength, 0.0, 1.0), base.a);\n"
    "}\n";

static h75_status post_open(h75_media *m, bool fxaa, float bloom, float bloom_threshold,
                            h75_error *e) {
    const bool has_bloom = bloom > 0.f;
    GLuint vs = compile(post_vertex, GL_VERTEX_SHADER, e);
    if (!vs)
        return e ? e->code : H75_INVALID;

    /* Reserve units beyond iChannel0..3 so passes never rebind textures per
     * frame: unit 4 = scene, unit 5 = bloom A (thresh/final), unit 6 = bloom B. */
    glActiveTexture(GL_TEXTURE4);
    glBindTexture(GL_TEXTURE_2D, m->texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    if (has_bloom) {
        m->bloom_w = m->width > 1u ? m->width / 2u : 1u;
        m->bloom_h = m->height > 1u ? m->height / 2u : 1u;

        GLuint tfs = compile(bloom_thresh_fragment, GL_FRAGMENT_SHADER, e);
        if (tfs)
            m->bloom_thresh_program = link_program(vs, tfs, e);
        glDeleteShader(tfs);
        if (!m->bloom_thresh_program) {
            glDeleteShader(vs);
            return e ? e->code : H75_INVALID;
        }
        glUseProgram(m->bloom_thresh_program);
        glUniform1i(glGetUniformLocation(m->bloom_thresh_program, "source"), 4);
        glUniform2f(glGetUniformLocation(m->bloom_thresh_program, "half_texel"),
                    1.f / (float)m->bloom_w, 1.f / (float)m->bloom_h);
        glUniform2f(glGetUniformLocation(m->bloom_thresh_program, "texel"),
                    1.f / (float)m->width, 1.f / (float)m->height);
        glUniform1f(glGetUniformLocation(m->bloom_thresh_program, "threshold"), bloom_threshold);

        GLuint bfs = compile(bloom_blur_fragment, GL_FRAGMENT_SHADER, e);
        if (bfs)
            m->bloom_blur_program = link_program(vs, bfs, e);
        glDeleteShader(bfs);
        if (!m->bloom_blur_program) {
            glDeleteShader(vs);
            return e ? e->code : H75_INVALID;
        }
        glUseProgram(m->bloom_blur_program);
        glUniform2f(glGetUniformLocation(m->bloom_blur_program, "half_texel"),
                    1.f / (float)m->bloom_w, 1.f / (float)m->bloom_h);
        m->bloom_blur_src_loc = glGetUniformLocation(m->bloom_blur_program, "source");
        m->bloom_blur_dir_loc = glGetUniformLocation(m->bloom_blur_program, "dir");

        glGenTextures(2, m->bloom_tex);
        glGenFramebuffers(2, m->bloom_fbo);
        for (unsigned i = 0; i < 2; i++) {
            glActiveTexture(GL_TEXTURE5 + i);
            glBindTexture(GL_TEXTURE_2D, m->bloom_tex[i]);
            if (m->rgb10a2) {
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB10_A2, (GLsizei)m->bloom_w,
                             (GLsizei)m->bloom_h, 0, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, NULL);
            } else {
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, (GLsizei)m->bloom_w, (GLsizei)m->bloom_h,
                             0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
            }
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glBindFramebuffer(GL_FRAMEBUFFER, m->bloom_fbo[i]);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                                   m->bloom_tex[i], 0);
            GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
            GLenum error = glGetError();
            if (status != GL_FRAMEBUFFER_COMPLETE || error != GL_NO_ERROR) {
                glDeleteShader(vs);
                return h75_fail(e, H75_IO,
                                "bloom framebuffer setup failed (status 0x%x, GL error 0x%x)",
                                status, error);
            }
        }
    }

    GLuint fs = 0;
    if (fxaa) {
        const char *srcs[2] = {has_bloom ? "#version 310 es\n#define WITH_BLOOM 1\n"
                                         : "#version 310 es\n",
                               fxaa_body};
        fs = compile_parts(srcs, 2, GL_FRAGMENT_SHADER, e);
    } else {
        fs = compile(bloom_composite_fragment, GL_FRAGMENT_SHADER, e);
    }
    if (fs)
        m->post_program = link_program(vs, fs, e);
    glDeleteShader(vs);
    glDeleteShader(fs);
    if (!m->post_program)
        return e ? e->code : H75_INVALID;

    glUseProgram(m->post_program);
    glUniform1i(glGetUniformLocation(m->post_program, "source"), 4);
    glUniform2f(glGetUniformLocation(m->post_program, "texel"),
                1.f / (float)m->width, 1.f / (float)m->height);
    if (has_bloom) {
        glUniform1i(glGetUniformLocation(m->post_program, "bloom_tex"), 5);
        glUniform1f(glGetUniformLocation(m->post_program, "bloom_strength"), bloom);
    }

    /* The final post result is only read back, never sampled; a renderbuffer suffices. */
    glGenRenderbuffers(1, &m->post_color);
    glBindRenderbuffer(GL_RENDERBUFFER, m->post_color);
    glRenderbufferStorage(GL_RENDERBUFFER, m->rgb10a2 ? GL_RGB10_A2 : GL_RGBA8,
                          (GLsizei)m->width, (GLsizei)m->height);
    glGenFramebuffers(1, &m->post_fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, m->post_fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, m->post_color);
    GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    GLenum error = glGetError();
    if (status != GL_FRAMEBUFFER_COMPLETE || error != GL_NO_ERROR)
        return h75_fail(e, H75_IO, "post-process framebuffer setup failed (status 0x%x, GL error 0x%x)",
                        status, error);
    glViewport(0, 0, (GLsizei)m->width, (GLsizei)m->height);
    return H75_OK;
}

static h75_status shader_open(h75_media *m, const char *path, bool fxaa, float bloom,
                              float bloom_threshold, h75_error *e) {
    bool expected = false;
    if (!atomic_compare_exchange_strong(&shader_active, &expected, true))
        return h75_fail(e, H75_BUSY, "one active EGL shader session is supported per process");
    m->shader_claim = true;
    char *src = read_shader(path, e);
    if (!src)
        return e ? e->code : H75_IO;
    PFNEGLGETPLATFORMDISPLAYEXTPROC platform =
        (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
    if (platform)
        m->display = platform(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
    if (m->display == EGL_NO_DISPLAY || !eglInitialize(m->display, NULL, NULL)) {
        m->display = EGL_NO_DISPLAY;
        m->fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
        if (m->fd < 0)
            m->fd = open("/dev/dri/card0", O_RDWR | O_CLOEXEC);
        if (m->fd >= 0)
            m->gbm = gbm_create_device(m->fd);
        if (m->gbm)
            m->display = platform ? platform(EGL_PLATFORM_GBM_KHR, m->gbm, NULL)
                                  : eglGetDisplay((EGLNativeDisplayType)m->gbm);
        if (m->display == EGL_NO_DISPLAY || !eglInitialize(m->display, NULL, NULL)) {
            free(src);
            return h75_fail(
                e, H75_IO, "EGL initialization failed (0x%x); check render-node permissions/driver",
                eglGetError());
        }
    }
    if (!eglBindAPI(EGL_OPENGL_ES_API)) {
        free(src);
        return h75_fail(e, H75_IO, "binding OpenGL ES");
    }
    EGLConfig config;
    EGLint count = 0;
    EGLint attrs[] = {EGL_RENDERABLE_TYPE,
                      EGL_OPENGL_ES3_BIT,
                      EGL_SURFACE_TYPE,
                      EGL_PBUFFER_BIT,
                      EGL_RED_SIZE,
                      8,
                      EGL_GREEN_SIZE,
                      8,
                      EGL_BLUE_SIZE,
                      8,
                      EGL_ALPHA_SIZE,
                      8,
                      EGL_NONE};
    if (!eglChooseConfig(m->display, attrs, &config, 1, &count) || !count) {
        free(src);
        return h75_fail(e, H75_IO, "no compatible EGL ES3 configuration");
    }
    m->context = eglCreateContext(m->display, config, EGL_NO_CONTEXT,
                                  (EGLint[]){EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE});
    if (m->context == EGL_NO_CONTEXT) {
        free(src);
        return h75_fail(e, H75_IO, "creating ES3 context");
    }
    m->surface = eglCreatePbufferSurface(
        m->display, config,
        (EGLint[]){EGL_WIDTH, (EGLint)m->width, EGL_HEIGHT, (EGLint)m->height, EGL_NONE});
    if (m->surface == EGL_NO_SURFACE ||
        !eglMakeCurrent(m->display, m->surface, m->surface, m->context)) {
        free(src);
        return h75_fail(e, H75_IO, "creating/making EGL pbuffer current");
    }
    size_t len = strlen(src) + 8192;
    char *full = malloc(len);
    if (!full) {
        free(src);
        return h75_fail(e, H75_MEMORY, "shader header allocation");
    }
    snprintf(full, len, shadertoy_header, src);
    free(src);
    GLuint vs = compile(vertex_shader_source, GL_VERTEX_SHADER, e), fs = 0;
    if (vs)
        fs = compile(full, GL_FRAGMENT_SHADER, e);
    free(full);
    if (!vs || !fs) {
        if (vs)
            glDeleteShader(vs);
        if (fs)
            glDeleteShader(fs);
        return e ? e->code : H75_INVALID;
    }
    m->program = link_program(vs, fs, e);
    glDeleteShader(vs);
    glDeleteShader(fs);
    if (!m->program)
        return e ? e->code : H75_INVALID;
    glUseProgram(m->program);
    m->time_loc = glGetUniformLocation(m->program, "iTime");
    m->global_time_loc = glGetUniformLocation(m->program, "iGlobalTime");
    m->delta_loc = glGetUniformLocation(m->program, "iTimeDelta");
    m->frame_loc = glGetUniformLocation(m->program, "iFrame");
    m->channel_time0_loc = glGetUniformLocation(m->program, "iChannelTime[0]");
    const GLfloat vertices[] = {-1, -1, 1, -1, -1, 1, 1, 1};
    glGenBuffers(1, &m->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, m->vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
    GLint pos = glGetAttribLocation(m->program, "position");
    if (pos >= 0) {
        glEnableVertexAttribArray((GLuint)pos);
        glVertexAttribPointer((GLuint)pos, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    }
    glGenTextures(1, &m->texture);
    glBindTexture(GL_TEXTURE_2D, m->texture);
    if (m->rgb10a2) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB10_A2, (GLsizei)m->width, (GLsizei)m->height, 0,
                     GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, NULL);
    } else {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, (GLsizei)m->width, (GLsizei)m->height, 0, GL_RGBA,
                     GL_UNSIGNED_BYTE, NULL);
    }
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glGenFramebuffers(1, &m->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, m->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m->texture, 0);
    if (m->rgb10a2 && glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        /* Fallback to RGBA8 if an ES3 driver does not support RGB10_A2 FBOs. */
        m->rgb10a2 = false;
        glGetError();
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, (GLsizei)m->width, (GLsizei)m->height, 0, GL_RGBA,
                     GL_UNSIGNED_BYTE, NULL);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m->texture, 0);
    }
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        return h75_fail(e, H75_IO, "incomplete shader framebuffer");
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glDisable(GL_DITHER);
    glDisable(GL_BLEND);
    glViewport(0, 0, (GLsizei)m->width, (GLsizei)m->height);
    glUniform3f(glGetUniformLocation(m->program, "iResolution"), (float)m->width, (float)m->height,
                1);
    GLint date_loc = glGetUniformLocation(m->program, "iDate");
    if (date_loc >= 0) {
        struct timespec now_ts;
        struct tm now_tm;
        clock_gettime(CLOCK_REALTIME, &now_ts);
        localtime_r(&now_ts.tv_sec, &now_tm);
        float sec_of_day = (float)(now_tm.tm_hour * 3600 + now_tm.tm_min * 60 + now_tm.tm_sec) +
                           (float)now_ts.tv_nsec * 1e-9f;
        glUniform4f(date_loc, (float)(now_tm.tm_year + 1900), (float)now_tm.tm_mon,
                    (float)now_tm.tm_mday, sec_of_day);
    }
    for (unsigned i = 0; i < 4; i++) {
        char uniform[32];
        if (m->video && i == 0) {
            /* Video post-processing feeds decoded frames live into iChannel0. */
            m->video_rgba = calloc((size_t)m->width * m->height * 4, 1);
            if (!m->video_rgba)
                return h75_fail(e, H75_MEMORY, "video texture storage");
            glActiveTexture(GL_TEXTURE0);
            glGenTextures(1, &m->channels[0]);
            glBindTexture(GL_TEXTURE_2D, m->channels[0]);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, (GLsizei)m->width, (GLsizei)m->height, 0,
                         GL_RGBA, GL_UNSIGNED_BYTE, m->video_rgba);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glUniform3f(glGetUniformLocation(m->program, "iChannelResolution[0]"),
                        (float)m->width, (float)m->height, 1.f);
            glUniform1i(glGetUniformLocation(m->program, "iChannel0"), 0);
            continue;
        }
        /* Extend the CLI's sibling texture convention to all four channels. */
        const char *dot = strrchr(path, '.'), *slash = strrchr(path, '/');
        size_t base = dot && (!slash || dot > slash) ? (size_t)(dot - path) : strlen(path);
        char *texture_path = malloc(base + 16);
        if (!texture_path)
            return h75_fail(e, H75_MEMORY, "texture path");
        snprintf(texture_path, base + 16, "%.*s.channel%u", (int)base, path, i);
        uint8_t *rgba = NULL;
        int w = 1, h = 1, stride = 0;
        if (access(texture_path, R_OK) == 0) {
            if (image_read_rgba8(texture_path, &rgba, &w, &h, &stride)) {
                free(texture_path);
                return h75_fail(e, H75_IO, "cannot load shader channel texture");
            }
        }
        const uint8_t black[4] = {0, 0, 0, 255};
        glActiveTexture(GL_TEXTURE0 + i);
        glGenTextures(1, &m->channels[i]);
        glBindTexture(GL_TEXTURE_2D, m->channels[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE,
                     rgba ? rgba : black);
        free(rgba);
        glGenerateMipmap(GL_TEXTURE_2D);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
        free(texture_path);
        snprintf(uniform, sizeof(uniform), "iChannelResolution[%u]", i);
        glUniform3f(glGetUniformLocation(m->program, uniform), (float)w, (float)h, 1);
        snprintf(uniform, sizeof(uniform), "iChannel%u", i);
        glUniform1i(glGetUniformLocation(m->program, uniform), (GLint)i);
    }
    m->pixels = malloc((size_t)m->width * m->height * 4);
    if (!m->pixels)
        return h75_fail(e, H75_MEMORY, "shader readback storage");
    return (fxaa || bloom > 0.f) ? post_open(m, fxaa, bloom, bloom_threshold, e) : H75_OK;
}
static h75_status video_open(h75_media *m, const char *path, h75_error *e) {
    struct stat st;
    if (stat(path, &st) || !S_ISREG(st.st_mode))
        return h75_fail(e, H75_IO, "video must be an existing local regular file");
    m->format = avformat_alloc_context();
    if (!m->format)
        return h75_fail(e, H75_MEMORY, "format context");
    m->format->interrupt_callback = (AVIOInterruptCB){interrupted, m};
    AVDictionary *opts = NULL;
    av_dict_set(&opts, "protocol_whitelist", "file", 0);
    int result = avformat_open_input(&m->format, path, NULL, &opts);
    av_dict_free(&opts);
    if (result < 0)
        return h75_fail(e, H75_IO, "cannot open video (%d)", result);
    if (avformat_find_stream_info(m->format, NULL) < 0)
        return h75_fail(e, H75_IO, "cannot read video stream info");
    const AVCodec *codec = NULL;
    m->stream = av_find_best_stream(m->format, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);
    if (m->stream < 0 || !codec)
        return h75_fail(e, H75_INVALID, "no supported video stream");
    m->codec = avcodec_alloc_context3(codec);
    if (!m->codec)
        return h75_fail(e, H75_MEMORY, "decoder context");
    if (avcodec_parameters_to_context(m->codec, m->format->streams[m->stream]->codecpar) < 0)
        return h75_fail(e, H75_IO, "decoder parameters");
    m->codec->thread_count = 2;
    m->codec->thread_type = FF_THREAD_FRAME;
    m->codec->max_pixels = 8192 * 8192;
    if (avcodec_open2(m->codec, codec, NULL) < 0)
        return h75_fail(e, H75_IO, "opening decoder");
    m->frame = av_frame_alloc();
    m->packet = av_packet_alloc();
    if (!m->frame || !m->packet)
        return h75_fail(e, H75_MEMORY, "decoder frame/packet");
    AVRational rate = av_guess_frame_rate(m->format, m->format->streams[m->stream], NULL);
    m->fallback_fps = (rate.num > 0 && rate.den > 0) ? (float)av_q2d(rate) : 30;
    m->first_pts = AV_NOPTS_VALUE;
    return H75_OK;
}
static void video_close(h75_media *m) {
    if (m->packet)
        av_packet_free(&m->packet);
    if (m->frame)
        av_frame_free(&m->frame);
    if (m->scaler) {
        sws_freeContext(m->scaler);
        m->scaler = NULL;
    }
    if (m->codec)
        avcodec_free_context(&m->codec);
    if (m->format)
        avformat_close_input(&m->format);
    m->stream = -1;
    m->flushing = false;
    m->video_loaded = false;
    m->video_pending = false;
    m->video_eof = false;
    m->video_frame_index = 0;
    m->first_pts = AV_NOPTS_VALUE;
    m->last_pts = 0.f;
    m->pending_pts = 0.f;
    m->eof_pts = 0.f;
}
h75_status h75_media_open(h75_media **out, const char *path, const char *shader_path, bool video,
                          uint32_t w, uint32_t h, bool preserve_aspect, bool fxaa, float bloom,
                          float bloom_threshold, bool rgb10a2, const atomic_bool *stop,
                          h75_error *e) {
    *out = NULL;
    h75_media *m = calloc(1, sizeof(*m));
    if (!m)
        return h75_fail(e, H75_MEMORY, "allocating media context");
    m->video = video;
    m->has_shader = !video || (shader_path != NULL);
    m->rgb10a2 = m->has_shader && rgb10a2;
    m->preserve_aspect = preserve_aspect;
    m->width = w;
    m->height = h;
    m->stop = stop;
    m->fd = -1;
    m->stream = -1;
    m->channel_time0_loc = -1;
    m->bloom_blur_src_loc = -1;
    m->bloom_blur_dir_loc = -1;
    h75_status s = H75_OK;
    if (video) {
        m->video_path = strdup(path);
        if (!m->video_path)
            s = h75_fail(e, H75_MEMORY, "copying video path");
        else
            s = video_open(m, path, e);
    }
    if (!s && m->has_shader)
        s = shader_open(m, video ? shader_path : path, fxaa, bloom, bloom_threshold, e);
    if (s) {
        h75_media_close(m);
        return s;
    }
    *out = m;
    return H75_OK;
}
bool h75_media_is_rgb10a2(const h75_media *m) {
    return m && m->rgb10a2;
}
h75_status h75_media_rewind(h75_media *m, h75_error *e) {
    if (!m || !m->video || !m->video_path)
        return h75_fail(e, H75_INVALID, "media stream cannot be rewound");
    video_close(m);
    return video_open(m, m->video_path, e);
}
static int render_shader_frame(h75_media *m, uint8_t *rgba, float time, float dt, h75_error *e) {
    glUseProgram(m->program);
    glBindFramebuffer(GL_FRAMEBUFFER, m->fbo);
    glUniform1f(m->time_loc, time);
    glUniform1f(m->global_time_loc, time);
    glUniform1f(m->delta_loc, dt);
    glUniform1i(m->frame_loc, (GLint)m->frame_index++);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    if (m->bloom_thresh_program) {
        glViewport(0, 0, (GLsizei)m->bloom_w, (GLsizei)m->bloom_h);
        glBindFramebuffer(GL_FRAMEBUFFER, m->bloom_fbo[0]);
        glUseProgram(m->bloom_thresh_program);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glBindFramebuffer(GL_FRAMEBUFFER, m->bloom_fbo[1]);
        glUseProgram(m->bloom_blur_program);
        glUniform1i(m->bloom_blur_src_loc, 5);
        glUniform2f(m->bloom_blur_dir_loc, 1.f / (float)m->bloom_w, 0.f);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glBindFramebuffer(GL_FRAMEBUFFER, m->bloom_fbo[0]);
        glUniform1i(m->bloom_blur_src_loc, 6);
        glUniform2f(m->bloom_blur_dir_loc, 0.f, 1.f / (float)m->bloom_h);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glViewport(0, 0, (GLsizei)m->width, (GLsizei)m->height);
    }
    if (m->post_program) {
        glBindFramebuffer(GL_FRAMEBUFFER, m->post_fbo);
        glUseProgram(m->post_program);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    glReadPixels(0, 0, (GLsizei)m->width, (GLsizei)m->height, GL_RGBA,
                 m->rgb10a2 ? GL_UNSIGNED_INT_2_10_10_10_REV : GL_UNSIGNED_BYTE, m->pixels);
    GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        h75_fail(e, H75_IO, "GL render/readback error 0x%x", error);
        return -1;
    }
    /* Normalize GL's bottom-up origin before compositing text or CPU layers. */
    size_t row = (size_t)m->width * 4;
    for (uint32_t y = 0; y < m->height; y++)
        memcpy(rgba + (size_t)y * row, m->pixels + (size_t)(m->height - 1 - y) * row, row);
    return 0;
}
static int decode_video_frame(h75_media *m, uint8_t *rgba, float *pts, h75_error *e) {
    for (;;) {
        if (atomic_load(m->stop)) {
            h75_fail(e, H75_CANCELLED, "decoder stopped");
            return -1;
        }
        int result = avcodec_receive_frame(m->codec, m->frame);
        if (result == 0) {
            int w, h, x, y;
            AVRational sar =
                av_guess_sample_aspect_ratio(m->format, m->format->streams[m->stream], m->frame);
            video_fit(m->frame->width, m->frame->height, sar.num, sar.den, (int)m->width,
                      (int)m->height, m->preserve_aspect, &w, &h, &x, &y);
            m->scaler = sws_getCachedContext(m->scaler, m->frame->width, m->frame->height,
                                             m->frame->format, w, h, AV_PIX_FMT_RGBA, SWS_BILINEAR,
                                             NULL, NULL, NULL);
            if (!m->scaler) {
                h75_fail(e, H75_MEMORY, "video scaling context");
                return -1;
            }
            /* The producer reuses buffers: clear padding on every frame and
             * keep it opaque so overlays composite over black, not stale pixels. */
            if (m->preserve_aspect) {
                memset(rgba, 0, (size_t)m->width * m->height * 4);
                for (size_t i = 3; i < (size_t)m->width * m->height * 4; i += 4)
                    rgba[i] = 255;
            }
            uint8_t *dst[] = {rgba + ((size_t)y * m->width + (size_t)x) * 4, NULL, NULL, NULL};
            int pitch[] = {(int)m->width * 4, 0, 0, 0};
            if (sws_scale(m->scaler, (const uint8_t *const *)m->frame->data, m->frame->linesize, 0,
                          m->frame->height, dst, pitch) <= 0) {
                h75_fail(e, H75_IO, "video scaling failed");
                return -1;
            }
            int64_t timestamp = m->frame->best_effort_timestamp;
            if (timestamp != AV_NOPTS_VALUE) {
                if (m->first_pts == AV_NOPTS_VALUE)
                    m->first_pts = timestamp;
                AVRational tb = m->format->streams[m->stream]->time_base;
                uint64_t ticks =
                    timestamp >= m->first_pts ? (uint64_t)timestamp - (uint64_t)m->first_pts : 0;
                *pts = (float)ticks * (float)tb.num / (float)tb.den;
            } else
                *pts = (float)m->video_frame_index / m->fallback_fps;
            m->last_pts = *pts;
            m->video_frame_index++;
            av_frame_unref(m->frame);
            return 0;
        }
        if (result == AVERROR_EOF) {
            *pts = m->last_pts + 1.0f / m->fallback_fps;
            return 1;
        }
        if (result != AVERROR(EAGAIN)) {
            h75_fail(e, H75_IO, "decoding video (%d)", result);
            return -1;
        }
        if (m->flushing) {
            h75_fail(e, H75_IO, "decoder stalled after EOF");
            return -1;
        }
        do {
            result = av_read_frame(m->format, m->packet);
            if (result < 0)
                break;
            if (m->packet->stream_index == m->stream)
                break;
            av_packet_unref(m->packet);
        } while (!atomic_load(m->stop));
        if (result == AVERROR_EOF) {
            m->flushing = true;
            result = avcodec_send_packet(m->codec, NULL);
        } else if (result < 0) {
            h75_fail(e, H75_IO, "reading video (%d)", result);
            return -1;
        } else {
            result = avcodec_send_packet(m->codec, m->packet);
            av_packet_unref(m->packet);
        }
        if (result < 0 && result != AVERROR_EOF) {
            h75_fail(e, H75_IO, "sending decoder packet (%d)", result);
            return -1;
        }
    }
}
static int decode_video_flipped(h75_media *m, float *pts, h75_error *e) {
    int r = decode_video_frame(m, m->pixels, pts, e);
    if (r != 0)
        return r;
    /* Flip FFmpeg's top-down rows into GL's bottom-up texture orientation so
     * standard Shadertoy uv = fragCoord / iResolution.xy samples upright. */
    size_t row = (size_t)m->width * 4;
    for (uint32_t y = 0; y < m->height; y++)
        memcpy(m->video_rgba + (size_t)y * row, m->pixels + (size_t)(m->height - 1 - y) * row, row);
    return 0;
}
static void upload_video_texture(h75_media *m, float frame_pts) {
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, m->channels[0]);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, (GLsizei)m->width, (GLsizei)m->height, GL_RGBA,
                    GL_UNSIGNED_BYTE, m->video_rgba);
    if (m->channel_time0_loc >= 0) {
        glUseProgram(m->program);
        glUniform1f(m->channel_time0_loc, frame_pts);
    }
}
int h75_media_next(h75_media *m, uint8_t *rgba, float time, float dt, float *pts, h75_error *e) {
    if (atomic_load(m->stop)) {
        h75_fail(e, H75_CANCELLED, "media stopped");
        return -1;
    }
    if (!m->video) {
        if (render_shader_frame(m, rgba, time, dt, e) < 0)
            return -1;
        *pts = -1;
        return 0;
    }
    if (!m->has_shader)
        return decode_video_frame(m, rgba, pts, e);
    if (!m->video_loaded) {
        float first_pts = 0.f;
        int r = decode_video_flipped(m, &first_pts, e);
        if (r != 0) {
            *pts = first_pts;
            return r;
        }
        upload_video_texture(m, first_pts);
        m->video_loaded = true;
    } else {
        while (!m->video_eof) {
            if (!m->video_pending) {
                int r = decode_video_flipped(m, &m->pending_pts, e);
                if (r < 0)
                    return -1;
                if (r == 1) {
                    m->video_eof = true;
                    m->eof_pts = m->pending_pts;
                    break;
                }
                m->video_pending = true;
            }
            if (m->pending_pts <= time) {
                upload_video_texture(m, m->pending_pts);
                m->video_pending = false;
            } else {
                break;
            }
        }
        if (m->video_eof && time >= m->eof_pts) {
            *pts = m->eof_pts;
            return 1;
        }
    }
    if (render_shader_frame(m, rgba, time, dt, e) < 0)
        return -1;
    *pts = -1;
    return 0;
}
void h75_media_close(h75_media *m) {
    if (!m)
        return;
    video_close(m);
    free(m->video_path);
    if (m->display != EGL_NO_DISPLAY) {
        if (m->context != EGL_NO_CONTEXT && eglGetCurrentContext() == m->context) {
            if (m->vbo)
                glDeleteBuffers(1, &m->vbo);
            if (m->program)
                glDeleteProgram(m->program);
            if (m->fbo)
                glDeleteFramebuffers(1, &m->fbo);
            if (m->texture)
                glDeleteTextures(1, &m->texture);
            glDeleteTextures(4, m->channels);
            if (m->post_program)
                glDeleteProgram(m->post_program);
            if (m->post_fbo)
                glDeleteFramebuffers(1, &m->post_fbo);
            if (m->post_color)
                glDeleteRenderbuffers(1, &m->post_color);
            if (m->bloom_thresh_program)
                glDeleteProgram(m->bloom_thresh_program);
            if (m->bloom_blur_program)
                glDeleteProgram(m->bloom_blur_program);
            if (m->bloom_fbo[0] || m->bloom_fbo[1])
                glDeleteFramebuffers(2, m->bloom_fbo);
            if (m->bloom_tex[0] || m->bloom_tex[1])
                glDeleteTextures(2, m->bloom_tex);
            eglMakeCurrent(m->display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        }
        if (m->surface != EGL_NO_SURFACE)
            eglDestroySurface(m->display, m->surface);
        if (m->context != EGL_NO_CONTEXT)
            eglDestroyContext(m->display, m->context);
        eglTerminate(m->display);
    }
    if (m->gbm)
        gbm_device_destroy(m->gbm);
    if (m->fd >= 0)
        close(m->fd);
    if (m->shader_claim)
        atomic_store(&shader_active, false);
    free(m->video_rgba);
    free(m->pixels);
    free(m);
}
