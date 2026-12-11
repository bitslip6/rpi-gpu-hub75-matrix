# Native runtime examples

## Standalone C starter templates

Three standalone C programs demonstrate the modern `include/hub75_runtime.h` API
and default to `-W 64 -H 64 --gpio` (launch with `taskset -c 0-2` on Pi 5, or pass `--offscreen`
to run without panels). Each accepts `-W`/`-H`, `--panel-width`/`--panel-height`, `-c`/`-p`,
`-f`/`--fps`, `-b`/`--brightness`, `--output-mode`, `--panel-order`, and `--mapping`, and prints
the active settings plus common options on startup:

- `examples/c_pixel_buffer.c` — Fill an RGBA pixel buffer in C and push frames via `h75_runtime_upload_frame()`.
- `examples/c_shader.c` — Play a GLSL shader via `h75_runtime_play_shader()` with FXAA and an SDF text overlay.
- `examples/c_video.c` — Loop a local video via `h75_runtime_play_file()` or `h75_runtime_play_video_shader()` (`--crt`).

Build in-repo or standalone via `pkg-config`:

```sh
make examples
taskset -c 0-2 ./build/release/c_pixel_buffer
taskset -c 0-2 ./build/release/c_shader
taskset -c 0-2 ./build/release/c_video /path/to/clip.mp4 --crt --preserve-aspect

# Offscreen (no panels):
./build/release/c_pixel_buffer --offscreen

# Standalone (after `sudo make install`):
gcc examples/c_pixel_buffer.c $(pkg-config --cflags --libs rpihub75_gpu) -o my_app
```

## Full runtime CLI (`example_runtime`)

Build with `make example-runtime`; run `./build/release/example_runtime --help`
for common options or `--help-all` for the full reference. Commands below are
**offscreen** and do not drive GPIO.

## Text overlays

Text is an optional final compositing layer, after CPU drawing, 3D rendering,
RGBA uploads, shader rendering, or video decoding, and before frame submission.
The overlay never clears the underlying frame. Text is rasterized into a cached
RGBA image only when its content/style changes; scrolling and sine deformation
composite that image rather than rasterizing glyphs every frame.

Shader with scrolling text:

```sh
./build/release/example_runtime --offscreen \
  -W 128 -H 128 -f 120 -i shaders/cartoon.glsl \
  -t 'Hello, HUB75!' --font assets/roboto \
  --text-size 32 --text-position 128:40 --text-speed 64 \
  --text-color 80ff80 --text-outline-color 004080 --text-outline-width 0.1
```

Or with the compact `--text-style` and `--text-sine` options:

```sh
./build/release/example_runtime --offscreen \
  -W 128 -H 128 -i shaders/cartoon.glsl \
  -t 'Hello, HUB75!' --text-size 32 --text-y 40 --text-speed 64 \
  --text-style roboto:1.2:80ff80:004080:0.1 --text-sine 2:12:1
```

Video uses the same overlay options; replace `-i`/`--file` with a video path and add
`-l`/`--loop` if needed. Media `-s`/`--speed` scales the overlay clock as well as the
background; looping a video resets that clock.

CPU scene with static text:

```sh
./build/release/example_runtime --offscreen --demo scene --retained \
  -W 128 -H 128 -t 'HUB75' \
  --text-size 24 --text-position 8:8 --text-speed 0
```

Standalone text (black background):

```sh
./build/release/example_runtime --offscreen --font assets/roboto --retained
```

Any text option enables text. With no background selector, the background is
black. Add `--lines N` for the CPU line demo behind the text, or select
`--demo scene`, `--demo upload`, or `-i`/`--file`.

### Options

| Option | Short | Meaning / default |
|---|---|---|
| `--text TEXT` | `-t` | Message; `NATIVE HUB75`. `-` reads stdin |
| `--font DIR` | | Font directory containing `metrics.csv` and glyph PNGs; `assets/roboto` |
| `--text-size N` | | Line height in pixels, `0 < N <= 256`; default `16` |
| `--text-position X:Y` | | Initial position; `2:2` |
| `--text-y N` | | Set only the vertical position |
| `--text-direction X:Y` | | Direction components in `-1..1`; `-1:0` (leftward) |
| `--text-speed N` | | Scroll speed in pixels per second; `20`. Zero makes text static |
| `--text-color RRGGBB[AA]` | | Fill color; `FFFFFFFF` |
| `--text-weight N` | | Weight, `0 < N <= 4`; `1` |
| `--text-tracking N` | | Glyph spacing, `-256..256`; `0` |
| `--text-outline-color RRGGBB[AA]` | | Outline color; `000000FF` |
| `--text-outline-width N` | | Normalized width, `0..1`; `0.1`. Zero disables outline |
| `--text-style font:weight:color:outline_color:outline_width` | | Set multiple style fields; empty fields preserve previous values |
| `--text-sine frequency:amplitude:offset_speed` | | Vertical wave; disabled by default (zero amplitude) |
| `--text-no-wrap` | | Disable wrapping; enabled by default |

Colors optionally accept a `#` prefix (quote it in a shell). Six digits imply
opaque alpha; eight digits specify alpha explicitly. Fill and outline have
independent alpha. Font names in `--text-style` resolve under `assets/`
unless they contain `/`; `--font` always takes a directory path.
Numeric text arguments reject NaN, infinity, out-of-range values, and malformed
colon-separated fields before the runtime starts.

### Stdin updates

```sh
printf 'Hello\nworld\n\n' | ./build/release/example_runtime --offscreen \
  --retained -t - --text-size 24 --text-speed 0
```

Blank lines delimit messages, embedded newlines become spaces, and EOF commits
any final message. New complete records replace the current message; this is
not a queue that waits for each message to scroll fully across the display.
Each record is limited to 65535 bytes after flattening. NUL bytes and overlong
records report an error. EOF leaves the last message visible until the normal
frame/time limit or Ctrl+C.

Only the CLI thread polls stdin, without waiting for partial input. Neither the
media renderer nor scanner reads stdin. Text changes invalidate the existing
runtime cache, which is rebuilt at the next draw.

## Fortune playback script

`examples/fortunes.sh` runs one short fortune at a time, restarting the runtime
for each message so scrolling starts from time zero. It accepts an optional
movie or shader background:

```sh
./examples/fortunes.sh shaders/cartoon.glsl
./examples/fortunes.sh --file /path/to/movie.mp4
# Pass brightness and other runtime options directly:
./examples/fortunes.sh shaders/cartoon.glsl --brightness 100 --fps 60
# One fortune, explicit display duration, without physical output:
./examples/fortunes.sh shaders/cartoon.glsl --once --duration 30 -- --offscreen
```

Requires `fortune` on PATH and `make example-runtime` (with GPU/media support
for backgrounds). Defaults match the 192x192 BCM GPIO setup: 90 FPS, 64px text,
70 pixels/second, starting at 220:64, with sine 0.9:8:1.1. Run `--help` for
options. Put script options (`--once`, `--duration`, `--binary`, `--file`)
first: the first unrecognized option and all remaining arguments are forwarded
to the runtime unchanged. An explicit `--` separator also works. Forwarded
arguments override display defaults, including brightness, FPS, dimensions,
and text styling. The script owns the message, no-wrap, warmup, frame limit,
and duration arguments. Unknown runtime options are validated by the binary.

By default, duration is conservatively estimated from character count, not
measured glyph widths, so there can be a blank pause after the text exits.
Use `--duration N` for a fixed number of seconds, especially if overriding
text size, position, speed, or media time scale. Movies loop; the runtime
resets the overlay clock at video loop boundaries, so use clips longer than
the fortune playback duration to avoid restarting the scroll mid-message.
Both background playback and hardware initialization restart between fortunes;
this script is not a seamless queued-input implementation. Ctrl+C stops it;
a runtime or fortune error stops the loop instead of repeatedly retrying.

## Hardware output

To display on panels, verify your wiring/topology first, then replace
`--offscreen` with `--gpio` and launch with `taskset -c 0-2` as required by the
runtime's CPU3 scanner. Supply the correct dimensions, panel sizes, ports, and
chains for your installation. Offscreen tests do not validate physical output.

## Validation

```sh
make test-runtime-cli
# Explicit offscreen EGL tests, on a host with working GPU access:
H75_TEST_GPU=1 make test-runtime-cli
```
