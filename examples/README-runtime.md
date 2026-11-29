# Native runtime example

Build with `make example-runtime`; run `./build/release/example_runtime --help`
for the full CLI. Commands below are **offscreen** and do not drive GPIO.

## Text overlays

Text is an optional final compositing layer, after CPU drawing, 3D rendering,
RGBA uploads, shader rendering, or video decoding, and before frame submission.
The overlay never clears the underlying frame. Text is rasterized into a cached
RGBA image only when its content/style changes; scrolling and sine deformation
composite that image rather than rasterizing glyphs every frame.

Shader with scrolling text:

```sh
./build/release/example_runtime --offscreen \
  --width 128 --height 128 --fps 120 --file shaders/cartoon.glsl \
  --text-message 'Hello, HUB75!' --font assets/roboto \
  --text-size 32 --text-position 128:40 --text-speed 64 \
  --text-color 80ff80 --text-outline-color 004080 --text-outline-width 0.1
```

The legacy text flags are also accepted:

```sh
./build/release/example_runtime --offscreen \
  --width 128 --height 128 --file shaders/cartoon.glsl \
  -e 'Hello, HUB75!' -E 32 -k 40 -R 64 \
  -F roboto:1.2:80ff80:004080:0.1 -W 2:12:1
```

Video uses the same overlay options; replace `--file` with a video path and add
`--loop` if needed. Media `--speed` scales the overlay clock as well as the
background; looping a video resets that clock.

CPU scene with static text:

```sh
./build/release/example_runtime --offscreen --scene --retained \
  --width 128 --height 128 --text-message 'HUB75' \
  --text-size 24 --text-position 8:8 --text-speed 0
```

Standalone text (black background) and the original font-directory syntax:

```sh
./build/release/example_runtime --offscreen --text assets/roboto --retained
```

Any text option enables text. With no background selector, the background is
black. Add `--lines N` for the CPU line demo behind the text, or select `--scene`,
`--upload`, or `--file`.

### Options

| Long option | Legacy alias | Meaning / default |
|---|---|---|
| `--text DIR`, `--font DIR` | | Font directory containing metrics.csv and glyph PNGs; assets/roboto |
| `--text-message TEXT` | `-e` | Message; NATIVE HUB75. `-` reads stdin |
| `--text-size N` | `-E` | Line height in pixels, greater than 0 through 256; default 16 |
| `--text-position X:Y` | | Initial position; 2:2 |
| `--text-y N` | `-k` | Set only the vertical position |
| `--text-direction X:Y` | | Direction components in -1..1; -1:0 (leftward) |
| `--text-speed N` | `-R` | Pixels/second; 20. Zero makes text static |
| `--text-color RRGGBB[AA]` | | Fill color; FFFFFFFF |
| `--text-weight N` | | Weight, greater than 0 through 4; 1 |
| `--text-tracking N` | | Glyph spacing, -256..256; 0 |
| `--text-outline-color RRGGBB[AA]` | | Outline color; 000000FF |
| `--text-outline-width N` | | Normalized width, 0..1; 0.1. Zero disables outline |
| `--text-style font:weight:color:outline_color:outline_width` | `-F` | Set multiple style fields; empty fields preserve previous values |
| `--text-sine frequency:amplitude:offset_speed` | `-W` | Vertical wave; disabled by default (zero amplitude) |
| `--text-no-wrap` | | Disable wrapping; enabled by default |

Colors optionally accept a `#` prefix (quote it in a shell). Six digits imply
opaque alpha; eight digits specify alpha explicitly. Fill and outline have
independent alpha. Font names in `--text-style`/`-F` resolve under `assets/`
unless they contain `/`; `--font` and `--text` always take a directory path.
Numeric text arguments reject NaN, infinity, out-of-range values, and malformed
colon-separated fields before the runtime starts.

The aliases preserve the old option meanings, but defaults follow the native
runtime demo (16px size, 20px/sec, position 2:2), not the old shader overlay.
Specify `-E 64 -R 128 -k 0` if you want those old overlay settings.

### Stdin updates

```sh
printf 'Hello\nworld\n\n' | ./build/release/example_runtime --offscreen \
  --retained -e - -E 24 -R 0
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
