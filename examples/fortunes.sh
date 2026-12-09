#!/usr/bin/env bash
# Restart example_runtime for each fortune so its animation clock starts at zero.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
binary="$root/build/release/example_runtime"
media=
duration=
once=false
extra=()

usage() {
    printf '%s\n' \
        'Usage: examples/fortunes.sh [MOVIE_OR_SHADER] [options] [-- runtime-options...]' \
        '  --file PATH       Movie or shader background (optional)' \
        '  --binary PATH     Override example_runtime executable' \
        '  --duration N      Seconds per fortune; default: conservative width estimate' \
        '  --once            Display only one fortune' \
        '  -h, --help        Show help' \
        '' \
        'Defaults: fortune -s; 192x192 GPIO BCM, 90 FPS, 64px text at 70px/sec.' \
        'Put script options first; the first unrecognized option and everything' \
        'after it are passed to the runtime unchanged. -- is also supported.' \
        'Example: examples/fortunes.sh shaders/cartoon.glsl --brightness 100' \
        'Extra runtime options override display defaults. If changing text size,' \
        'position, speed, or media time scale, also supply --duration.' \
        'Runtime, font, and media paths resolve relative to your working directory.' \
        'Video loops reset the overlay clock; prefer clips longer than each fortune.'
}
fail() { printf 'fortunes: %s\n' "$*" >&2; exit 1; }
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --once) once=true; shift ;;
        --file|--binary|--duration)
            (($# >= 2)) || fail "missing value for $1"
            case "$1" in
                --file) media=$2 ;;
                --binary) binary=$2 ;;
                --duration) duration=$2 ;;
            esac
            shift 2 ;;
        --) shift; extra=("$@"); break ;;
        -*) extra=("$@"); break ;;
        *) [[ -z $media ]] || fail 'only one background file is allowed'
           media=$1; shift ;;
    esac
done
for option in "${extra[@]}"; do
    [[ $option != --frames && $option != -n ]] || fail '--frames/-n is managed by the script; use --duration instead'
done
[[ -z $duration || $duration =~ ^[1-9][0-9]*$ ]] || fail '--duration must be a positive integer'
[[ -x $binary ]] || fail "runtime not executable: $binary (build with make example-runtime)"
[[ -z $media || -f $media ]] || fail "background file not found: $media"
command -v fortune >/dev/null || fail 'fortune is not installed or not on PATH'

# Use an absolute default font path without changing the caller's working directory.
args=(--width 192 --height 192 --fps 90 --gpio --output-mode row-major
      --font "$root/assets/roboto" --text-position 220:64 --text-size 64
      --text-speed 70 --text-sine 0.9:8:1.1)
if [[ -n $media ]]; then
    args+=(--file "$media" --loop)
fi

child=
played=0
stop() {
    trap - INT TERM
    if [[ -n $child ]]; then
        kill -TERM "$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    fi
    exit 130
}
trap stop INT TERM
while true; do
    # Collapse whitespace, including blank lines inside a fortune. Pass the whole
    # message as one argv element rather than depending on stdin record framing.
    message=$(fortune -s | awk '{ for (i = 1; i <= NF; ++i) { printf "%s%s", sep, $i; sep = " " } }')
    [[ -n $message ]] || fail 'fortune returned an empty message'
    seconds=$duration
    if [[ -z $seconds ]]; then
        # At most roughly one 64px em per character, plus entry distance/margin.
        # This is intentionally conservative, not a measured glyph bounding box.
        seconds=$(( (220 + ${#message} * 64 + 69) / 70 + 2 ))
    fi
    printf 'fortunes: displaying for %ss: %s\n' "$seconds" "$message" >&2
    # Omit --frames: the default is unlimited, but explicit zero is invalid.
    # Final options enforce restart-per-fortune playback with a time limit.
    "$binary" "${args[@]}" "${extra[@]}" \
        --text "$message" --text-no-wrap --warmup 0 --seconds "$seconds" &
    child=$!
    status=0
    wait "$child" || status=$?
    child=
    if ((status != 0)); then
        printf 'fortunes: runtime exited with status %s; stopping playback\n' "$status" >&2
        exit "$status"
    fi
    played=$((played + 1))
    if [[ $once == true ]]; then
        break
    fi
    printf 'fortunes: completed fortune %s; loading the next fortune\n' "$played" >&2
done
