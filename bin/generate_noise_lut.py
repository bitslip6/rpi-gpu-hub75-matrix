#!/usr/bin/env python3
"""Generate a deterministic, tileable 256x256 RGBA8 hardware-filtered noise LUT.

Channel layout (linear 8-bit data, no sRGB/gAMA chunks):
  R(x, y): Primary uniform 256x256 value noise plane
  G(x, y): R((x - 37) & 255, (y - 17) & 255)   [IQ 3D z+1 slice partner for R]
  B(x, y): Secondary decorrelated uniform 256x256 value noise plane
  A(x, y): B((x - 37) & 255, (y - 17) & 255)   [IQ 3D z+1 slice partner for B]

Because runtime_media.c uploads PNG rows top-down directly to OpenGL texels
(PNG row y -> OpenGL texel y) with GL_REPEAT and bilinear filtering, sampling
at ((p.xy + vec2(37.0, 17.0) * p.z + f.xy + 0.5) / 256.0) with textureLod(..., 0.0)
gives C1-continuous 3D value noise in 1 TMU tap:
  - 1-channel 3D noise: vec2 rg = textureLod(iChannel0, uv, 0.0).yx; mix(rg.x, rg.y, f.z)
  - 2-channel 3D noise: vec4 t  = textureLod(iChannel0, uv, 0.0);    mix(t.ga, t.rb, f.z)
  - 1-channel 2D noise: textureLod(iChannel0, (p + f + 0.5) / 256.0, 0.0).r
  - 2-channel 2D noise: textureLod(iChannel0, (p + f + 0.5) / 256.0, 0.0).rb
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import zlib
from pathlib import Path

SIZE = 256
SHIFT_X = 37
SHIFT_Y = 17
DEFAULT_SEED_R = 0x4855423735524731  # "HUB75RG1"
DEFAULT_SEED_B = 0x4855423735424132  # "HUB75BA2"
PNG_SIG = b"\x89PNG\r\n\x1a\n"


class SplitMix64:
    """Deterministic 64-bit PRNG with excellent statistical properties."""

    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)

    def randbelow(self, n: int) -> int:
        # Unbiased rejection sampling in [0, n)
        limit = (1 << 64) - ((1 << 64) % n)
        while True:
            r = self.next_u64()
            if r < limit:
                return r % n


def generate_uniform_plane(size: int, seed: int) -> bytearray:
    """Generate a size x size plane with an exact uniform 0..255 histogram."""
    total = size * size
    if total % 256 != 0:
        raise ValueError("size*size must be divisible by 256")
    reps = total // 256
    plane = bytearray(v for v in range(256) for _ in range(reps))
    rng = SplitMix64(seed)
    for i in range(total - 1, 0, -1):
        j = rng.randbelow(i + 1)
        plane[i], plane[j] = plane[j], plane[i]
    return plane


def build_rgba_lut(
    size: int = SIZE,
    shift_x: int = SHIFT_X,
    shift_y: int = SHIFT_Y,
    seed_r: int = DEFAULT_SEED_R,
    seed_b: int = DEFAULT_SEED_B,
) -> bytes:
    """Pack two decorrelated (shift_x, shift_y)-shifted 3D noise pairs into RGBA8."""
    plane_r = generate_uniform_plane(size, seed_r)
    plane_b = generate_uniform_plane(size, seed_b)
    mask = size - 1
    if size & mask != 0:
        raise ValueError("size must be a power of two")

    out = bytearray(size * size * 4)
    idx = 0
    for y in range(size):
        sy = (y - shift_y) & mask
        row_cur = y * size
        row_shift = sy * size
        for x in range(size):
            sx = (x - shift_x) & mask
            out[idx] = plane_r[row_cur + x]
            out[idx + 1] = plane_r[row_shift + sx]
            out[idx + 2] = plane_b[row_cur + x]
            out[idx + 3] = plane_b[row_shift + sx]
            idx += 4
    return bytes(out)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def encode_png_rgba8(rgba: bytes, width: int, height: int) -> bytes:
    """Encode raw RGBA8 bytes into a deterministic linear PNG (no sRGB/gAMA)."""
    expected = width * height * 4
    if len(rgba) != expected:
        raise ValueError(f"expected {expected} bytes, got {len(rgba)}")
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    stride = width * 4
    raw_rows = bytearray((stride + 1) * height)
    dst = 0
    for y in range(height):
        raw_rows[dst] = 0  # Filter type 0 (None): deterministic, optimal for white noise
        dst += 1
        src = y * stride
        raw_rows[dst : dst + stride] = rgba[src : src + stride]
        dst += stride
    idat = zlib.compress(bytes(raw_rows), level=9)
    return (
        PNG_SIG
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def decode_png_rgba8(data: bytes) -> tuple[int, int, bytes]:
    """Minimal stdlib PNG RGBA8 decoder for self-verification."""
    if not data.startswith(PNG_SIG):
        raise ValueError("invalid PNG signature")
    pos = len(PNG_SIG)
    width = height = 0
    idat_parts: list[bytes] = []
    while pos < len(data):
        length, tag = struct.unpack(">I4s", data[pos : pos + 8])
        pos += 8
        payload = data[pos : pos + length]
        (crc,) = struct.unpack(">I", data[pos + length : pos + length + 4])
        pos += length + 4
        if (zlib.crc32(tag + payload) & 0xFFFFFFFF) != crc:
            raise ValueError(f"CRC mismatch in chunk {tag!r}")
        if tag == b"IHDR":
            width, height, depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
            if (depth, color_type, comp, filt, interlace) != (8, 6, 0, 0, 0):
                raise ValueError(
                    f"unsupported PNG format: depth={depth} color={color_type}"
                )
        elif tag == b"IDAT":
            idat_parts.append(payload)
        elif tag == b"IEND":
            break
    raw = zlib.decompress(b"".join(idat_parts))
    stride = width * 4
    out = bytearray(width * height * 4)
    src = 0
    for y in range(height):
        flt = raw[src]
        src += 1
        if flt != 0:
            raise ValueError(f"unsupported PNG filter {flt} during verify")
        out[y * stride : (y + 1) * stride] = raw[src : src + stride]
        src += stride
    return width, height, bytes(out)


def verify_lut(
    rgba: bytes,
    size: int = SIZE,
    shift_x: int = SHIFT_X,
    shift_y: int = SHIFT_Y,
) -> dict[str, float]:
    """Audit exact shift invariance, histogram uniformity, and cross-correlation."""
    mask = size - 1
    total = size * size
    if len(rgba) != total * 4:
        raise AssertionError(f"unexpected byte count {len(rgba)}")

    hist_r = [0] * 256
    hist_b = [0] * 256
    sum_r = sum_b = 0.0
    for y in range(size):
        sy = (y - shift_y) & mask
        for x in range(size):
            sx = (x - shift_x) & mask
            i = (y * size + x) * 4
            j = (sy * size + sx) * 4
            r, g, b, a = rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]
            if g != rgba[j]:
                raise AssertionError(f"G mismatch at ({x},{y}): {g} != {rgba[j]}")
            if a != rgba[j + 2]:
                raise AssertionError(f"A mismatch at ({x},{y}): {a} != {rgba[j + 2]}")
            hist_r[r] += 1
            hist_b[b] += 1
            sum_r += r
            sum_b += b

    expected_bin = total // 256
    if any(c != expected_bin for c in hist_r) or any(c != expected_bin for c in hist_b):
        raise AssertionError("histogram is not strictly uniform")

    mean_r = sum_r / total
    mean_b = sum_b / total
    cov_rb = var_r = var_b = 0.0
    cov_rg = 0.0
    for i in range(0, total * 4, 4):
        dr = rgba[i] - mean_r
        dg = rgba[i + 1] - mean_r
        db = rgba[i + 2] - mean_b
        cov_rb += dr * db
        cov_rg += dr * dg
        var_r += dr * dr
        var_b += db * db

    corr_rb = cov_rb / math.sqrt(var_r * var_b)
    corr_rg = cov_rg / var_r
    if abs(corr_rb) > 0.02 or abs(corr_rg) > 0.02:
        raise AssertionError(
            f"excessive channel correlation: corr(R,B)={corr_rb:.4f}, corr(R,G)={corr_rg:.4f}"
        )

    # Verify bilinear z-slice boundary continuity across arbitrary fractional (x, y)
    # including wrap-around across x=255->0 and y=255->0.
    def bilerp(chan: int, u: float, v: float) -> float:
        x0 = math.floor(u)
        y0 = math.floor(v)
        fx = u - x0
        fy = v - y0
        x1 = (x0 + 1) & mask
        y1 = (y0 + 1) & mask
        x0 &= mask
        y0 &= mask
        c00 = rgba[(y0 * size + x0) * 4 + chan] / 255.0
        c10 = rgba[(y0 * size + x1) * 4 + chan] / 255.0
        c01 = rgba[(y1 * size + x0) * 4 + chan] / 255.0
        c11 = rgba[(y1 * size + x1) * 4 + chan] / 255.0
        return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (
            c01 * (1.0 - fx) + c11 * fx
        ) * fy

    max_seam_err = 0.0
    for z in (-3, -1, 0, 1, 7, 255, 256):
        for u in (-0.37, 0.0, 0.25, 127.73, 255.41, 255.99):
            for v in (-0.61, 0.0, 0.83, 191.12, 255.55, 255.98):
                # End of slice z (f.z == 1) uses R/B at uv(z); start of slice z+1 (f.z == 0) uses G/A at uv(z+1)
                u0 = u + shift_x * z
                v0 = v + shift_y * z
                u1 = u + shift_x * (z + 1)
                v1 = v + shift_y * (z + 1)
                max_seam_err = max(
                    max_seam_err,
                    abs(bilerp(0, u0, v0) - bilerp(1, u1, v1)),
                    abs(bilerp(2, u0, v0) - bilerp(3, u1, v1)),
                )
    if max_seam_err > 1e-12:
        raise AssertionError(f"z-slice seam error too large: {max_seam_err}")

    return {
        "mean_r": mean_r,
        "mean_b": mean_b,
        "corr_rb": corr_rb,
        "corr_rg": corr_rg,
        "max_seam_err": max_seam_err,
    }


def main(argv: list[str] | None = None) -> int:
    default_out = Path(__file__).resolve().parents[1] / "assets" / "noise_lut_256.png"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=default_out,
        help=f"Output PNG path (default: {default_out})",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify an existing PNG at --output instead of regenerating it",
    )
    args = parser.parse_args(argv)

    if args.verify:
        w, h, rgba = decode_png_rgba8(args.output.read_bytes())
        if (w, h) != (SIZE, SIZE):
            raise SystemExit(f"expected {SIZE}x{SIZE}, got {w}x{h}")
        stats = verify_lut(rgba)
        print(
            f"OK {args.output} ({w}x{h} RGBA8): "
            f"mean_r={stats['mean_r']:.2f} mean_b={stats['mean_b']:.2f} "
            f"corr(R,B)={stats['corr_rb']:+.5f} corr(R,G)={stats['corr_rg']:+.5f} "
            f"max_seam_err={stats['max_seam_err']:.1e}"
        )
        return 0

    rgba = build_rgba_lut()
    stats = verify_lut(rgba)
    png_bytes = encode_png_rgba8(rgba, SIZE, SIZE)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(png_bytes)

    # Round-trip decode verification
    w, h, decoded = decode_png_rgba8(args.output.read_bytes())
    assert (w, h) == (SIZE, SIZE) and decoded == rgba, "PNG round-trip mismatch"
    print(
        f"Generated {args.output} ({len(png_bytes)} bytes, {w}x{h} RGBA8): "
        f"mean_r={stats['mean_r']:.2f} mean_b={stats['mean_b']:.2f} "
        f"corr(R,B)={stats['corr_rb']:+.5f} corr(R,G)={stats['corr_rg']:+.5f} "
        f"max_seam_err={stats['max_seam_err']:.1e}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
