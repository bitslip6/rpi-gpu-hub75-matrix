#!/usr/bin/env python3
"""Generate a deterministic 1024x32 RGBA8 2-octave periodic 3D gyroid LUT for V3D 7.1.

Sizing rationale (Raspberry Pi 5 / VideoCore VII):
  - 32 Z-slices x 32x32 texels = 1024x32 RGBA8 = 128 KiB raw footprint.
  - Fits inside V3D 7.1's L2T texture cache (~109 FPS on clouds4.glsl), whereas a
    64x64x32 (2048x64 = 512 KiB) strip spills L2T and drops to ~53 FPS with
    identical visual output.
  - Horizontal 1D strip layout eliminates 2D tile division/modulo in GLSL and lets
    GL_REPEAT wrap Y natively with zero Y guard padding (32 periodic Y samples).
  - Each 32-texel X tile stores 30 periodic X samples (lx = 1..30) bracketed by
    1 wrap guard texel on each side (lx = 0 -> sample 29, lx = 31 -> sample 0),
    guaranteeing zero cross-tile bilinear bleed.

Channel layout (linear 8-bit data, no sRGB/gAMA chunks):
  R: 2-octave warped Protean gyroid billow at slice z       (normalized by 2.355)
  G: 2-octave warped Protean gyroid billow at slice (z+1)%32
  B: Sharpened 2-octave fibrous filament ridge at slice z   (normalized by 0.35)
  A: Sharpened 2-octave fibrous filament ridge at slice (z+1)%32
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import zlib
from pathlib import Path

NX_TILE = 32
NX_PERIOD = NX_TILE - 2  # 30 unique periodic samples + 2 wrap guard texels
NY = 32
NZ = 32
WIDTH = NZ * NX_TILE  # 1024
HEIGHT = NY           # 32
PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _gyroid(x: float, y: float, z: float) -> float:
    tau = 2.0 * math.pi
    return (
        math.cos(tau * x) * math.sin(tau * y)
        + math.cos(tau * y) * math.sin(tau * z)
        + math.cos(tau * z) * math.sin(tau * x)
    )


def eval_2oct_gyroid(x: float, y: float, z: float) -> tuple[float, float]:
    """Evaluate exact [0, 1)^3-periodic 2-octave warped Protean gyroid + ridge."""
    tau = 2.0 * math.pi
    amp = 0.036
    wx = x + amp * math.sin(tau * z)
    wy = y + amp * math.sin(tau * x)
    wz = z + amp * math.sin(tau * y)
    g0 = abs(_gyroid(wx, wy, wz))  # [0, 1.5]

    # Exact [0, 1)^3-periodic 2nd octave: scale 2.0, axis-permuted + cross-warped
    u1 = 2.0 * wy + 0.13 + amp * math.sin(tau * (2.0 * wx + 0.37))
    v1 = 2.0 * wz + 0.41 + amp * math.sin(tau * (2.0 * wy + 0.19))
    w1 = -2.0 * wx + 0.67 + amp * math.sin(tau * (2.0 * wz + 0.53))
    g1 = abs(_gyroid(u1, v1, w1))  # [0, 1.5]

    billow = min(1.0, (g0 + 0.57 * g1) / 2.355)
    ridge = min(1.0, (g0 * (0.090 + 0.026 * g0) + g1 * (0.052 + 0.036 * g1)) / 0.35)
    return billow, ridge


def build_gyroid_lut() -> bytes:
    """Bake 32x30x32 periodic 2-octave gyroid into 1024x32 RGBA8 strip."""
    slices: list[list[list[tuple[int, int]]]] = []
    for iz in range(NZ):
        z = iz / NZ
        sl: list[list[tuple[int, int]]] = []
        for ty in range(NY):
            yf = ty / NY
            row: list[tuple[int, int]] = []
            for lx in range(NX_TILE):
                xf = ((lx - 1) % NX_PERIOD) / NX_PERIOD
                b, r = eval_2oct_gyroid(xf, yf, z)
                row.append((int(round(b * 255.0)), int(round(r * 255.0))))
            sl.append(row)
        slices.append(sl)

    out = bytearray(WIDTH * HEIGHT * 4)
    for iz in range(NZ):
        iz1 = (iz + 1) % NZ
        bx = iz * NX_TILE
        sl0 = slices[iz]
        sl1 = slices[iz1]
        for ty in range(NY):
            row0 = sl0[ty]
            row1 = sl1[ty]
            base = (ty * WIDTH + bx) * 4
            for lx in range(NX_TILE):
                b0, r0 = row0[lx]
                b1, r1 = row1[lx]
                idx = base + lx * 4
                out[idx] = b0
                out[idx + 1] = b1
                out[idx + 2] = r0
                out[idx + 3] = r1
    return bytes(out)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def encode_png_rgba8(rgba: bytes, width: int, height: int) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    stride = width * 4
    raw_rows = bytearray((stride + 1) * height)
    dst = 0
    for y in range(height):
        raw_rows[dst] = 0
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
                raise ValueError(f"unsupported PNG format: depth={depth} color={color_type}")
        elif tag == b"IDAT":
            idat_parts.append(payload)
        elif tag == b"IEND":
            break
    raw = zlib.decompress(b"".join(idat_parts))
    stride = width * 4
    out = bytearray(width * height * 4)
    src = 0
    for y in range(height):
        if raw[src] != 0:
            raise ValueError(f"unsupported PNG filter {raw[src]}")
        src += 1
        out[y * stride : (y + 1) * stride] = raw[src : src + stride]
        src += stride
    return width, height, bytes(out)


def verify_lut(rgba: bytes) -> dict[str, float]:
    """Verify exact Z-slice pairing and X guard-texel periodicity."""
    if len(rgba) != WIDTH * HEIGHT * 4:
        raise AssertionError(f"unexpected byte size {len(rgba)}")

    def px(x: int, y: int) -> tuple[int, int, int, int]:
        i = (y * WIDTH + x) * 4
        return rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]

    # 1. Verify exact Z-slice pairing: G/A of slice iz == R/B of slice (iz+1)%NZ
    # 2. Verify X wrap guards: lx=0 == lx=NX_PERIOD, lx=NX_TILE-1 == lx=1
    sum_r = sum_b = 0.0
    for iz in range(NZ):
        iz1 = (iz + 1) % NZ
        bx0 = iz * NX_TILE
        bx1 = iz1 * NX_TILE
        for y in range(HEIGHT):
            if px(bx0 + 0, y) != px(bx0 + NX_PERIOD, y):
                raise AssertionError(f"left guard mismatch at slice {iz}, y={y}")
            if px(bx0 + NX_TILE - 1, y) != px(bx0 + 1, y):
                raise AssertionError(f"right guard mismatch at slice {iz}, y={y}")
            for lx in range(NX_TILE):
                r0, g0, b0, a0 = px(bx0 + lx, y)
                r1, _, b1, _ = px(bx1 + lx, y)
                if g0 != r1 or a0 != b1:
                    raise AssertionError(f"Z-slice mismatch at slice {iz} ({lx},{y})")
                sum_r += r0
                sum_b += b0

    # 3. Verify trilinear boundary continuity at X=1, Y=1, Z=1 wrap planes
    def sample(x: float, y: float, z: float) -> tuple[float, float]:
        fx = x - math.floor(x)
        fy = y - math.floor(y)
        fz = z - math.floor(z)
        zf = fz * NZ
        iz = int(math.floor(zf)) % NZ
        tz = zf - math.floor(zf)
        u = iz * NX_TILE + fx * NX_PERIOD + 1.0  # texel index space
        v = fy * NY
        x0 = int(math.floor(u))
        y0 = int(math.floor(v)) % NY
        x1 = x0 + 1
        y1 = (y0 + 1) % NY
        wx = u - x0
        wy = v - math.floor(v)
        c00 = px(x0, y0)
        c10 = px(x1, y0)
        c01 = px(x0, y1)
        c11 = px(x1, y1)
        vals = [
            ((c00[c] * (1 - wx) + c10[c] * wx) * (1 - wy)
             + (c01[c] * (1 - wx) + c11[c] * wx) * wy) / 255.0
            for c in range(4)
        ]
        return (
            vals[0] * (1 - tz) + vals[1] * tz,
            vals[2] * (1 - tz) + vals[3] * tz,
        )

    max_seam = 0.0
    for a in (0.13, 0.47, 0.89):
        for b in (0.21, 0.63, 0.94):
            # X wrap, Y wrap, Z wrap
            for p0, p1 in (
                ((0.0, a, b), (1.0 - 1e-9, a, b)),
                ((a, 0.0, b), (a, 1.0 - 1e-9, b)),
                ((a, b, 0.0), (a, b, 1.0 - 1e-9)),
            ):
                s0 = sample(*p0)
                s1 = sample(*p1)
                max_seam = max(max_seam, abs(s0[0] - s1[0]), abs(s0[1] - s1[1]))

    if max_seam > 1e-6:
        raise AssertionError(f"boundary seam too large: {max_seam}")

    n = WIDTH * HEIGHT
    return {"mean_billow": sum_r / n, "mean_ridge": sum_b / n, "max_seam": max_seam}


def main(argv: list[str] | None = None) -> int:
    default_out = Path(__file__).resolve().parents[1] / "assets" / "gyroid_lut_1024x32.png"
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
        if (w, h) != (WIDTH, HEIGHT):
            raise SystemExit(f"expected {WIDTH}x{HEIGHT}, got {w}x{h}")
        stats = verify_lut(rgba)
        print(
            f"OK {args.output} ({w}x{h} RGBA8, {w*h*4//1024} KiB): "
            f"mean_billow={stats['mean_billow']:.2f} mean_ridge={stats['mean_ridge']:.2f} "
            f"max_seam={stats['max_seam']:.1e}"
        )
        return 0

    rgba = build_gyroid_lut()
    stats = verify_lut(rgba)
    png_bytes = encode_png_rgba8(rgba, WIDTH, HEIGHT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(png_bytes)
    w, h, decoded = decode_png_rgba8(args.output.read_bytes())
    assert (w, h) == (WIDTH, HEIGHT) and decoded == rgba, "PNG round-trip mismatch"
    print(
        f"Generated {args.output} ({len(png_bytes)} bytes, {w}x{h} RGBA8, {w*h*4//1024} KiB): "
        f"mean_billow={stats['mean_billow']:.2f} mean_ridge={stats['mean_ridge']:.2f} "
        f"max_seam={stats['max_seam']:.1e}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
