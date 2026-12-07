#!/usr/bin/env python3
"""Render Alkat's terminal-style logo and social card using only the stdlib."""

import argparse
from pathlib import Path
import struct
import zlib


ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 1280, 640
BACKGROUND, INK, MUTED = 16, 236, 177

# Drawn on a five-by-seven grid. Outlined shapes and text never depend on an
# installed font or on the machine used to produce the assets.
FONT = {
    "A": (14, 17, 17, 31, 17, 17, 17),
    "D": (30, 17, 17, 17, 17, 17, 30),
    "E": (31, 16, 16, 30, 16, 16, 31),
    "G": (14, 17, 16, 23, 17, 17, 14),
    "I": (14, 4, 4, 4, 4, 4, 14),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17),
    "N": (17, 25, 21, 19, 17, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14),
    "P": (30, 17, 17, 30, 16, 16, 16),
    "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30),
    "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14),
    "C": (14, 17, 16, 16, 16, 17, 14),
    "a": (0, 0, 14, 1, 15, 17, 15),
    "e": (0, 0, 14, 17, 31, 16, 15),
    "k": (16, 16, 18, 20, 24, 20, 18),
    "l": (12, 4, 4, 4, 4, 4, 14),
    "t": (4, 4, 31, 4, 4, 4, 3),
    " ": (0,) * 7,
    ".": (0, 0, 0, 0, 0, 0, 4),
    ":": (0, 0, 4, 0, 0, 4, 0),
    "+": (0, 0, 4, 14, 4, 0, 0),
    "/": (1, 1, 2, 4, 8, 16, 16),
    "#": (0, 10, 31, 10, 31, 10, 0),
}

# Isometric projection of the three visible cube faces. Each face is sampled
# at the centers of one shared character grid, like a text-mode renderer.
FACES = (
    ((0, -210), (204, -108), (0, -6), (-204, -108)),
    ((-204, -108), (0, -6), (0, 206), (-204, 104)),
    ((0, -6), (204, -108), (204, 104), (0, 206)),
)


def inside(x, y, face):
    return all(
        (bx - ax) * (y - ay) - (by - ay) * (x - ax) >= 0
        for (ax, ay), (bx, by) in zip(face, face[1:] + face[:1])
    )


def glyph(character, x, y, scale, gray):
    for row, bits in enumerate(FONT[character]):
        # Merge adjacent lit pixels into one horizontal rectangle.
        col = 0
        while col < 5:
            if not bits & (16 >> col):
                col += 1
                continue
            start = col
            while col < 5 and bits & (16 >> col):
                col += 1
            yield x + start * scale, y + row * scale, (col - start) * scale, scale, gray


def label(text, x, y, scale, gray):
    for i, character in enumerate(text):
        yield from glyph(character, x + 6 * scale * i, y, scale, gray)


def cube(cx, cy):
    # At quarter size, a four-pixel glyph stroke still spans a full pixel.
    # Keep whole cells on that grid so the card holds up as a feed thumbnail.
    for row, y in enumerate(range(-200, 201, 24)):
        for col, x in enumerate(range(-192, 193, 24)):
            for face, polygon in enumerate(FACES):
                if not inside(x, y, polygon):
                    continue
                dither = (row + col) % 4
                if face == 0:
                    character = "+++#"[dither]
                    gray = 235
                elif face == 1:
                    character = ":+#+"[dither]
                    gray = 190
                else:
                    character = "/+//"[dither]
                    gray = 140
                yield from glyph(character, cx + x - 8, cy + y - 12, 4, gray)
                break


def logo_svg():
    layers = {}
    for x, y, w, h, gray in cube(256, 258):
        layers.setdefault(gray, []).append(f"M{x} {y}h{w}v{h}h{-w}z")
    paths = "\n".join(
        f'  <path fill="#{gray:02x}{gray:02x}{gray:02x}" d="{"".join(parts)}"/>'
        for gray, parts in sorted(layers.items())
    )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" '
        'width="512" height="512" role="img" aria-labelledby="title" '
        'shape-rendering="crispEdges">\n'
        '  <title id="title">Alkat ASCII cube</title>\n'
        '  <rect width="512" height="512" fill="#101010"/>\n'
        f"{paths}\n</svg>\n"
    ).encode()


def chunk(kind, data):
    return (
        struct.pack(">I", len(data)) + kind + data
        + struct.pack(">I", zlib.crc32(kind + data))
    )


def social_png():
    # One grayscale byte per pixel, with a PNG filter byte before each row.
    stride = WIDTH + 1
    pixels = bytearray((b"\x00" + bytes([BACKGROUND]) * WIDTH) * HEIGHT)
    rectangles = (
        *label("Alkat", 112, 200, 20, INK),
        *label("STATISTICAL MODEL", 112, 388, 4, MUTED),
        *label("COMPILER", 112, 428, 4, MUTED),
        *cube(920, 320),
    )
    for x, y, w, h, gray in rectangles:
        span = bytes([gray]) * w
        for row in range(y, y + h):
            start = row * stride + x + 1
            pixels[start:start + w] = span
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(pixels, 9))
        + chunk(b"IEND", b"")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare assets without writing")
    args = parser.parse_args()
    assets = {"logo.svg": logo_svg(), "social-preview.png": social_png()}
    if args.check:
        stale = [
            name for name, data in assets.items()
            if not (ROOT / name).is_file() or (ROOT / name).read_bytes() != data
        ]
        if stale:
            parser.exit(1, f"Missing or stale assets: {', '.join(stale)}\n")
    else:
        for name, data in assets.items():
            (ROOT / name).write_bytes(data)


if __name__ == "__main__":
    main()
