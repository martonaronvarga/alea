# Alkat brand assets

[The logo](logo.svg) and [the GitHub social card](social-preview.png) use
the same isometric cube. The renderer projects three faces onto a character
grid and draws each glyph from fixed pixel patterns. It uses no fonts,
external image inputs, or image-generation model.

Run `python3 .github/render-brand.py` from the repository root to regenerate
both assets, or add `--check` to verify them without writing. The social card is
a 1280 × 640 grayscale PNG for GitHub’s repository settings.
