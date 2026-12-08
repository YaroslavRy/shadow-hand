"""Drawing primitives for the native diagnostics UI.

Everything is drawn with Pillow at `SUPERSAMPLE`x and downsampled, which gives
anti-aliased shapes and real typography (Inter / JetBrains Mono / Space
Grotesk, bundled under ./fonts, OFL-licensed). Callers use logical pixels.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .palette import RGB, DiagnosticsPalette

SUPERSAMPLE = 2
FONT_DIR = Path(__file__).parent / "fonts"
WEIGHTS = {
    "Light": 300,
    "Regular": 400,
    "Medium": 500,
    "SemiBold": 600,
    "Bold": 700,
}
FONT_FILES = {
    "body": "Inter.ttf",
    "mono": "JetBrainsMono.ttf",
    "display": "SpaceGrotesk.ttf",
}


@lru_cache(maxsize=64)
def font(family: str, size: float, weight: str = "Regular") -> ImageFont.FreeTypeFont:
    """Load a bundled font at a logical size; falls back to Pillow's default."""
    px = max(1, round(size * SUPERSAMPLE))
    try:
        f = ImageFont.truetype(str(FONT_DIR / FONT_FILES[family]), px)
    except OSError:
        return ImageFont.load_default(px)
    try:
        values = []
        for axis in f.get_variation_axes():
            name = axis["name"].decode() if isinstance(axis["name"], bytes) else axis["name"]
            if name.lower() == "weight":
                target = WEIGHTS.get(weight, 400)
            elif name.lower() == "optical size":
                target = size
            else:
                target = axis["default"]
            values.append(max(axis["minimum"], min(axis["maximum"], target)))
        f.set_variation_by_axes(values)
    except (OSError, ValueError):
        pass
    return f


class Painter:
    """A Pillow canvas addressed in logical pixels."""

    def __init__(self, width: int, height: int, background: RGB) -> None:
        self.width = width
        self.height = height
        self.image = Image.new("RGB", (width * SUPERSAMPLE, height * SUPERSAMPLE), background)
        self.draw = ImageDraw.Draw(self.image, "RGBA")

    @staticmethod
    def _s(v: float) -> int:
        return round(v * SUPERSAMPLE)

    def _box(self, x: float, y: float, w: float, h: float) -> list[int]:
        s = self._s
        x0, y0 = s(x), s(y)
        return [x0, y0, max(x0, s(x + w) - 1), max(y0, s(y + h) - 1)]

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: RGB | tuple[int, int, int, int] | None = None,
        outline: RGB | None = None,
        radius: float = 0,
        corners: tuple[bool, bool, bool, bool] | None = None,
        width: float = 1,
    ) -> None:
        if w <= 0 or h <= 0:
            return
        box = self._box(x, y, w, h)
        # Pillow needs the radius strictly below half the box when only some
        # corners are rounded.
        max_r = (min(box[2] - box[0], box[3] - box[1]) - 1) // 2 - 1
        self.draw.rounded_rectangle(
            box,
            radius=max(0, min(self._s(radius), max_r)),
            fill=fill,
            outline=outline,
            width=max(1, self._s(width)) if outline else 0,
            corners=corners,
        )

    def line(self, points: list[tuple[float, float]], color: RGB, width: float = 1) -> None:
        if len(points) < 2:
            return
        self.draw.line(
            [(self._s(x), self._s(y)) for x, y in points],
            fill=color,
            width=max(1, self._s(width)),
            joint="curve",
        )

    def polygon(self, points: list[tuple[float, float]], fill: tuple[int, int, int, int]) -> None:
        self.draw.polygon([(self._s(x), self._s(y)) for x, y in points], fill=fill)

    def circle(self, cx: float, cy: float, r: float, *, fill: RGB, ring: RGB | None = None,
               ring_width: float = 2) -> None:
        if ring is not None:
            rr = r + ring_width
            self.draw.ellipse(
                [self._s(cx - rr), self._s(cy - rr), self._s(cx + rr), self._s(cy + rr)], fill=ring
            )
        self.draw.ellipse(
            [self._s(cx - r), self._s(cy - r), self._s(cx + r), self._s(cy + r)], fill=fill
        )

    def text(
        self,
        x: float,
        y: float,
        value: str,
        *,
        family: str = "body",
        size: float = 12,
        weight: str = "Regular",
        color: RGB,
        anchor: str = "ls",
    ) -> None:
        """Draw text; `anchor` uses Pillow's two-letter codes (ls = left-baseline)."""
        self.draw.text(
            (self._s(x), self._s(y)),
            value,
            font=font(family, size, weight),
            fill=color,
            anchor=anchor,
        )

    def text_width(self, value: str, *, family: str = "body", size: float = 12,
                   weight: str = "Regular") -> float:
        return font(family, size, weight).getlength(value) / SUPERSAMPLE

    def label(self, x: float, y: float, value: str, *, color: RGB, size: float = 9.5,
              tracking: float = 0.14, anchor_right: bool = False) -> None:
        """Mono uppercase label with letter-spacing, like the site's `.label`."""
        value = value.upper()
        f = font("mono", size, "Medium")
        advance = [f.getlength(ch) / SUPERSAMPLE + size * tracking for ch in value]
        total = sum(advance) - (size * tracking if value else 0)
        cx = x - total if anchor_right else x
        for ch, adv in zip(value, advance):
            self.draw.text((self._s(cx), self._s(y)), ch, font=f, fill=color, anchor="ls")
            cx += adv

    def panel(self, rect: tuple[int, int, int, int], title: str, palette: DiagnosticsPalette,
              *, note: str = "") -> tuple[int, int, int, int]:
        """Draw a titled panel; returns the content rect below the title."""
        x, y, w, h = rect
        self.rect(x, y, w, h, fill=palette.panel, outline=palette.line, radius=3)
        self.rect(x + 14, y + 14, 6, 6, fill=palette.accent, radius=1)
        self.label(x + 26, y + 21, title, color=palette.text_muted)
        if note:
            self.label(x + w - 14, y + 21, note, color=palette.text_label, size=8.5,
                       tracking=0.08, anchor_right=True)
        return (x + 14, y + 34, w - 28, h - 46)

    def to_bgr(self, scale: int = 1) -> np.ndarray:
        """Return a BGR uint8 array for OpenCV at `scale` x the logical size.

        scale=1 downsamples (supersampled anti-aliasing for standard displays);
        scale=SUPERSAMPLE returns the canvas as drawn, for Retina displays.
        """
        factor = SUPERSAMPLE // max(1, min(scale, SUPERSAMPLE))
        # An integer box reduction is the right filter for supersampling, and
        # several times faster than a general resize.
        img = self.image.reduce(factor) if factor > 1 else self.image
        return np.ascontiguousarray(np.asarray(img)[:, :, ::-1])
