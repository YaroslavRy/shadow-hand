"""Visual tokens for the native diagnostics UI.

Colors follow the "Specimen Lab" identity of yaroslavry.github.io
(css/tokens.css): deep purple surfaces, a warm magenta accent, sharp 3px
corners. All values are RGB.

Data-viz rules applied here:
- Every chart in the panel is single-series, so marks share one accent.
- Magnitude on the tactile map uses one sequential magenta ramp (validated:
  monotone lightness, one hue, light end >= 2:1 against the panel). Zero
  contact is drawn as an empty outlined cell, not the ramp's first step.
- Small text uses inks with >= 4.5:1 contrast on the panel; the site's
  `--text-faint` (3.9:1) is used only for rules and gridlines.
"""

from __future__ import annotations

from dataclasses import dataclass, field

RGB = tuple[int, int, int]


def hex_rgb(value: str) -> RGB:
    value = value.lstrip("#")
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


@dataclass(frozen=True)
class DiagnosticsPalette:
    page: RGB = hex_rgb("#241531")  # --bg-deep
    panel: RGB = hex_rgb("#2B1A3B")  # chart surface
    panel_raised: RGB = hex_rgb("#33204A")  # stat tiles
    line: RGB = hex_rgb("#5E2D6B")  # --line: panel borders, empty cells
    grid: RGB = hex_rgb("#3D2752")  # recessive gridlines and bar tracks
    rule: RGB = hex_rgb("#8676A0")  # --text-faint: axis rules only
    accent: RGB = hex_rgb("#C24B86")  # --accent: the single series color
    text: RGB = hex_rgb("#EDE3EC")  # --text, 12.8:1
    text_muted: RGB = hex_rgb("#BAA2B7")  # --text-muted, 6.8:1
    text_label: RGB = hex_rgb("#9C8BB5")  # lifted --text-faint, 5.2:1
    # Sequential ramp, low -> high magnitude (dark mode: dim -> bright).
    ramp: tuple[RGB, ...] = field(
        default_factory=lambda: tuple(
            hex_rgb(h) for h in ("#8A2F70", "#A83C7D", "#C24B86", "#D86E9E", "#EC9CC0")
        )
    )

    def ramp_at(self, t: float) -> RGB:
        """Interpolate the sequential ramp at t in [0, 1]."""
        t = max(0.0, min(1.0, float(t)))
        steps = self.ramp
        pos = t * (len(steps) - 1)
        i = min(int(pos), len(steps) - 2)
        f = pos - i
        a, b = steps[i], steps[i + 1]
        return tuple(round(a[k] + (b[k] - a[k]) * f) for k in range(3))  # type: ignore[return-value]


DEFAULT_PALETTE = DiagnosticsPalette()
