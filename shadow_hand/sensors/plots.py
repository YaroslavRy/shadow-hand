"""Tiny image renderers for sensor evaluation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .dashboard import FINGER_ORDER, DashboardState
from .ui import (
    DEFAULT_DIAGNOSTICS_LAYOUT,
    DEFAULT_PALETTE,
    DiagnosticsLayout,
    DiagnosticsPalette,
    Painter,
)


@dataclass
class SignalHistory:
    maxlen: int = 120
    total_contact: deque[float] = field(default_factory=lambda: deque(maxlen=120))
    ema_contact: float = 0.0
    peak_hold: float = 0.0

    def __post_init__(self) -> None:
        self.total_contact = deque(self.total_contact, maxlen=self.maxlen)

    def append(self, value: float) -> None:
        value = float(value)
        self.total_contact.append(value)
        alpha = 0.88
        self.ema_contact = alpha * self.ema_contact + (1.0 - alpha) * value
        self.peak_hold = max(value, self.peak_hold * 0.965)

    def values(self) -> list[float]:
        return list(self.total_contact)

    def rolling_mean(self, window: int = 12) -> float:
        values = self.values()
        if not values:
            return 0.0
        tail = values[-max(1, window):]
        return float(sum(tail) / len(tail))

    def static_contact(self) -> float:
        return float(self.ema_contact)

    def held_peak(self) -> float:
        return float(self.peak_hold)


# ---------------------------------------------------------------------------
# Chart pieces. Each draws into a content rect of a Painter (logical px).
# ---------------------------------------------------------------------------

Rect = tuple[float, float, float, float]

CHANNEL_GROUPS = (
    ("Fingertips", ("thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip")),
    ("Finger pads", ("thumb_pad", "index_pad", "middle_pad", "ring_pad", "pinky_pad")),
    ("Palm", ("palm_radial", "palm_center", "palm_ulnar")),
)

# Hand map geometry in a 100 x 100 box (right hand, palm toward the viewer).
# Each finger: (x, top offset) for a 12-wide column with a tip and a pad cell.
_FINGER_COLUMNS = {"index": (36, 6), "middle": (52, 0), "ring": (68, 5), "pinky": (84, 14)}
_HAND_CELLS: dict[str, tuple[float, float, float, float]] = {}
for _name, (_x, _dy) in _FINGER_COLUMNS.items():
    _HAND_CELLS[f"{_name}_tip"] = (_x, 6 + _dy, 12, 14)
    _HAND_CELLS[f"{_name}_pad"] = (_x, 22 + _dy, 12, 16)
_HAND_CELLS.update(
    {
        "thumb_tip": (4, 46, 13, 13),
        "thumb_pad": (14, 61, 15, 14),
        "palm_radial": (34, 50, 18, 30),
        "palm_center": (54, 50, 18, 30),
        "palm_ulnar": (74, 50, 18, 30),
    }
)
_FINGER_INITIALS = {"thumb": "T", "index": "I", "middle": "M", "ring": "R", "pinky": "P"}


def _nice_ceiling(value: float) -> float:
    """Round up to 1, 2, 2.5 or 5 x 10^k so axis ticks read cleanly."""
    value = max(value, 1e-6)
    exponent = np.floor(np.log10(value))
    base = 10.0 ** exponent
    for step in (1.0, 2.0, 2.5, 5.0, 10.0):
        if value <= step * base + 1e-12:
            return float(step * base)
    return float(10.0 * base)


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _hbar(p: Painter, x: float, y: float, w: float, h: float, fraction: float,
          palette: DiagnosticsPalette) -> None:
    """Track + fill; the fill is anchored at the baseline with a rounded data end."""
    p.rect(x, y, w, h, fill=palette.grid, radius=h / 2)
    fill_w = max(0.0, min(1.0, fraction)) * w
    if fill_w >= 1.0:
        p.rect(x, y, max(fill_w, h / 2), h, fill=palette.accent, radius=min(4, h / 2),
               corners=(False, True, True, False))


def draw_stat_tile(p: Painter, rect: Rect, label: str, value: str, note: str,
                   palette: DiagnosticsPalette) -> None:
    x, y, w, h = rect
    p.rect(x, y, w, h, fill=palette.panel_raised, outline=palette.line, radius=3)
    p.label(x + 14, y + 22, label, color=palette.text_label, size=8.5, tracking=0.12)
    p.text(x + 14, y + 52, value, size=24, weight="SemiBold", color=palette.text)
    p.text(x + 14, y + h - 10, note, family="mono", size=9, color=palette.text_label)


def draw_trace(p: Painter, rect: Rect, history: SignalHistory, palette: DiagnosticsPalette,
               *, seconds: float) -> None:
    x, y, w, h = rect
    left, bottom, right_pad = 40, 20, 58
    px, py, pw, ph = x + left, y + 6, w - left - right_pad, h - bottom - 6
    values = [max(0.0, v) for v in history.values()]

    y_max = _nice_ceiling(max(values + [history.held_peak(), 0.05]))
    for frac in (0.0, 0.5, 1.0):
        gy = py + ph - frac * ph
        p.line([(px, gy), (px + pw, gy)], palette.line if frac == 0 else palette.grid, 1)
        tick = y_max * frac
        p.text(px - 8, gy, f"{tick:.3f}" if y_max < 0.1 else f"{tick:.2f}", family="mono", size=9,
               color=palette.text_label, anchor="rm")
    for frac, text in ((0.0, f"-{seconds:.0f} s"), (0.5, f"-{seconds / 2:.0f} s"), (1.0, "now")):
        anchor = "ls" if frac == 0 else ("ms" if frac == 0.5 else "rs")
        p.text(px + frac * pw, y + h - 2, text, family="mono", size=9,
               color=palette.text_label, anchor=anchor)

    if len(values) < 2:
        p.text(px + pw / 2, py + ph / 2, "waiting for contact data", size=11.5,
               color=palette.text_label, anchor="mm")
        return

    span = max(1, history.maxlen - 1)
    n = len(values)
    pts = [
        (px + pw - (n - 1 - i) / span * pw, py + ph - min(v / y_max, 1.0) * ph)
        for i, v in enumerate(values)
    ]
    base = py + ph
    p.polygon([(pts[0][0], base), *pts, (pts[-1][0], base)], fill=(*palette.accent, 38))
    p.line(pts, palette.accent, 2)
    ex, ey = pts[-1]
    p.circle(ex, ey, 4, fill=palette.accent, ring=palette.panel)
    p.text(ex + 10, ey, _fmt(values[-1]), family="mono", size=11, weight="Medium",
           color=palette.text, anchor="lm")


def draw_finger_bars(p: Painter, rect: Rect, state: DashboardState,
                     palette: DiagnosticsPalette, *, full_scale: float) -> None:
    x, y, w, h = rect
    row_h = min(30.0, h / len(FINGER_ORDER))
    label_w, value_w = 60, 52
    for i, finger in enumerate(FINGER_ORDER):
        value = float(state.finger_totals.get(finger, 0.0))
        cy = y + i * row_h + row_h / 2
        p.text(x, cy, finger.capitalize(), size=12, color=palette.text_muted, anchor="lm")
        _hbar(p, x + label_w, cy - 4, w - label_w - value_w - 8, 8, value / full_scale, palette)
        p.text(x + w, cy, _fmt(value), family="mono", size=10.5,
               color=palette.text if value > 0 else palette.text_label, anchor="rm")


def draw_hand_map(p: Painter, rect: Rect, state: DashboardState,
                  palette: DiagnosticsPalette, *, full_scale: float) -> None:
    x, y, w, h = rect
    legend_h = 30
    # Fit the cells' bounding box (plus room for the finger initials) to the rect.
    bx0 = min(c[0] for c in _HAND_CELLS.values())
    by0 = min(c[1] for c in _HAND_CELLS.values()) - 8
    bx1 = max(c[0] + c[2] for c in _HAND_CELLS.values())
    by1 = max(c[1] + c[3] for c in _HAND_CELLS.values())
    k = min(w / (bx1 - bx0), (h - legend_h) / (by1 - by0))
    ox = x + (w - (bx1 - bx0) * k) / 2 - bx0 * k
    oy = y + (h - legend_h - (by1 - by0) * k) / 2 - by0 * k

    peak_region = max(state.region_values, key=state.region_values.get, default=None)
    if peak_region is not None and state.region_values[peak_region] <= 0:
        peak_region = None

    for region, (cx, cy, cw, ch) in _HAND_CELLS.items():
        rx, ry, rw, rh = ox + cx * k, oy + cy * k, cw * k, ch * k
        t = float(state.normalized_regions.get(region, 0.0))
        if t <= 0:
            p.rect(rx, ry, rw, rh, outline=palette.line, radius=3, width=1)
        else:
            p.rect(rx, ry, rw, rh, fill=palette.ramp_at(t), radius=3)
        if region == peak_region:
            p.rect(rx - 3, ry - 3, rw + 6, rh + 6, outline=palette.text, radius=4, width=1.5)

    for finger, (cx, dy) in _FINGER_COLUMNS.items():
        p.text(ox + (cx + 6) * k, oy + (6 + dy) * k - 5, _FINGER_INITIALS[finger],
               family="mono", size=8.5, color=palette.text_label, anchor="ms")
    tx, ty, _, _ = _HAND_CELLS["thumb_tip"]
    p.text(ox + (tx + 6.5) * k, oy + ty * k - 5, "T", family="mono", size=8.5,
           color=palette.text_label, anchor="ms")

    # Legend: empty swatch, then the continuous ramp with its end values.
    ly = y + h - 8
    p.rect(x + 4, ly - 7, 10, 10, outline=palette.line, radius=2)
    p.text(x + 18, ly, "0", family="mono", size=9, color=palette.text_label)
    bar_x, bar_w = x + 40, max(40.0, w - 96)
    slices = 48
    for i in range(slices):
        p.rect(bar_x + i * bar_w / slices, ly - 6, bar_w / slices + 0.6, 8,
               fill=palette.ramp_at(i / (slices - 1)))
    p.text(bar_x + bar_w + 6, ly, f"{full_scale:.2f}+", family="mono", size=9,
           color=palette.text_label)


def draw_channels(p: Painter, rect: Rect, state: DashboardState, palette: DiagnosticsPalette,
                  *, full_scale: float, peak_sensor: tuple[str, float],
                  actuator_rows: list[tuple[str, float]]) -> None:
    x, y, w, h = rect
    row_h, label_w, value_w = 23, 62, 52
    cy = y + 4
    for title, regions in CHANNEL_GROUPS:
        p.label(x, cy + 8, title, color=palette.text_label, size=8, tracking=0.12)
        cy += 16
        for region in regions:
            value = float(state.region_values.get(region, 0.0))
            mid = cy + row_h / 2
            name = region.split("_", 1)[1] if region.startswith("palm") else region.split("_")[0]
            p.text(x, mid, name.capitalize(), size=12, color=palette.text_muted, anchor="lm")
            _hbar(p, x + label_w, mid - 3, w - label_w - value_w - 8, 6, value / full_scale,
                  palette)
            p.text(x + w, mid, _fmt(value), family="mono", size=10.5,
                   color=palette.text if value > 0 else palette.text_label, anchor="rm")
            cy += row_h
        cy += 10

    # Footer: the single loudest sensor and actuator, as plain text.
    fy = y + h - 44
    p.line([(x, fy), (x + w, fy)], palette.grid, 1)
    name, value = peak_sensor
    sensor_text = "none" if name == "none" else f"{name.replace('_', ' ')}  {_fmt(value)}"
    if actuator_rows:
        act_name, act_value = max(actuator_rows, key=lambda item: abs(item[1]))
        act_text = f"{act_name.replace('rh_A_', '')}  {act_value:+.3f}"
    else:
        act_text = "none"
    for i, (label, text) in enumerate((("Peak sensor", sensor_text), ("Peak actuator", act_text))):
        ry = fy + 18 + i * 19
        p.label(x, ry, label, color=palette.text_label, size=8, tracking=0.12)
        p.text(x + w, ry, text, family="mono", size=10.5, color=palette.text, anchor="rs")


def render_linear_plot(history: SignalHistory, width: int = 420, height: int = 160) -> np.ndarray:
    palette = DEFAULT_PALETTE
    p = Painter(width, height, palette.panel)
    draw_trace(p, (10, 10, width - 20, height - 18), history, palette,
               seconds=DEFAULT_DIAGNOSTICS_LAYOUT.trace_seconds)
    return p.to_bgr()


def render_heatmap_image(state: DashboardState, width: int = 240, height: int = 300) -> np.ndarray:
    palette = DEFAULT_PALETTE
    p = Painter(width, height, palette.panel)
    draw_hand_map(p, (12, 18, width - 24, height - 30), state, palette,
                  full_scale=DEFAULT_DIAGNOSTICS_LAYOUT.channel_full_scale)
    return p.to_bgr()

def render_finger_table(state: DashboardState, *, max_value: float = 2.0) -> str:
    lines = ["finger bars"]
    for finger in FINGER_ORDER:
        value = float(state.finger_totals.get(finger, 0.0))
        filled = int(round(max(0.0, min(1.0, value / max_value)) * 12))
        bar = "#" * filled + "." * (12 - filled)
        lines.append(f"{finger:>6}  {bar}  {value:5.2f}")
    lines.append(f" total  {state.total_contact:5.2f}")
    return "\n".join(lines)


def render_native_diagnostics(
    state: DashboardState,
    history: SignalHistory,
    *,
    actuator_rows: list[tuple[str, float]],
    peak_sensor: tuple[str, float],
    active_sensors: int,
    width: int = DEFAULT_DIAGNOSTICS_LAYOUT.width,
    height: int = DEFAULT_DIAGNOSTICS_LAYOUT.height,
    scale: int = 1,
) -> np.ndarray:
    """Render the panel; `scale=2` returns a 2x image for Retina displays."""
    return _get_renderer(width, height).render(
        state,
        history,
        actuator_rows=actuator_rows,
        peak_sensor=peak_sensor,
        active_sensors=active_sensors,
        scale=scale,
    )


class NativeDiagnosticsRenderer:
    def __init__(
        self,
        layout: DiagnosticsLayout = DEFAULT_DIAGNOSTICS_LAYOUT,
        palette: DiagnosticsPalette = DEFAULT_PALETTE,
    ) -> None:
        self.layout = layout
        self.palette = palette

    def render(
        self,
        state: DashboardState,
        history: SignalHistory,
        *,
        actuator_rows: list[tuple[str, float]],
        peak_sensor: tuple[str, float],
        active_sensors: int,
        scale: int = 1,
    ) -> np.ndarray:
        L, pal = self.layout, self.palette
        p = Painter(L.width, L.height, pal.page)
        n_sensors = len(state.region_values) or 13

        # Header: title left, contact state right.
        hy = L.margin + 20
        p.text(L.margin, hy, "Shadow Hand", family="display", size=17, weight="SemiBold",
               color=pal.text)
        title_w = p.text_width("Shadow Hand", family="display", size=17, weight="SemiBold")
        p.label(L.margin + title_w + 12, hy, "Tactile diagnostics", color=pal.text_muted)
        in_contact = state.total_contact > 0
        status = "In contact" if in_contact else "No contact"
        right = L.width - L.margin
        p.label(right, hy, status, color=pal.text if in_contact else pal.text_label,
                anchor_right=True)
        status_w = p.text_width(status.upper(), family="mono", size=9.5) + len(status) * 1.3
        p.circle(right - status_w - 12, hy - 4, 4,
                 fill=pal.accent if in_contact else pal.line)

        tiles = (
            ("Total contact", _fmt(state.total_contact), f"sum of {n_sensors} channels"),
            ("Smoothed", _fmt(history.static_contact()), "EMA, alpha 0.88"),
            ("Peak hold", _fmt(history.held_peak()), "decays 3.5% / sample"),
            ("Active sensors", f"{active_sensors} / {n_sensors}", "above 1e-4"),
        )
        for rect, (label, value, note) in zip(L.tiles(len(tiles)), tiles):
            draw_stat_tile(p, rect, label, value, note, pal)

        content = p.panel(L.trace, "Total contact over time", pal,
                          note=f"last {L.trace_seconds:.0f} s")
        draw_trace(p, content, history, pal, seconds=L.trace_seconds)

        content = p.panel(L.fingers, "Contact by finger", pal,
                          note=f"full bar = {L.finger_full_scale:.2f}")
        draw_finger_bars(p, content, state, pal, full_scale=L.finger_full_scale)

        content = p.panel(L.tactile_map, "Tactile map", pal)
        draw_hand_map(p, content, state, pal, full_scale=L.channel_full_scale)

        content = p.panel(L.channels, "Channels", pal,
                          note=f"full bar = {L.channel_full_scale:.2f}")
        draw_channels(p, content, state, pal, full_scale=L.channel_full_scale,
                      peak_sensor=peak_sensor, actuator_rows=actuator_rows)
        return p.to_bgr(scale)


@lru_cache(maxsize=4)
def _get_renderer(width: int, height: int) -> NativeDiagnosticsRenderer:
    if width == DEFAULT_DIAGNOSTICS_LAYOUT.width and height == DEFAULT_DIAGNOSTICS_LAYOUT.height:
        layout = DEFAULT_DIAGNOSTICS_LAYOUT
    else:
        layout = DiagnosticsLayout(width=width, height=height)
    return NativeDiagnosticsRenderer(layout=layout, palette=DEFAULT_PALETTE)
