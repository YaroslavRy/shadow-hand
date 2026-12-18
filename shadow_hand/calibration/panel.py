"""Native self-calibration panel: what the calibrator sees and does, live.

    ┌ header: controller · phase ─────────────────────────────── ball · keys ┐
    │ [pose loss] [vs start] [learning] [updates]                            │
    │ ┌ skeleton + springs ┐ ┌ loss over time ───────────────────────────────┐│
    │ │ you vs robot, each │ └───────────────────────────────────────────────┘│
    │ │ joint pair joined  │ ┌ parameters: gain around 1, bias around 0 ─────┐│
    │ │ by a spring        │ │ one row per retargeting signal, LIMIT tags    ││
    │ └────────────────────┘ └───────────────────────────────────────────────┘│
    └────────────────────────────────────────────────────────────────────────┘

Rendered with the diagnostics UI toolkit (same palette, fonts, Retina path).
"""

from __future__ import annotations

import logging
import queue as python_queue

import numpy as np

from ..sensors.plots import draw_stat_tile
from ..sensors.ui import DEFAULT_PALETTE, DiagnosticsPalette, Painter
from .monitor import CalibrationSnapshot

WIDTH, HEIGHT = 900, 560
MARGIN, GAP = 20, 12
PANEL_WINDOW_TITLE = "Shadow Hand Self-Calibration"

BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)
# Springs join corresponding joints beyond the palm: where the pose can differ.
SPRING_JOINTS = (2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20)
SIGNAL_ROWS = (
    ("curl_index", "Index curl"),
    ("curl_middle", "Middle curl"),
    ("curl_ring", "Ring curl"),
    ("curl_pinky", "Pinky curl"),
    ("thumb_mid_bend", "Thumb bend"),
    ("thumb_dist_bend", "Thumb tip"),
    ("thumb_oppose", "Opposition"),
    ("spread_index", "Index spread"),
    ("spread_ring", "Ring spread"),
    ("spread_pinky", "Pinky spread"),
)
CONTROLLER_LABEL = {"spring": "spring–damper", "proportional": "proportional"}
GAIN_SPAN = 0.5  # bar full length = gain 1 ± 0.5
BIAS_SPAN = 0.2  # bar full length = bias ± 0.2


def _phase(s: CalibrationSnapshot) -> tuple[str, bool]:
    """Header status text and whether it is the active (accent) state."""
    if s.paused:
        return "Paused", False
    if s.wrong_hand:
        return "Show your right hand", False
    if not s.hand_seen:
        return "No hand in view", False
    if s.learning:
        return "Learning", True
    return "Waiting for still hands", False


def _project(points: np.ndarray, cx: float, cy: float, scale: float) -> list[tuple[float, float]]:
    """Oblique view of a right hand from its back, as in the camera preview.

    Palm frame: +x towards the index side, +z out of the palm. Seen from the
    back (a half turn about y: x -> -x, z -> -z) the thumb is on the left,
    the way you see your own raised right hand; fingers curl away and down.
    """
    return [
        (cx + (-x - 0.42 * z) * scale, cy - (y + 0.32 * z) * scale) for x, y, z in points
    ]


def _spring(p: Painter, a: tuple[float, float], b: tuple[float, float], color, coils: int = 6,
            amplitude: float = 3.2) -> None:
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    length = float(np.hypot(dx, dy))
    if length < 2.0:
        return
    nx, ny = -dy / length, dx / length
    pts = [a]
    n = coils * 2
    for i in range(1, n):
        t = i / n
        side = amplitude if i % 2 else -amplitude
        pts.append((ax + dx * t + nx * side, ay + dy * t + ny * side))
    pts.append(b)
    p.line(pts, color, 1.2)


def draw_skeletons(p: Painter, rect, s: CalibrationSnapshot, pal: DiagnosticsPalette) -> None:
    x, y, w, h = rect
    # Legend: identity is never color alone, so each swatch is labelled.
    ly = y + 6
    p.line([(x, ly), (x + 18, ly)], pal.text, 2)
    p.text(x + 24, ly, "You", size=11, color=pal.text_muted, anchor="lm")
    p.line([(x + 62, ly), (x + 80, ly)], pal.accent, 3)
    p.text(x + 86, ly, "Robot", size=11, color=pal.text_muted, anchor="lm")
    _spring(p, (x + 140, ly), (x + 164, ly), pal.ramp_at(0.8), coils=3, amplitude=2.5)
    p.text(x + 170, ly, "Pose error", size=11, color=pal.text_muted, anchor="lm")

    if s.human is None or s.robot is None:
        p.text(x + w / 2, y + h / 2, "show your hand to the camera", size=12,
               color=pal.text_label, anchor="mm")
        return
    # Palm frame: the wrist is the origin and the middle knuckle sits at y = 1.
    scale = min(w / 2.4, (h - 40) / 2.3)
    cx, cy = x + w * 0.58, y + h - 26
    human = _project(s.human, cx, cy, scale)
    robot = _project(s.robot, cx, cy, scale)
    stretch = np.linalg.norm(s.human - s.robot, axis=1)
    for j in SPRING_JOINTS:
        if stretch[j] > 0.04:
            _spring(p, robot[j], human[j], pal.ramp_at(min(1.0, stretch[j] / 0.6)))
    for a, b in BONES:
        p.line([robot[a], robot[b]], pal.accent, 3)
    for px_, py_ in robot:
        p.circle(px_, py_, 2.6, fill=pal.accent)
    for a, b in BONES:
        p.line([human[a], human[b]], pal.text, 1.6)
    for px_, py_ in human:
        p.circle(px_, py_, 2.2, fill=pal.text)
    p.text(x, y + h - 2, "right hand, seen from the back · springs = joint distance", family="mono",
           size=9, color=pal.text_label, anchor="ls")


def draw_loss(p: Painter, rect, s: CalibrationSnapshot, pal: DiagnosticsPalette) -> None:
    x, y, w, h = rect
    left, bottom, right_pad = 44, 18, 62
    px, py, pw, ph = x + left, y + 4, w - left - right_pad, h - bottom - 4
    values = s.loss_history
    twin = s.twin_history
    top = max(values + twin + [0.01])
    y_max = float(np.ceil(top / 0.01) * 0.01)
    for frac in (0.0, 0.5, 1.0):
        gy = py + ph - frac * ph
        p.line([(px, gy), (px + pw, gy)], pal.line if frac == 0 else pal.grid, 1)
        p.text(px - 8, gy, f"{y_max * frac:.3f}", family="mono", size=9,
               color=pal.text_label, anchor="rm")
    p.text(px, y + h - 2, "older", family="mono", size=9, color=pal.text_label, anchor="ls")
    p.text(px + pw, y + h - 2, "now", family="mono", size=9, color=pal.text_label, anchor="rs")
    if len(values) < 2:
        p.text(px + pw / 2, py + ph / 2, "waiting for poses", size=11.5,
               color=pal.text_label, anchor="mm")
        return
    span = max(1, len(values) - 1)

    def to_pts(series):
        off = len(values) - len(series)
        return [(px + (i + off) / span * pw, py + ph - min(v / y_max, 1.0) * ph)
                for i, v in enumerate(series)]

    if len(twin) >= 2:
        tp = to_pts(twin)
        p.line(tp, pal.rule, 1.5)
        p.text(tp[-1][0] + 10, tp[-1][1] + 8, "uncal.", family="mono", size=9,
               color=pal.text_label, anchor="lm")
    pts = to_pts(values)
    p.polygon([(pts[0][0], py + ph), *pts, (pts[-1][0], py + ph)], fill=(*pal.accent, 38))
    p.line(pts, pal.accent, 2)
    ex, ey = pts[-1]
    p.circle(ex, ey, 4, fill=pal.accent, ring=pal.panel)
    p.text(ex + 10, ey - 8, f"{values[-1]:.4f}", family="mono", size=10.5, weight="Medium",
           color=pal.text, anchor="lm")


def _diverging_bar(p: Painter, x, y, w, value, center, span, pal) -> None:
    mid = x + w / 2
    p.rect(x, y, w, 6, fill=pal.grid, radius=3)
    frac = max(-1.0, min(1.0, (value - center) / span))
    if abs(frac) > 0.002:
        end = mid + frac * w / 2
        p.rect(min(mid, end), y, abs(end - mid), 6, fill=pal.accent, radius=3)
    p.line([(mid, y - 3), (mid, y + 9)], pal.rule, 1)


def draw_params(p: Painter, rect, s: CalibrationSnapshot, pal: DiagnosticsPalette) -> None:
    x, y, w, h = rect
    name_w, value_w, tag_w, gap = 92, 46, 38, 14
    bar_w = (w - name_w - 2 * value_w - tag_w - 3 * gap) / 2
    gx = x + name_w
    bx = gx + bar_w + value_w + gap * 2
    hy = y + 4
    p.label(gx, hy, "Gain  (1 = default)", color=pal.text_label, size=8, tracking=0.08)
    p.label(bx, hy, "Bias  (0 = default)", color=pal.text_label, size=8, tracking=0.08)
    row_h = (h - 14) / len(SIGNAL_ROWS)
    for i, (sig, name) in enumerate(SIGNAL_ROWS):
        cy = y + 14 + i * row_h + row_h / 2
        gain = s.gain.get(sig, 1.0)
        bias = s.bias.get(sig, 0.0)
        p.text(x, cy, name, size=11.5, color=pal.text_muted, anchor="lm")
        _diverging_bar(p, gx, cy - 3, bar_w, gain, 1.0, GAIN_SPAN, pal)
        p.text(gx + bar_w + value_w, cy, f"{gain:.3f}", family="mono", size=10,
               color=pal.text if abs(gain - 1) > 1e-3 else pal.text_label, anchor="rm")
        if sig.startswith("spread"):
            p.text(bx + bar_w / 2, cy, "gain only", family="mono", size=9,
                   color=pal.text_label, anchor="mm")
        else:
            _diverging_bar(p, bx, cy - 3, bar_w, bias, 0.0, BIAS_SPAN, pal)
            p.text(bx + bar_w + value_w, cy, f"{bias:+.3f}", family="mono", size=10,
                   color=pal.text if abs(bias) > 1e-3 else pal.text_label, anchor="rm")
        if sig in s.blocked:
            p.label(x + w, cy + 3, "Limit", color=pal.text, size=8, tracking=0.1,
                    anchor_right=True)


def render_calibration_panel(s: CalibrationSnapshot, *, scale: int = 1,
                             pal: DiagnosticsPalette = DEFAULT_PALETTE) -> np.ndarray:
    p = Painter(WIDTH, HEIGHT, pal.page)
    hy = MARGIN + 20
    p.text(MARGIN, hy, "Self-calibration", family="display", size=17, weight="SemiBold",
           color=pal.text)
    title_w = p.text_width("Self-calibration", family="display", size=17, weight="SemiBold")
    p.label(MARGIN + title_w + 12, hy, CONTROLLER_LABEL.get(s.controller, s.controller),
            color=pal.text_muted)
    phase, active = _phase(s)
    right = WIDTH - MARGIN
    p.label(right, hy, phase, color=pal.text if active else pal.text_label, anchor_right=True)
    phase_w = p.text_width(phase.upper(), family="mono", size=9.5) + len(phase) * 1.3
    p.circle(right - phase_w - 12, hy - 4, 4, fill=pal.accent if active else pal.line)

    # Tiles.
    ty, th = MARGIN + 34, 74
    tw = (WIDTH - 2 * MARGIN - 3 * GAP) / 4
    if s.twin_long:
        change = (s.loss_long - s.twin_long) / s.twin_long * 100
        vs_start, vs_note = f"{change:+.0f}%", f"uncalibrated {s.twin_long:.4f}"
    else:
        vs_start, vs_note = "—", "no twin"
    share = s.updates / s.steps * 100 if s.steps else 0.0
    tiles = (
        ("Pose loss", f"{s.loss_ema:.4f}", "smoothed, lower is better"),
        ("Vs uncalibrated", vs_start, vs_note),
        ("Stillness", f"{s.stillness * 100:.0f}%", "hold still to learn"),
        ("Updates", f"{s.updates}", f"{share:.0f}% of {s.steps} frames"),
    )
    for i, (label, value, note) in enumerate(tiles):
        draw_stat_tile(p, (MARGIN + i * (tw + GAP), ty, tw, th), label, value, note, pal)

    top = ty + th + GAP
    bottom = HEIGHT - MARGIN - 18
    left_w = 330
    content = p.panel((MARGIN, top, left_w, bottom - top), "Skeleton springs", pal)
    draw_skeletons(p, content, s, pal)

    rx = MARGIN + left_w + GAP
    rw = WIDTH - MARGIN - rx
    loss_h = 128
    content = p.panel((rx, top, rw, loss_h), "Pose loss over time", pal,
                      note="calibrated vs uncalibrated twin")
    draw_loss(p, content, s, pal)
    content = p.panel((rx, top + loss_h + GAP, rw, bottom - top - loss_h - GAP),
                      "Parameters", pal, note="per retargeting signal")
    draw_params(p, content, s, pal)

    # Footer: keys work in this window and in the camera preview.
    fy = HEIGHT - MARGIN + 2
    ball = "on" if s.ball else "off"
    p.text(MARGIN, fy, f"keys   B ball ({ball})   P pause   R reset   (in this window or the camera preview)",
           family="mono", size=9.5, color=pal.text_label, anchor="ls")
    return p.to_bgr(scale)


def calibration_panel_process(q, commands, position: tuple[int, int]) -> None:
    """Subprocess owning the calibration window; key presses go to `commands`."""
    import cv2

    from ..sensors.ui import display_scale

    log = logging.getLogger("shadow_hand.calibration_panel")
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    scale = display_scale()
    window = PANEL_WINDOW_TITLE
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO if scale > 1
                    else cv2.WINDOW_AUTOSIZE)
    blank = CalibrationSnapshot(
        controller="", learning=False, paused=False, stillness=0.0, hand_seen=False,
        ball=True, loss=0.0, loss_ema=0.0, loss_twin=None, loss_history=[],
        twin_history=[], loss_long=0.0, twin_long=None, gain={},
        bias={}, blocked={}, errors={}, human=None, robot=None, updates=0, steps=0,
    )
    cv2.imshow(window, render_calibration_panel(blank, scale=scale))
    cv2.waitKey(1)
    if scale > 1:
        cv2.resizeWindow(window, WIDTH, HEIGHT)
    cv2.moveWindow(window, *position)
    log.info("calibration panel opened at %s (%dx)", position, scale)
    try:
        while True:
            try:
                snap = q.get(timeout=0.05)
                while True:  # newest only
                    try:
                        snap = q.get_nowait()
                    except python_queue.Empty:
                        break
                if snap is None:
                    break
                cv2.imshow(window, render_calibration_panel(snap, scale=scale))
            except python_queue.Empty:
                pass
            except Exception:
                log.exception("error in calibration panel loop")
            forward_key(cv2.waitKey(1), commands)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()


KEY_COMMANDS = {ord("b"): "toggle_ball", ord("p"): "toggle_pause", ord("r"): "reset_calibration"}


def forward_key(key: int, commands) -> None:
    """Send a recognised key press (either case) to the control loop."""
    if key < 0 or commands is None:
        return
    command = KEY_COMMANDS.get(key & 0xFF) or KEY_COMMANDS.get(ord(chr(key & 0xFF).lower()))
    if command:
        try:
            commands.put_nowait(command)
        except python_queue.Full:
            pass
