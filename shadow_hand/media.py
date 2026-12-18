"""Render showcase media from a recorded session: video, GIF and stills.

    uv run python -m shadow_hand.media                 # -> build/media/
    uv run python -m shadow_hand.media --seconds 20 --out /tmp/media

Replays data/hand_log.csv (MediaPipe keypoints captured from the live app)
through the same pipeline as the app: retarget -> MuJoCo with the tactile ball
-> tactile sensors -> self-calibration. Each frame composes the robot rendered
offscreen, the tactile diagnostics panel and the calibration panel into one
1920x1080 frame. No camera or windows are needed.

Everything shown is computed from the recording; nothing is staged. The
caption says it is a replay so the media cannot be mistaken for a live feed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .calibration.controller import CONTROLLERS
from .calibration.features import mediapipe_to_pixels
from .calibration.monitor import CalibrationMonitor
from .calibration.panel import render_calibration_panel
from .calibration.replay import load_keypoints
from .calibration.robots import shadow_hand
from .calibration.twin import UncalibratedTwin
from .model import blocked_directions, compute_signals, extract_shadow_hand_targets
from .scene import Props
from .sensors import (
    SignalHistory,
    build_dashboard_state,
    build_snapshot,
    read_named_sensordata,
    render_native_diagnostics,
)
from .sensors.ui.chrome import SUPERSAMPLE, font
from .sensors.ui.palette import DEFAULT_PALETTE as P
from .settings import FPS, HAND_LOG_CSV, PROJECT_ROOT, SCENE_PATH, SMOOTHING_FACTOR

W, H = 1920, 1080
GAP = 12
SIDE_W = 828  # right column: tactile panel over calibration panel
ROBOT_W = W - SIDE_W - 3 * GAP
ROBOT_H = H - 2 * GAP
DIAG_EVERY = 2  # the app refreshes the tactile panel at a lower rate than physics


def _fit(img_bgr: np.ndarray, width: int) -> np.ndarray:
    h = round(img_bgr.shape[0] * width / img_bgr.shape[1])
    return cv2.resize(img_bgr, (width, h), interpolation=cv2.INTER_AREA)


def _font(family: str, px: float, weight: str = "Regular"):
    """chrome.font sizes for its supersampled canvas; this frame is drawn 1:1."""
    return font(family, px / SUPERSAMPLE, weight)


def _caption(frame_rgb: np.ndarray, t: float) -> np.ndarray:
    img = Image.fromarray(frame_rgb)
    d = ImageDraw.Draw(img, "RGBA")
    x, y = GAP + 28, GAP + ROBOT_H - 118
    d.rectangle([GAP, y - 22, GAP + ROBOT_W, GAP + ROBOT_H], fill=(*P.page, 215))
    d.text((x, y - 6), "Shadow Hand · camera teleoperation", font=_font("display", 34, "Medium"),
           fill=P.text)
    d.text((x, y + 42), "Recorded hand session replayed in MuJoCo · tactile ball on · "
           "self-calibration learning", font=_font("body", 19), fill=P.text_muted)
    d.text((GAP + ROBOT_W - 28, y + 44), f"{t:5.1f} s", font=_font("mono", 18), fill=P.text_label,
           anchor="ra")
    return np.asarray(img)


def render(frames: list[np.ndarray], out: Path, seconds: float | None, controller: str,
           gif_seconds: tuple[float, float]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    Props(model).set_enabled(True)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, ROBOT_W)
    model.vis.global_.offheight = max(model.vis.global_.offheight, ROBOT_H)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, ROBOT_H, ROBOT_W)
    cam = model.camera("teleop_camera").id

    hand = shadow_hand(model)
    act_ids = {model.actuator(i).name: i for i in range(model.nu)}
    substeps = max(1, round((1.0 / FPS) / model.opt.timestep))
    calibrator = CONTROLLERS[controller]()
    twin = UncalibratedTwin(model, shadow_hand)
    monitor = CalibrationMonitor(controller=controller)
    history = SignalHistory(maxlen=120)

    if seconds:
        frames = frames[: round(seconds * FPS)]
    mp4 = out / "shadow-hand-demo.mp4"
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
    if not writer.isOpened():
        writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    gif: list[Image.Image] = []
    g0, g1 = (round(s * FPS) for s in gif_seconds)
    best = {"contacts": -1}
    prev: dict[str, float] = {}
    diag = cal = None

    for i, kp in enumerate(frames):
        # ---- calibration step, exactly as in the app ----
        robot_kp = hand.keypoints(data)
        human_kp = mediapipe_to_pixels(kp)
        raw = compute_signals(kp)
        blocked = blocked_directions(calibrator.params.apply(raw))
        step = calibrator.step(human_kp, robot_kp, raw, blocked)
        monitor.record(step, human_kp, robot_kp, blocked, twin.keypoints())
        twin.step(extract_shadow_hand_targets(kp), SMOOTHING_FACTOR, substeps)

        targets = extract_shadow_hand_targets(kp, calibration=calibrator.params)
        for name, v in targets.items():
            v = SMOOTHING_FACTOR * prev.get(name, v) + (1 - SMOOTHING_FACTOR) * v
            prev[name] = v
            data.ctrl[act_ids[name]] = v
        for _ in range(substeps):
            mujoco.mj_step(model, data)

        # ---- tactile panel ----
        if i % DIAG_EVERY == 0 or diag is None:
            values, availability = read_named_sensordata(model, data)
            snap = build_snapshot(values, availability=availability)
            state = build_dashboard_state(snap.by_name, max_region_value=0.35)
            active = [(n, v) for n, v in snap.by_name.items() if v > 1e-4]
            peak = max(active, key=lambda a: a[1]) if active else ("none", 0.0)
            history.append(state.total_contact)
            diag = render_native_diagnostics(
                state, history, actuator_rows=sorted(prev.items()), peak_sensor=peak,
                active_sensors=len(active), scale=2)
            cal = render_calibration_panel(
                monitor.snapshot(calibrator, hand_seen=True, ball=True), scale=2)
            contacts = len(active)
        # ---- compose ----
        renderer.update_scene(data, camera=cam)
        robot = renderer.render()  # RGB
        frame = np.empty((H, W, 3), np.uint8)
        frame[:] = P.page
        frame[GAP:GAP + ROBOT_H, GAP:GAP + ROBOT_W] = robot
        x = GAP + ROBOT_W + GAP
        d = _fit(diag, SIDE_W)[:, :, ::-1]
        c = _fit(cal, SIDE_W)[:, :, ::-1]
        spare = H - 2 * GAP - d.shape[0] - c.shape[0]
        y = GAP + max(0, spare // 3)
        frame[y:y + d.shape[0], x:x + SIDE_W] = d
        y2 = H - GAP - max(0, spare // 3) - c.shape[0]
        frame[y2:y2 + c.shape[0], x:x + SIDE_W] = c
        frame = _caption(frame, i / FPS)
        writer.write(frame[:, :, ::-1])

        if g0 <= i < g1 and i % 2 == 0:
            gif.append(Image.fromarray(frame).resize((960, 540), Image.Resampling.LANCZOS))
        # Skip the first seconds (calibration panel still empty) unless the clip is short.
        if contacts > best["contacts"] and (i > FPS * 3 or "frame" not in best):
            best = {"contacts": contacts, "frame": frame.copy(), "diag": diag.copy(),
                    "robot": robot.copy()}
        if i % 150 == 0:
            print(f"  frame {i}/{len(frames)}  contacts={contacts}")

    writer.release()
    print(f"wrote {mp4} ({mp4.stat().st_size / 1e6:.1f} MB, {len(frames) / FPS:.0f} s)")
    Image.fromarray(best["frame"]).save(out / "still-composite.png", optimize=True)
    Image.fromarray(best["diag"][:, :, ::-1]).save(out / "still-tactile-panel.png", optimize=True)
    Image.fromarray(best["robot"]).save(out / "still-robot.png", optimize=True)
    Image.fromarray(cal[:, :, ::-1]).save(out / "still-calibration-panel.png", optimize=True)
    if gif:
        pal = [g.convert("P", palette=Image.Palette.ADAPTIVE, colors=160) for g in gif]
        pal[0].save(out / "shadow-hand-demo.gif", save_all=True, append_images=pal[1:],
                    duration=round(2000 / FPS), loop=0, optimize=True)
        print(f"wrote {out / 'shadow-hand-demo.gif'} ({len(gif)} frames)")
    print(f"stills at peak contact ({best['contacts']} sensors) -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=HAND_LOG_CSV)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "build" / "media")
    ap.add_argument("--seconds", type=float, help="stop after this much of the recording")
    ap.add_argument("--controller", choices=sorted(CONTROLLERS), default="spring")
    ap.add_argument("--gif", type=float, nargs=2, default=(8.0, 16.0), metavar=("FROM", "TO"),
                    help="seconds of the recording to loop in the GIF")
    args = ap.parse_args()
    render(load_keypoints(args.csv), args.out, args.seconds, args.controller, tuple(args.gif))


if __name__ == "__main__":
    main()
