"""Offline check: replay recorded human poses through the closed loop.

    uv run python -m shadow_hand.calibration.replay [--epochs 8] [--controller proportional spring]
    uv run python -m shadow_hand.calibration.replay --show            # watch the panel live
    uv run python -m shadow_hand.calibration.replay --gif out.gif     # record the panel

Runs the same loop as the live app (retarget -> MuJoCo -> robot pose -> loss
-> calibrator) on a recorded hand_log.csv, without camera or viewer, and
prints the pose loss per pass next to an uncalibrated baseline.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np

from ..model import blocked_directions, compute_signals, extract_shadow_hand_targets
from ..settings import FPS, HAND_LOG_CSV, SCENE_PATH, SMOOTHING_FACTOR
from .controller import CONTROLLERS, pose_loss
from .features import mediapipe_to_pixels, pose_features
from .monitor import CalibrationMonitor
from .robots import shadow_hand
from .twin import UncalibratedTwin


def load_keypoints(path: Path) -> list[np.ndarray]:
    frames = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                kp = [[float(row[f"mp_{i}_{a}"]) for a in "xyz"] for i in range(21)]
            except (KeyError, ValueError):
                continue
            frames.append(np.array(kp))
    return frames


def run(
    frames: list[np.ndarray],
    epochs: int,
    controller: str | None,
    pixels: bool = True,
    props: bool = False,
    on_frame: Callable | None = None,
) -> tuple[list[float], dict]:
    """Replay `frames` for `epochs` passes; returns (mean loss per pass, parameters).

    `on_frame(calibrator, step, human_kp, robot_kp, blocked, twin_kp)` is called
    after every calibration step, for the live panel and the GIF recorder; the
    uncalibrated twin runs only when it is given.
    """
    from ..scene import Props

    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    # The swinging ball reacts chaotically to small finger changes, and a
    # finger blocked by it reads as a pose error: off by default, so passes
    # measure calibration, not where the ball happened to be.
    Props(model).set_enabled(props)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    hand = shadow_hand(model)
    act_ids = {model.actuator(i).name: i for i in range(model.nu)}
    substeps = max(1, round((1.0 / FPS) / model.opt.timestep))
    calibrator = CONTROLLERS[controller]() if controller else None
    twin = UncalibratedTwin(model, shadow_hand) if on_frame and calibrator else None
    prev: dict[str, float] = {}
    per_epoch = []
    for _ in range(epochs):
        losses = []
        for kp in frames:
            robot_kp = hand.keypoints(data)
            # The recording does not store the frame size; the app asks for 640x480.
            human_kp = mediapipe_to_pixels(kp) if pixels else kp
            losses.append(pose_loss(pose_features(human_kp), pose_features(robot_kp))[0])
            if calibrator is not None:
                raw = compute_signals(kp)
                blocked = blocked_directions(calibrator.params.apply(raw))
                step = calibrator.step(human_kp, robot_kp, raw, blocked)
                if on_frame is not None:
                    twin_kp = twin.keypoints() if twin else None
                    on_frame(calibrator, step, human_kp, robot_kp, blocked, twin_kp)
                if twin is not None:
                    twin.step(extract_shadow_hand_targets(kp), SMOOTHING_FACTOR, substeps)
            targets = extract_shadow_hand_targets(
                kp, calibration=calibrator.params if calibrator else None
            )
            for name, v in targets.items():
                v = SMOOTHING_FACTOR * prev.get(name, v) + (1 - SMOOTHING_FACTOR) * v
                prev[name] = v
                data.ctrl[act_ids[name]] = v
            for _ in range(substeps):
                mujoco.mj_step(model, data)
        per_epoch.append(float(np.mean(losses)))
    params = calibrator.params.as_dict() if calibrator else {}
    return per_epoch, params


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=HAND_LOG_CSV)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument(
        "--controller", nargs="+", default=["spring"], choices=sorted(CONTROLLERS),
        help="controllers to compare against the uncalibrated baseline",
    )
    ap.add_argument(
        "--normalized", action="store_true",
        help="compare in MediaPipe's normalised coordinates (no aspect correction)",
    )
    ap.add_argument(
        "--props", action="store_true",
        help="keep the tactile ball in contact (off by default: it adds chaotic contacts)",
    )
    ap.add_argument("--save", type=Path, help="write the last controller's parameters as JSON")
    ap.add_argument("--show", action="store_true",
                    help="open the calibration panel and replay in real time")
    ap.add_argument("--gif", type=Path, help="record the calibration panel to a GIF")
    args = ap.parse_args()

    frames = load_keypoints(args.csv)
    if not frames:
        raise SystemExit(f"no keypoint rows in {args.csv}")
    if args.show or args.gif:
        visual_replay(frames, args)
        return
    print(f"{len(frames)} frames from {args.csv}, {args.epochs} passes")
    pixels = not args.normalized
    runs = {"baseline": run(frames, args.epochs, None, pixels, args.props)}
    for name in args.controller:
        runs[name] = run(frames, args.epochs, name, pixels, args.props)
    print("pass " + "".join(f"{name:>14}" for name in runs))
    for i in range(args.epochs):
        print(f"{i + 1:>4} " + "".join(f"{r[0][i]:14.4f}" for r in runs.values()))
    for name in args.controller:
        params = runs[name][1]
        print(f"learned parameters ({name}):")
        for sig in sorted(params["gain"]):
            print(f"  {sig:<16} gain {params['gain'][sig]:6.3f}  "
                  f"bias {params['bias'].get(sig, 0.0):+6.3f}")
    if args.save:
        args.save.write_text(json.dumps(runs[args.controller[-1]][1], indent=2))
        print(f"saved -> {args.save}")


GIF_EVERY = 6  # record every 6th frame: plays back in real time
GIF_WIDTH = 720


def visual_replay(frames: list[np.ndarray], args) -> None:
    """One controller, with the calibration panel on screen and/or in a GIF."""
    from PIL import Image

    from .panel import HEIGHT, WIDTH, render_calibration_panel

    name = args.controller[-1]
    monitor = CalibrationMonitor(controller=name)
    gif_frames: list[Image.Image] = []
    window = "Self-calibration replay"
    scale = 1
    if args.show:
        import cv2

        from ..sensors.ui import display_scale

        scale = display_scale()
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    state = {"i": 0, "t": time.perf_counter()}

    def on_frame(calibrator, step, human_kp, robot_kp, blocked, twin_kp):
        monitor.record(step, human_kp, robot_kp, blocked, twin_kp)
        state["i"] += 1
        i = state["i"]
        if args.gif and i % GIF_EVERY == 0:
            snap = monitor.snapshot(calibrator, hand_seen=True, ball=args.props)
            rgb = Image.fromarray(render_calibration_panel(snap, scale=1)[:, :, ::-1])
            gif_frames.append(rgb.resize((GIF_WIDTH, round(GIF_WIDTH * HEIGHT / WIDTH)),
                                         Image.Resampling.LANCZOS))
        if args.show and i % 2 == 0:
            snap = monitor.snapshot(calibrator, hand_seen=True, ball=args.props)
            cv2.imshow(window, render_calibration_panel(snap, scale=scale))
            if i == 2 and scale > 1:
                cv2.resizeWindow(window, WIDTH, HEIGHT)
            # Real time: the recording is FPS frames per second.
            wait = state["t"] + 2 / FPS - time.perf_counter()
            if cv2.waitKey(max(1, int(wait * 1000))) & 0xFF in (ord("q"), 27):
                raise KeyboardInterrupt
            state["t"] = time.perf_counter()

    try:
        losses, _ = run(frames, args.epochs, name, not args.normalized, args.props, on_frame)
        print("loss per pass: " + "  ".join(f"{v:.4f}" for v in losses))
    except KeyboardInterrupt:
        print("stopped")
    if args.gif and gif_frames:
        frames_p = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for f in gif_frames]
        frames_p[0].save(args.gif, save_all=True, append_images=frames_p[1:],
                         duration=round(GIF_EVERY * 1000 / FPS), loop=0, optimize=True)
        print(f"wrote {len(frames_p)} frames -> {args.gif}")


if __name__ == "__main__":
    main()
