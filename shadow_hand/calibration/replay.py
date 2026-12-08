"""Offline check: replay recorded human poses through the closed loop.

    uv run python -m shadow_hand.calibration.replay [--csv data/hand_log.csv] [--epochs 5]

Runs the same loop as the live app (retarget -> MuJoCo -> robot pose -> loss
-> calibrator) on a recorded hand_log.csv, without camera or viewer, and
prints the pose loss per pass next to an uncalibrated baseline.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np

from ..model import compute_signals, extract_shadow_hand_targets
from ..settings import FPS, HAND_LOG_CSV, SCENE_PATH, SMOOTHING_FACTOR
from .controller import ProportionalCalibrator, pose_loss
from .features import pose_features
from .robots import shadow_hand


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


def run(frames: list[np.ndarray], epochs: int, calibrate: bool) -> tuple[list[float], dict]:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    hand = shadow_hand(model)
    act_ids = {model.actuator(i).name: i for i in range(model.nu)}
    substeps = max(1, round((1.0 / FPS) / model.opt.timestep))
    calibrator = ProportionalCalibrator() if calibrate else None
    prev: dict[str, float] = {}
    per_epoch = []
    for _ in range(epochs):
        losses = []
        for kp in frames:
            robot_kp = hand.keypoints(data)
            losses.append(pose_loss(pose_features(kp), pose_features(robot_kp))[0])
            if calibrator is not None:
                calibrator.step(kp, robot_kp, compute_signals(kp))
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
    ap.add_argument("--save", type=Path, help="write the learned parameters as JSON")
    args = ap.parse_args()

    frames = load_keypoints(args.csv)
    if not frames:
        raise SystemExit(f"no keypoint rows in {args.csv}")
    print(f"{len(frames)} frames from {args.csv}, {args.epochs} passes")
    base, _ = run(frames, args.epochs, calibrate=False)
    calib, params = run(frames, args.epochs, calibrate=True)
    print("pass   baseline   self-calibrated")
    for i, (b, c) in enumerate(zip(base, calib), 1):
        print(f"{i:>4}   {b:8.4f}   {c:8.4f}")
    print("learned parameters:")
    for sig in sorted(params["gain"]):
        print(f"  {sig:<16} gain {params['gain'][sig]:6.3f}  "
              f"bias {params['bias'].get(sig, 0.0):+6.3f}")
    if args.save:
        args.save.write_text(json.dumps(params, indent=2))
        print(f"saved -> {args.save}")


if __name__ == "__main__":
    main()
