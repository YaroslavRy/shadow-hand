"""Collect what the calibration panel shows, as a small picklable snapshot.

The control loop calls `CalibrationMonitor.record()` every calibration step and
sends `snapshot()` to the panel process a few times a second.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .controller import CalibrationStep, Calibrator, pose_loss
from .features import pose_features


def palm_frame(kp: np.ndarray) -> np.ndarray:
    """Express (21, 3) keypoints in the hand's own frame, in palm lengths.

    Origin at the wrist; +y from the wrist to the middle knuckle; +x from the
    pinky knuckle to the index knuckle; +z out of the palm. Human and robot
    skeletons in this frame can be drawn on top of each other.
    """
    kp = np.asarray(kp, dtype=float)
    origin = kp[0]
    y = kp[9] - origin
    length = float(np.linalg.norm(y)) or 1.0
    y = y / length
    x = kp[5] - kp[17]
    x = x - y * float(x @ y)
    x = x / (float(np.linalg.norm(x)) or 1.0)
    z = np.cross(x, y)
    return (kp - origin) @ np.stack([x, y, z]).T / length


@dataclass
class CalibrationSnapshot:
    controller: str
    learning: bool
    paused: bool
    stillness: float
    hand_seen: bool
    ball: bool
    loss: float
    loss_ema: float
    loss_twin: float | None  # same EMA, uncalibrated twin robot
    loss_history: list[float]
    twin_history: list[float]
    loss_long: float  # ~7 s averages for the headline comparison
    twin_long: float | None
    gain: dict[str, float]
    bias: dict[str, float]
    blocked: dict[str, int]
    errors: dict[str, float]
    human: np.ndarray | None  # (21, 3) in palm frame
    robot: np.ndarray | None
    updates: int
    steps: int
    wrong_hand: bool = False  # only a non-control (left) hand is in view


@dataclass
class CalibrationMonitor:
    controller: str
    history: int = 240
    # The camera image is mirrored before MediaPipe sees it, so the human hand
    # comes out with the opposite handedness: flip its z to overlay the robot.
    mirror_human: bool = True
    _loss: deque = field(init=False)
    _last: CalibrationStep | None = field(default=None, init=False)
    _human: np.ndarray | None = field(default=None, init=False)
    _robot: np.ndarray | None = field(default=None, init=False)
    _blocked: dict[str, int] = field(default_factory=dict, init=False)
    _twin: deque = field(init=False)
    _twin_ema: float | None = field(default=None, init=False)
    _loss_long: float | None = field(default=None, init=False)
    _twin_long: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._loss = deque(maxlen=self.history)
        self._twin = deque(maxlen=self.history)

    @staticmethod
    def _ema(prev: float | None, value: float, k: float) -> float:
        return value if prev is None else k * prev + (1 - k) * value

    def record(
        self,
        step: CalibrationStep,
        human_kp: np.ndarray,
        robot_kp: np.ndarray,
        blocked: dict[str, int],
        twin_kp: np.ndarray | None = None,
    ) -> None:
        self._last = step
        self._human = palm_frame(human_kp)
        if self.mirror_human:
            self._human[:, 2] *= -1
        self._robot = palm_frame(robot_kp)
        self._blocked = dict(blocked)
        self._loss.append(step.loss_ema)
        self._loss_long = self._ema(self._loss_long, step.loss, 0.995)
        if twin_kp is not None:
            twin_loss, _ = pose_loss(pose_features(human_kp), pose_features(twin_kp))
            self._twin_ema = self._ema(self._twin_ema, twin_loss, 0.95)
            self._twin_long = self._ema(self._twin_long, twin_loss, 0.995)
            self._twin.append(self._twin_ema)

    def reset(self) -> None:
        self._loss.clear()
        self._twin.clear()
        self._twin_ema = self._loss_long = self._twin_long = None
        self._last = None

    def snapshot(
        self, calibrator: Calibrator, *, hand_seen: bool, ball: bool, wrong_hand: bool = False
    ) -> CalibrationSnapshot:
        last = self._last
        return CalibrationSnapshot(
            controller=self.controller,
            learning=bool(last and last.learning),
            paused=calibrator.paused,
            stillness=last.stillness if last else 0.0,
            hand_seen=hand_seen,
            ball=ball,
            loss=last.loss if last else 0.0,
            loss_ema=last.loss_ema if last else 0.0,
            loss_twin=self._twin_ema,
            loss_history=list(self._loss),
            twin_history=list(self._twin),
            loss_long=self._loss_long or 0.0,
            twin_long=self._twin_long,
            gain=dict(calibrator.params.gain),
            bias=dict(calibrator.params.bias),
            blocked=dict(self._blocked),
            errors=dict(last.errors) if last else {},
            human=self._human,
            robot=self._robot,
            updates=calibrator.updates,
            steps=calibrator.steps,
            wrong_hand=wrong_hand,
        )
