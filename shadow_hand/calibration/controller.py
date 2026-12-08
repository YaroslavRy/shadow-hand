"""Loss and calibration controllers.

The tunable parameters live on the *signal* side of retargeting: every
retargeting signal s is corrected to  s' = gain_s * s + bias_s  before the
robot-specific actuator map sees it. Starting from gain 1, bias 0 the system
behaves exactly as without calibration.

`ProportionalCalibrator` is the first, deliberately simple controller: an
LMS-style update that pushes each parameter against its feature error. Later
controllers (spring-damper, PDE-style smoothing, a small learned optimizer)
implement the same `step()` and can be swapped in.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import FEATURE_NAMES, pose_features

# Pose feature -> the retargeting signals that drive it.
FEATURE_TO_SIGNALS = {
    "curl_thumb": ("thumb_mid_bend", "thumb_dist_bend"),
    "curl_index": ("curl_index",),
    "curl_middle": ("curl_middle",),
    "curl_ring": ("curl_ring",),
    "curl_pinky": ("curl_pinky",),
    "spread_index": ("spread_index",),
    "spread_ring": ("spread_ring",),
    "spread_pinky": ("spread_pinky",),
    "thumb_oppose": ("thumb_oppose",),
}
# Spread features are unsigned angles but their signals are signed, so a bias
# has no well-defined direction there: only the gain adapts.
GAIN_ONLY = {"spread_index", "spread_ring", "spread_pinky"}


@dataclass
class CalibrationParams:
    gain: dict[str, float] = field(default_factory=dict)
    bias: dict[str, float] = field(default_factory=dict)

    def apply(self, signals: dict[str, float]) -> dict[str, float]:
        return {
            k: v * self.gain.get(k, 1.0) + self.bias.get(k, 0.0) for k, v in signals.items()
        }

    def as_dict(self) -> dict[str, dict[str, float]]:
        return {"gain": dict(self.gain), "bias": dict(self.bias)}


def pose_loss(
    human: dict[str, float],
    robot: dict[str, float],
    weights: dict[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    """Weighted mean squared feature error, plus the signed error per feature."""
    weights = weights or {}
    errors = {k: human[k] - robot[k] for k in FEATURE_NAMES}
    total_w = sum(weights.get(k, 1.0) for k in errors)
    loss = sum(weights.get(k, 1.0) * e * e for k, e in errors.items()) / total_w
    return float(loss), errors


@dataclass
class CalibrationStep:
    loss: float
    loss_ema: float
    errors: dict[str, float]


class ProportionalCalibrator:
    """Dummy controller: nudge gain and bias along the feature error.

    For a feature driven by signal s with error e = human - robot:
        gain_s += lr_gain * e * |s| - leak * (gain_s - 1)
        bias_s += lr_bias * e       - leak * bias_s

    Two guards keep this dummy stable:
    - it learns only while the human hand is held still: during motion the
      robot lags, the error tracks the motion rather than the calibration,
      and the gain ratchets up on every close/open cycle;
    - the leak is a weak spring back to the defaults, so a pose the robot can
      never reach (a joint limit) settles at a bounded value instead of winding
      the parameter up to its clamp.
    """

    def __init__(
        self,
        *,
        lr_gain: float = 0.02,
        lr_bias: float = 0.005,
        gain_range: tuple[float, float] = (0.25, 4.0),
        bias_range: tuple[float, float] = (-0.5, 0.5),
        leak: float = 0.002,
        still_threshold: float = 0.02,
        still_frames: int = 8,
        ema: float = 0.95,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.params = CalibrationParams()
        self.lr_gain = lr_gain
        self.lr_bias = lr_bias
        self.gain_range = gain_range
        self.bias_range = bias_range
        self.leak = leak
        self.still_threshold = still_threshold
        self.still_frames = still_frames
        self.ema = ema
        self.weights = weights
        self.loss_ema: float | None = None
        self.steps = 0
        self.updates = 0
        self._prev_human: dict[str, float] | None = None
        self._still_count = 0

    def step(
        self,
        human_kp: np.ndarray,
        robot_kp: np.ndarray,
        signals: dict[str, float],
    ) -> CalibrationStep:
        """One update from a human pose, the robot's pose, and the raw signals."""
        human = pose_features(human_kp)
        loss, errors = pose_loss(human, pose_features(robot_kp), self.weights)
        if self._prev_human is not None:
            motion = max(abs(human[k] - self._prev_human[k]) for k in human)
            self._still_count = self._still_count + 1 if motion < self.still_threshold else 0
        self._prev_human = human
        if self._still_count >= self.still_frames:
            self._update(errors, signals)
        self.loss_ema = loss if self.loss_ema is None else (
            self.ema * self.loss_ema + (1 - self.ema) * loss
        )
        self.steps += 1
        return CalibrationStep(loss=loss, loss_ema=self.loss_ema, errors=errors)

    def _update(self, errors: dict[str, float], signals: dict[str, float]) -> None:
        p = self.params
        self.updates += 1
        for feat, err in errors.items():
            for sig in FEATURE_TO_SIGNALS[feat]:
                s = abs(float(signals.get(sig, 0.0)))
                g = p.gain.get(sig, 1.0)
                g += self.lr_gain * err * s - self.leak * (g - 1.0)
                p.gain[sig] = float(np.clip(g, *self.gain_range))
                if feat not in GAIN_ONLY:
                    b = p.bias.get(sig, 0.0)
                    b += self.lr_bias * err - self.leak * b
                    p.bias[sig] = float(np.clip(b, *self.bias_range))
