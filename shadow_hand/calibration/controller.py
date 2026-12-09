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
    learning: bool = False  # did this step update the parameters
    stillness: float = 0.0  # 0..1 progress towards the still-hands gate


class Calibrator:
    """Shared loop logic: loss, gating, bookkeeping. Subclasses define `_update`.

    Updates happen only once both hands have held still for `still_frames`
    frames. While the human moves, the robot lags and the error follows the
    motion, not the calibration (gains ratchet up on every close/open cycle);
    right after the human stops, the robot is still catching up and the error
    overstates the miss (overshoot).
    """

    def __init__(
        self,
        *,
        gain_range: tuple[float, float] = (0.25, 4.0),
        bias_range: tuple[float, float] = (-0.5, 0.5),
        still_threshold: float = 0.02,
        still_frames: int = 8,
        ema: float = 0.95,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.params = CalibrationParams()
        self.gain_range = gain_range
        self.bias_range = bias_range
        self.still_threshold = still_threshold
        self.still_frames = still_frames
        self.ema = ema
        self.weights = weights
        self.loss_ema: float | None = None
        self.steps = 0
        self.updates = 0
        self._prev: tuple[dict[str, float], dict[str, float]] | None = None
        self._still_count = 0
        self._blocked: dict[str, int] = {}
        self.paused = False

    def step(
        self,
        human_kp: np.ndarray,
        robot_kp: np.ndarray,
        signals: dict[str, float],
        blocked: dict[str, int] | None = None,
    ) -> CalibrationStep:
        """One update from a human pose, the robot's pose, and the raw signals.

        `blocked` maps a signal to the direction (+1/-1) in which its actuators
        sit at a joint limit; updates that would push further that way are
        skipped (anti-windup), since the robot cannot follow them.
        """
        human, robot = pose_features(human_kp), pose_features(robot_kp)
        loss, errors = pose_loss(human, robot, self.weights)
        if self._prev is not None:
            prev_h, prev_r = self._prev
            motion = max(
                max(abs(human[k] - prev_h[k]) for k in human),
                max(abs(robot[k] - prev_r[k]) for k in robot),
            )
            self._still_count = self._still_count + 1 if motion < self.still_threshold else 0
        self._prev = (human, robot)
        learning = self._still_count >= self.still_frames and not self.paused
        if learning:
            self.updates += 1
            self._blocked = blocked or {}
            self._update(errors, signals)
        else:
            self._hold()
        self.loss_ema = loss if self.loss_ema is None else (
            self.ema * self.loss_ema + (1 - self.ema) * loss
        )
        self.steps += 1
        return CalibrationStep(
            loss=loss,
            loss_ema=self.loss_ema,
            errors=errors,
            learning=learning,
            stillness=min(1.0, self._still_count / max(1, self.still_frames)),
        )

    def reset(self) -> None:
        """Back to default parameters (gain 1, bias 0) and a fresh loss average."""
        self.params = CalibrationParams()
        self.loss_ema = None
        self.steps = self.updates = 0
        self._prev = None
        self._still_count = 0
        self._hold()

    def _targets(self, errors: dict[str, float], signals: dict[str, float]):
        """Yield (kind, signal, force, rest) for every tunable parameter.

        A force that would move the corrected signal further into a joint
        limit is zeroed: the spring can still pull the parameter back.
        """
        for feat, err in errors.items():
            for sig in FEATURE_TO_SIGNALS[feat]:
                raw = float(signals.get(sig, 0.0))
                pinned = self._blocked.get(sig, 0)
                # d(signal')/d(gain) = raw, d(signal')/d(bias) = 1.
                gain_force = err * abs(raw)
                if pinned and np.sign(gain_force * raw) == pinned:
                    gain_force = 0.0
                yield "gain", sig, gain_force, 1.0
                if feat not in GAIN_ONLY:
                    bias_force = 0.0 if pinned and np.sign(err) == pinned else err
                    yield "bias", sig, bias_force, 0.0

    def _set(self, kind: str, sig: str, value: float) -> float:
        lo, hi = self.gain_range if kind == "gain" else self.bias_range
        clipped = float(np.clip(value, lo, hi))
        getattr(self.params, kind)[sig] = clipped
        return clipped

    def _get(self, kind: str, sig: str, rest: float) -> float:
        return getattr(self.params, kind).get(sig, rest)

    def _update(self, errors: dict[str, float], signals: dict[str, float]) -> None:
        raise NotImplementedError

    def _hold(self) -> None:
        """Called on frames without an update."""


class ProportionalCalibrator(Calibrator):
    """Stage 1: nudge each parameter along its error, with a leak to default.

        gain += lr_gain * e * |s| - leak * (gain - 1)
        bias += lr_bias * e       - leak * bias

    The leak is a weak spring back to the defaults, so a pose the robot can
    never reach (a joint limit) settles at a bounded value instead of winding
    the parameter up to its clamp.
    """

    def __init__(
        self,
        *,
        lr_gain: float = 0.02,
        lr_bias: float = 0.005,
        leak: float = 0.002,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.lr = {"gain": lr_gain, "bias": lr_bias}
        self.leak = leak

    def _update(self, errors, signals) -> None:
        for kind, sig, force, rest in self._targets(errors, signals):
            v = self._get(kind, sig, rest)
            self._set(kind, sig, v + self.lr[kind] * force - self.leak * (v - rest))


class SpringDamperCalibrator(Calibrator):
    """Stage 2: every parameter is a mass on a damped spring.

    Per update (dt = 1, mass = 1), for a parameter p with velocity v:

        a = lr * e * |s|  -  k * (p - rest)  -  c * v
        v += a;  p += v

    The error is the force that pulls the parameter, `k` is the spring back to
    the default (the leak of stage 1), and `c` is damping: momentum smooths out
    noisy per-frame errors and the damping removes the overshoot. While the
    hands move there are no updates and the parameters brake to a stop.
    """

    def __init__(
        self,
        *,
        lr_gain: float = 0.02,
        lr_bias: float = 0.005,
        stiffness: float = 0.002,
        damping: float = 0.4,
        max_speed: float = 0.02,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.lr = {"gain": lr_gain, "bias": lr_bias}
        self.stiffness = stiffness
        self.damping = damping
        self.max_speed = max_speed
        self.velocity: dict[tuple[str, str], float] = {}

    def _update(self, errors, signals) -> None:
        for kind, sig, force, rest in self._targets(errors, signals):
            key = (kind, sig)
            p = self._get(kind, sig, rest)
            v = self.velocity.get(key, 0.0)
            a = self.lr[kind] * force - self.stiffness * (p - rest) - self.damping * v
            v = float(np.clip(v + a, -self.max_speed, self.max_speed))
            new = self._set(kind, sig, p + v)
            # Hitting a clamp stops the mass instead of letting it push on.
            self.velocity[key] = v if new == p + v else 0.0

    def _hold(self) -> None:
        self.velocity.clear()


CONTROLLERS = {
    "proportional": ProportionalCalibrator,
    "spring": SpringDamperCalibrator,
}
