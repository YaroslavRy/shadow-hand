"""An invisible, uncalibrated copy of the robot: the honest baseline.

The live loss depends far more on the pose being held than on calibration, so
"loss now vs. loss at the start" says little. The twin shares the model, runs
in its own MjData, and receives the same human poses through the *uncalibrated*
mapping. Calibrated loss vs. twin loss on the same frames is the real effect.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .robots import RobotHand


class UncalibratedTwin:
    def __init__(self, model, hand_factory) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        mujoco.mj_forward(model, self.data)
        self.hand: RobotHand = hand_factory(model)
        self._act = {model.actuator(i).name: i for i in range(model.nu)}
        self._prev: dict[str, float] = {}

    def step(self, targets: dict[str, float], smoothing: float, substeps: int) -> None:
        for name, v in targets.items():
            v = smoothing * self._prev.get(name, v) + (1 - smoothing) * v
            self._prev[name] = v
            aid = self._act.get(name, -1)
            if aid != -1:
                self.data.ctrl[aid] = v
        for _ in range(substeps):
            mujoco.mj_step(self.model, self.data)

    def keypoints(self) -> np.ndarray:
        return self.hand.keypoints(self.data)
