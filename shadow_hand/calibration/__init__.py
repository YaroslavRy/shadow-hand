"""Self-calibration: compare the human and robot hand poses, tune retargeting.

    human keypoints ─┐                         ┌─> CalibrationParams ─> retargeting
                     ├─> pose_features ─> loss ┤
    robot keypoints ─┘   (shared space)        └─ controller.step()

See docs/SELF_CALIBRATION.md for the loop diagram.
"""

from .controller import (
    CONTROLLERS,
    CalibrationParams,
    CalibrationStep,
    Calibrator,
    ProportionalCalibrator,
    SpringDamperCalibrator,
    pose_loss,
)
from .features import FEATURE_NAMES, mediapipe_to_pixels, pose_features
from .robots import SHADOW_HAND_LANDMARKS, MuJoCoHand, RobotHand, shadow_hand

__all__ = [
    "CONTROLLERS",
    "FEATURE_NAMES",
    "SHADOW_HAND_LANDMARKS",
    "CalibrationParams",
    "CalibrationStep",
    "Calibrator",
    "MuJoCoHand",
    "ProportionalCalibrator",
    "RobotHand",
    "SpringDamperCalibrator",
    "mediapipe_to_pixels",
    "pose_features",
    "pose_loss",
    "shadow_hand",
]
