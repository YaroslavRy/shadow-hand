"""Hand pose features shared by the human and the robot side of the loss.

Both sides are described by the same 21 keypoints in MediaPipe's layout
(0 wrist; thumb 1-4; index 5-8; middle 9-12; ring 13-16; pinky 17-20).
Every feature is invariant to translation, rotation and uniform scale, so a
human hand in camera coordinates and a robot hand in simulator coordinates can
be compared directly: no camera calibration and no hand-size matching needed.
"""

from __future__ import annotations

import numpy as np

FINGERS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

FEATURE_NAMES = (
    "curl_thumb",
    "curl_index",
    "curl_middle",
    "curl_ring",
    "curl_pinky",
    "spread_index",
    "spread_ring",
    "spread_pinky",
    "thumb_oppose",
)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.zeros_like(v)


def _curl(kp: np.ndarray, chain: tuple[int, int, int, int]) -> float:
    """Total flexion along the finger, in units of pi (0 = straight).

    Summed bend angles between consecutive bones, starting from the palm bone
    (wrist -> knuckle). Angles do not depend on bone lengths, so a human and a
    robot finger with different proportions give the same value in the same pose.
    """
    pts = [kp[0], *(kp[i] for i in chain)]
    bones = [b - a for a, b in zip(pts, pts[1:])]
    return float(sum(_angle(u, v) for u, v in zip(bones, bones[1:])) / np.pi)


def _angle(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.arccos(np.clip(np.dot(_unit(u), _unit(v)), -1.0, 1.0)))


def mediapipe_to_pixels(kp: np.ndarray, image_size: tuple[int, int] = (640, 480)) -> np.ndarray:
    """Undo MediaPipe's per-axis normalisation of image landmarks.

    x is divided by the image width and y by the height, so in normalised
    units a hand on a 640x480 frame is squashed sideways by 0.75; z uses
    roughly the scale of x. Angles are only meaningful in uniform units.
    """
    w, h = image_size
    return np.asarray(kp, dtype=float) * np.array([w, h, w], dtype=float)


def pose_features(kp: np.ndarray) -> dict[str, float]:
    """Map (21, 3) keypoints to named, frame-invariant pose features."""
    kp = np.asarray(kp, dtype=float)
    feats = {f"curl_{name}": _curl(kp, chain) for name, chain in FINGERS.items()}
    # Spread: angle between each finger's proximal bone and the middle finger's.
    middle = kp[10] - kp[9]
    feats["spread_index"] = _angle(kp[6] - kp[5], middle)
    feats["spread_ring"] = _angle(kp[14] - kp[13], middle)
    feats["spread_pinky"] = _angle(kp[18] - kp[17], middle)
    # Opposition: thumb tip to pinky base, in units of palm width.
    palm_width = np.linalg.norm(kp[17] - kp[5]) + 1e-9
    feats["thumb_oppose"] = float(1.0 - np.linalg.norm(kp[4] - kp[17]) / (1.5 * palm_width))
    return feats
