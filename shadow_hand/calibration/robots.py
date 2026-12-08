"""Robot hand adapters: the one piece that changes per robot.

An adapter answers a single question, "where is each of the 21 MediaPipe
landmarks on this robot right now?", so the loss and the calibrator never
know which hand they are calibrating. A new hand (Allegro, LEAP, Inspire...)
needs a new landmark map, nothing else.
"""

from __future__ import annotations

from typing import Protocol

import mujoco
import numpy as np


class RobotHand(Protocol):
    name: str

    def keypoints(self, data) -> np.ndarray:
        """Current (21, 3) keypoints in MediaPipe landmark order."""


# MediaPipe index -> ("body" | "site", name). A body's origin is the joint
# that moves it, so e.g. rh_ffproximal sits at the index MCP joint.
SHADOW_HAND_LANDMARKS = {
    0: ("body", "rh_palm"),
    1: ("body", "rh_thproximal"),
    2: ("body", "rh_thmiddle"),
    3: ("body", "rh_thdistal"),
    4: ("site", "thumb_tip_site"),
    5: ("body", "rh_ffproximal"),
    6: ("body", "rh_ffmiddle"),
    7: ("body", "rh_ffdistal"),
    8: ("site", "index_tip_site"),
    9: ("body", "rh_mfproximal"),
    10: ("body", "rh_mfmiddle"),
    11: ("body", "rh_mfdistal"),
    12: ("site", "middle_tip_site"),
    13: ("body", "rh_rfproximal"),
    14: ("body", "rh_rfmiddle"),
    15: ("body", "rh_rfdistal"),
    16: ("site", "ring_tip_site"),
    17: ("body", "rh_lfproximal"),
    18: ("body", "rh_lfmiddle"),
    19: ("body", "rh_lfdistal"),
    20: ("site", "pinky_tip_site"),
}


class MuJoCoHand:
    """Reads landmark positions straight from MuJoCo's forward kinematics."""

    def __init__(self, model, landmarks: dict[int, tuple[str, str]], name: str) -> None:
        self.name = name
        obj = {"body": mujoco.mjtObj.mjOBJ_BODY, "site": mujoco.mjtObj.mjOBJ_SITE}
        self._refs = []
        for idx in range(21):
            kind, ref = landmarks[idx]
            oid = mujoco.mj_name2id(model, obj[kind], ref)
            if oid < 0:
                raise ValueError(f"{name}: {kind} {ref!r} not found in model")
            self._refs.append((kind, oid))

    def keypoints(self, data) -> np.ndarray:
        return np.array(
            [data.xpos[i] if kind == "body" else data.site_xpos[i] for kind, i in self._refs]
        )


def shadow_hand(model) -> MuJoCoHand:
    return MuJoCoHand(model, SHADOW_HAND_LANDMARKS, "Shadow Hand (MuJoCo)")
