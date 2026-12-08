import mujoco
import numpy as np

from shadow_hand.calibration import (
    FEATURE_NAMES,
    CalibrationParams,
    ProportionalCalibrator,
    pose_features,
    pose_loss,
    shadow_hand,
)
from shadow_hand.settings import SCENE_PATH


def _hand(curl: float = 0.0) -> np.ndarray:
    """A planar toy hand: five fingers fanned from the wrist, each bent by `curl`."""
    kp = np.zeros((21, 3))
    for f, base_angle in enumerate(np.linspace(-0.6, 0.6, 5)):
        direction = np.array([np.sin(base_angle), np.cos(base_angle), 0.0])
        pos = direction * 1.0
        kp[1 + 4 * f] = pos
        heading = direction
        for j in range(1, 4):
            # Tilt each bone further out of the palm plane; flexion grows with `curl`.
            heading = heading * np.cos(curl) + np.array([0, 0, 1.0]) * np.sin(curl)
            heading /= np.linalg.norm(heading)
            pos = pos + heading * 0.4
            kp[1 + 4 * f + j] = pos
    return kp


def _random_rotation(seed: int) -> np.ndarray:
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_features_ignore_position_rotation_and_scale():
    kp = _hand(curl=0.4)
    moved = (kp @ _random_rotation(0).T) * 3.7 + np.array([5.0, -2.0, 1.0])
    a, b = pose_features(kp), pose_features(moved)
    assert set(a) == set(FEATURE_NAMES)
    for name in FEATURE_NAMES:
        assert abs(a[name] - b[name]) < 1e-6, name


def test_curl_grows_with_flexion():
    assert pose_features(_hand(0.6))["curl_index"] > pose_features(_hand(0.2))["curl_index"]


def test_loss_is_zero_for_identical_poses():
    f = pose_features(_hand(0.3))
    loss, errors = pose_loss(f, f)
    assert loss == 0.0 and all(e == 0.0 for e in errors.values())


def test_default_params_are_identity():
    signals = {"curl_index": 0.7, "spread_ring": -0.1}
    assert CalibrationParams().apply(signals) == signals


def test_calibrator_waits_for_a_still_hand():
    cal = ProportionalCalibrator(still_frames=3)
    human, robot = _hand(0.6), _hand(0.2)
    for _ in range(3):
        cal.step(human, robot, {"curl_index": 0.6})
    assert cal.updates == 0
    cal.step(human, robot, {"curl_index": 0.6})
    assert cal.updates == 1
    # The robot under-curls, so the curl gain must go up.
    assert cal.params.gain["curl_index"] > 1.0


def test_calibrator_closes_the_loop_on_a_toy_plant():
    """Robot curl = 0.5 * commanded signal: calibration should find gain ~2."""
    cal = ProportionalCalibrator(lr_gain=0.2, lr_bias=0.0, leak=0.0, still_frames=1)
    human_signal = 0.5
    human = _hand(human_signal)
    for _ in range(400):
        commanded = cal.params.apply({"curl_index": human_signal})["curl_index"]
        robot = _hand(0.5 * commanded)
        step = cal.step(human, robot, {"curl_index": human_signal})
    assert step.errors["curl_index"] < 0.01
    assert abs(cal.params.gain["curl_index"] - 2.0) < 0.1


def test_shadow_hand_adapter_reads_21_keypoints():
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    kp = shadow_hand(model).keypoints(data)
    assert kp.shape == (21, 3) and np.isfinite(kp).all()
    # An open robot hand has nearly straight fingers.
    assert pose_features(kp)["curl_middle"] < 0.2
