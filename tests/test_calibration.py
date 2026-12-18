import mujoco
import numpy as np
import pytest

from shadow_hand.calibration import (
    CONTROLLERS,
    FEATURE_NAMES,
    CalibrationParams,
    ProportionalCalibrator,
    mediapipe_to_pixels,
    pose_features,
    pose_loss,
    shadow_hand,
)
from shadow_hand.model import blocked_directions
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


@pytest.mark.parametrize("name", sorted(CONTROLLERS))
def test_controllers_close_the_loop_on_a_toy_plant(name):
    """Robot curl = 0.5 * commanded signal: calibration should find gain ~2."""
    kwargs = {"lr_gain": 0.2, "lr_bias": 0.0, "still_frames": 1}
    kwargs |= {"leak": 0.0} if name == "proportional" else {"stiffness": 0.0, "max_speed": 0.1}
    cal = CONTROLLERS[name](**kwargs)
    human_signal = 0.5
    human = _hand(human_signal)
    for _ in range(600):
        commanded = cal.params.apply({"curl_index": human_signal})["curl_index"]
        robot = _hand(0.5 * commanded)
        step = cal.step(human, robot, {"curl_index": human_signal})
    assert abs(step.errors["curl_index"]) < 0.01
    assert abs(cal.params.gain["curl_index"] - 2.0) < 0.1


@pytest.mark.parametrize("name", sorted(CONTROLLERS))
def test_no_windup_against_a_joint_limit(name):
    """The robot under-curls but its curl joints are pinned: the gain must not grow."""
    cal = CONTROLLERS[name](still_frames=1)
    human, robot = _hand(0.6), _hand(0.2)
    for _ in range(200):
        cal.step(human, robot, {"curl_index": 0.6}, blocked={"curl_index": 1})
    assert cal.params.gain.get("curl_index", 1.0) <= 1.0
    assert cal.params.bias.get("curl_index", 0.0) <= 0.0


def test_blocked_directions_reports_pinned_signals():
    # A full fist drives both index curl actuators (FFJ3, FFJ0) to their upper limit.
    assert blocked_directions({"curl_index": 1.5})["curl_index"] == 1
    assert "curl_index" not in blocked_directions({"curl_index": 0.5})


def test_mediapipe_to_pixels_restores_uniform_units():
    kp = np.array([[0.5, 0.5, 0.1]] * 21)
    px = mediapipe_to_pixels(kp, (640, 480))
    assert np.allclose(px[0], [320.0, 240.0, 64.0])


def test_shadow_hand_adapter_reads_21_keypoints():
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    kp = shadow_hand(model).keypoints(data)
    assert kp.shape == (21, 3) and np.isfinite(kp).all()
    # An open robot hand has nearly straight fingers.
    assert pose_features(kp)["curl_middle"] < 0.2


def test_palm_frame_puts_wrist_at_origin_and_middle_knuckle_on_y():
    from shadow_hand.calibration.monitor import palm_frame

    kp = (_hand(0.3) @ _random_rotation(3).T) * 2.5 + 7.0
    f = palm_frame(kp)
    assert np.allclose(f[0], 0.0)
    assert np.allclose(f[9], [0.0, 1.0, 0.0], atol=1e-9)


def test_props_switch_contact_and_visibility():
    from shadow_hand.scene import Props

    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    props = Props(model)
    assert props.geoms, "the scene should have a ball"
    before = model.geom_contype[props.geoms].copy()
    assert props.toggle() is False
    assert (model.geom_contype[props.geoms] == 0).all()
    assert (model.geom_rgba[props.geoms, 3] == 0).all()
    props.set_enabled(True)
    assert (model.geom_contype[props.geoms] == before).all()


def test_keys_become_commands():
    import queue

    from shadow_hand.calibration.panel import forward_key

    q = queue.Queue()
    for key in (ord("B"), ord("p"), ord("r"), ord("x"), -1):
        forward_key(key, q)
    assert [q.get_nowait() for _ in range(q.qsize())] == [
        "toggle_ball", "toggle_pause", "reset_calibration",
    ]


def test_panel_renders_empty_and_live_states():
    from shadow_hand.calibration.monitor import CalibrationMonitor
    from shadow_hand.calibration.panel import HEIGHT, WIDTH, render_calibration_panel

    cal = ProportionalCalibrator(still_frames=1)
    monitor = CalibrationMonitor(controller="proportional")
    empty = monitor.snapshot(cal, hand_seen=False, ball=True)
    assert render_calibration_panel(empty).shape == (HEIGHT, WIDTH, 3)
    human, robot = _hand(0.5), _hand(0.2)
    for _ in range(5):
        step = cal.step(human, robot, {"curl_index": 0.5})
        monitor.record(step, human, robot, {"curl_index": 1}, robot)
    live = monitor.snapshot(cal, hand_seen=True, ball=False)
    assert live.learning and live.twin_long is not None
    assert render_calibration_panel(live, scale=2).shape == (2 * HEIGHT, 2 * WIDTH, 3)


def test_only_the_right_hand_drives_the_robot():
    from shadow_hand.tracking import select_hand

    assert select_hand(["Right"]) == 0
    assert select_hand(["Left", "Right"]) == 1
    assert select_hand(["Left"]) is None
    assert select_hand([]) is None


def test_panel_asks_for_the_right_hand():
    from shadow_hand.calibration.monitor import CalibrationMonitor
    from shadow_hand.calibration.panel import _phase

    snap = CalibrationMonitor("spring").snapshot(
        ProportionalCalibrator(), hand_seen=False, ball=True, wrong_hand=True
    )
    assert _phase(snap) == ("Show your right hand", False)
