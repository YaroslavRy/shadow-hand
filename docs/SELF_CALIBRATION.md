# Self-calibration

Goal: the retargeting tunes itself by watching how well the robot hand
reproduces the human hand, so it works for any person, camera and, later,
any robot hand.

## The loop

```mermaid
flowchart LR
    cam[Camera] --> mp[MediaPipe<br/>pose estimation]
    mp -- "human keypoints (21)" --> rt[Retargeting<br/>signals → actuators]
    rt --> robot[Robot hand<br/>MuJoCo]
    robot --> rpe[Robot pose<br/>adapter]

    mp -- human keypoints --> fh[Pose features]
    rpe -- "robot keypoints (21)" --> fr[Pose features]
    fh --> loss((LOSS))
    fr --> loss
    loss --> cc[Calibration<br/>controller]
    cc -- "tweak gain / bias" --> rt

    classDef calib fill:#33204A,stroke:#C24B86,color:#EDE3EC;
    class fh,fr,loss,cc,rpe calib;
```

The highlighted boxes are `shadow_hand/calibration/`.

| Box | Code | What it does |
|---|---|---|
| Robot pose adapter | `robots.py` | Reads the robot's 21 landmark positions (MediaPipe order) from MuJoCo forward kinematics. **The only robot-specific piece.** |
| Pose features | `features.py` | Same function on both sides: per-finger flexion, spread, thumb opposition. Invariant to position, rotation, scale and bone lengths, so human and robot are directly comparable. |
| LOSS | `controller.py: pose_loss` | Mean squared feature error, plus the signed error per feature. |
| Calibration controller | `controller.py: ProportionalCalibrator` | Turns errors into parameter updates. |
| Parameters | `CalibrationParams` | Per retargeting signal: `signal' = gain * signal + bias`. Defaults (1, 0) = no change. |

## Run it

```bash
# live, with your camera (logs the loss every 5 s)
uv run mjpython -m shadow_hand.main --self-calibrate

# offline: replay a recorded data/hand_log.csv through the loop, vs. baseline
uv run python -m shadow_hand.calibration.replay --epochs 8
```

## Stage 1: the dummy controller (now)

LMS-style update per signal, with error `e = human − robot`:

```text
gain += lr_gain · e · |signal| − leak · (gain − 1)
bias += lr_bias · e            − leak · bias
```

Two lessons from the first replay runs, both now built in:

1. **Learn only while the hand is still.** During motion the robot lags, so the
   error follows the motion, not the calibration, and gains ratchet upward on
   every close/open cycle. Updates wait for 8 still frames.
2. **Some poses are unreachable.** A human fist bends middle/ring further than
   the Shadow Hand's joint limits allow. Without the `leak` spring back to the
   defaults the gain winds up to its clamp.

Also learned: the first curl feature (fingertip chord / finger length) is not
comparable across hands with different bone proportions; summed joint angles
are.

Replay of a 690-frame recording (mean loss per pass):

| pass | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| baseline | 0.036 | 0.036 | 0.036 | 0.036 | 0.036 | 0.036 | 0.036 |
| self-calibrated | 0.034 | 0.030 | 0.028 | **0.041** | **0.059** | 0.031 | 0.027 |

It beats the baseline by about 25 % when it settles, with parameters
within ±20 % of default, but it is not stable yet: passes 5–6 overshoot. That
is the job of stage 2.

## Next stages

1. **Spring–damper controller.** Parameters as masses on springs: error is
   the force, the leak is the spring to the default, plus damping. Smoother,
   no overshoot; same `step()` interface.
2. **Smoothing across features (PDE-style).** Neighbouring fingers share
   calibration (diffusion over the finger graph), so a noisy finger borrows
   from its neighbours.
3. **Small learned optimizer.** A tiny network that maps (error history,
   signal) to parameter updates, trained on replays.
4. **Better measurement.** MediaPipe world landmarks (metric) instead of
   image-normalised coordinates; per-feature reachability, so unreachable
   targets are excluded instead of only damped.
5. **Universal interface.** New robots get an adapter: a landmark map from
   their bodies/sites to the 21 MediaPipe points, plus their own actuator map.
   The features, loss and controllers stay unchanged.
