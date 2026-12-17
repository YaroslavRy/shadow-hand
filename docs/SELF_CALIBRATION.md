# Self-calibration

Goal: the retargeting tunes itself by watching how well the robot hand
reproduces the human hand, so it works for any person, camera and, later,
any robot hand.

To see it next to the robot and the tactile dashboard, look at the [demo GIF](images/demo.gif),
or render the full video with `uv run python -m shadow_hand.media`.

![Self-calibration panel replaying a recorded right-hand session](images/self-calibration-panel.gif)

*The calibration panel replaying a recorded right-hand session (690 frames,
2 passes, real time). Left: the human right hand (white) over the robot's
right hand (magenta), both seen from the back as in the camera preview, so
the thumb is on the left; a spring joins every joint pair that disagrees.
Right: pose loss of the calibrated robot against an uncalibrated twin on the
same frames, and every gain and bias as it moves.*

## The loop

![Animated self-calibration loop](images/self-calibration-loop.svg)

The same loop as a Mermaid graph (renders on GitHub):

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
    rt -. "joint limit hit<br/>(anti-windup)" .-> cc

    classDef calib fill:#33204A,stroke:#C24B86,color:#EDE3EC;
    class fh,fr,loss,cc,rpe calib;
```

The highlighted boxes are `shadow_hand/calibration/`.

| Box | Code | What it does |
|---|---|---|
| Robot pose adapter | `robots.py` | Reads the robot's 21 landmark positions (MediaPipe order) from MuJoCo forward kinematics. **The only robot-specific piece.** |
| Pose features | `features.py` | Same function on both sides: per-finger flexion, spread, thumb opposition. Invariant to position, rotation, scale and bone lengths, so human and robot are directly comparable. |
| LOSS | `controller.py: pose_loss` | Mean squared feature error, plus the signed error per feature. |
| Calibration controller | `controller.py` | Turns errors into parameter updates: `ProportionalCalibrator` (stage 1) or `SpringDamperCalibrator` (stage 2, default). Learns only while both hands hold still. |
| Anti-windup | `model.py: blocked_directions` | Tells the controller which signals already drive their joints into a limit, so it stops pushing that way. |
| Parameters | `CalibrationParams` | Per retargeting signal: `signal' = gain * signal + bias`. Defaults (1, 0) = no change. |
| Uncalibrated twin | `twin.py` | An invisible copy of the robot driven by the default mapping, in its own MjData. Calibrated loss vs. twin loss on the same frames is the honest measure of the effect. |
| Monitor + panel | `monitor.py`, `panel.py` | Collect what the panel shows and draw it in its own process, like the sensor panel. |

## Run it

```bash
# live, with your camera (logs the loss every 5 s); spring controller by default
uv run mjpython -m shadow_hand.main --self-calibrate
uv run mjpython -m shadow_hand.main --self-calibrate proportional

# the tactile ball and its thread start off while calibrating (contact reads
# as pose error); B toggles them live, --ball keeps them on from the start
uv run mjpython -m shadow_hand.main --self-calibrate --ball

# offline: replay a recorded data/hand_log.csv through the loop, vs. baseline
uv run python -m shadow_hand.calibration.replay --epochs 8 --controller proportional spring

# offline, watching the panel (real time), or recording it
uv run python -m shadow_hand.calibration.replay --show
uv run python -m shadow_hand.calibration.replay --gif docs/images/self-calibration-panel.gif --epochs 2
```

## Right hand only

The robot is a right Shadow Hand, and the retargeting (signed spreads, wrist
tilt) and the overlay assume a right hand. The tracker looks for up to two
hands and uses only the one MediaPipe labels *Right*. A left hand alone is
drawn greyed out in the preview, the robot holds its pose and calibration
waits. A mirrored left-hand mode (`--hand left`) is planned.

## The panel

`--self-calibrate` opens a third window, *Shadow Hand Self-Calibration*, below
the camera preview.

| Part | What it shows |
|---|---|
| Header | Controller, and the phase: **Learning**, **Waiting for still hands**, **Show your right hand**, **No hand in view** or **Paused**. |
| Pose loss | Smoothed loss of the real (calibrated) robot. Lower is better. |
| Vs uncalibrated | Loss over the last ~7 s compared with the uncalibrated twin on the same frames. Negative = calibration helps. The live loss depends far more on the pose you hold than on calibration, so "vs start" would mislead. |
| Stillness | Progress towards the still-hands gate (8 frames). Learning happens only at 100 %. |
| Updates | How many frames updated the parameters. |
| Skeleton springs | Your right hand and the robot's in a shared palm frame (wrist at the origin, palm length 1), seen from the back like the camera preview (thumb on the left) and tilted so curl is visible. Each joint pair that disagrees is joined by a spring; colour and length show the error. |
| Pose loss over time | Calibrated (magenta, filled) vs. uncalibrated twin (grey). |
| Parameters | Gain per signal as a bar around 1, bias around 0. **LIMIT**: that signal's joints are pinned at a joint limit, so the controller is not pushing it further. |

Keys (in the calibration panel or the camera preview; the MuJoCo viewer
already uses most letters):

| Key | Action |
|---|---|
| `B` | Tactile ball on/off (contact and visibility), works without `--self-calibrate` too |
| `P` | Pause / resume learning |
| `R` | Reset all parameters to defaults |

## What the controllers do

```text
stage 1, proportional:   p += lr · force − leak · (p − rest)
stage 2, spring–damper:  v += lr · force − k · (p − rest) − c · v;   p += v
force: gain → e · |signal|,  bias → e          (e = human − robot)
```

In the spring–damper, each parameter is a mass: the error pushes it, a weak
spring pulls it back to its default, damping stops it overshooting. Between
updates (hands moving) the masses brake to a stop.

## Results

Replay of a 690-frame recording, mean loss per pass, ball out of contact:

| pass | 1 | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|
| baseline | 0.0342 | 0.0348 | 0.0348 | 0.0348 | 0.0348 |
| proportional | 0.0312 | 0.0294 | 0.0294 | 0.0294 | 0.0292 |
| spring–damper | 0.0306 | 0.0295 | 0.0294 | 0.0293 | 0.0292 |

About 16 % below baseline, converged in two passes, no overshoot, every
parameter within ±20 % of its default. On this recording the spring is barely
faster than the proportional controller: the overshoot it was built for turned
out to have other causes (below). It should matter more on live, noisier input.

## Lessons from the replays

Each of these first looked like a controller problem:

1. **Compare angles, not lengths.** A chord / finger-length curl measure
   depends on bone proportions: a human fist scored 0.7, the robot's full fist
   0.33, and the gains ran to their clamp. Summed joint angles fixed it.
2. **Learn only when both hands hold still.** While the human moves, the robot
   lags and gains ratchet up on every close/open cycle; right after the human
   stops, the robot is still catching up.
3. **Anti-windup at joint limits.** A human fist bends middle/ring further than
   the Shadow Hand can. Pushing on a pinned joint wound the gain up to its
   clamp; now the retargeting reports pinned signals and the controller stops
   pushing that way.
4. **The swinging ball is a confound.** It reacts chaotically to small finger
   changes, and a finger blocked by it reads as a pose error. That, not the
   controller, caused the periodic "overshoot" (0.059 on some passes). The
   replay takes it out of contact; live, contact should gate learning (next).
5. **Undo MediaPipe's aspect squash.** Normalised landmarks divide x by the
   image width and y by the height; on 640×480 that squashes the hand
   sideways by 0.75. Converting to pixels is exact and free. Measured on
   exact robot poses, this squash alone causes a loss of 0.003; halving the
   depth causes 0.021, close to the remaining loss itself, so depth is the
   next measurement to fix.
6. **MediaPipe on the rendered robot (tested, parked).** Running MediaPipe on
   the robot too would make both measurements share the same errors and would
   work on a real robot with only a camera. But it found the stock Shadow Hand
   in 0 of 32 renders, a skin-coloured one in 9 of 32 (never the open hand),
   readings varied 0.12–0.92 with viewpoint for one pose, and it cannot see
   non-humanlike hands at all. Kept as an option for later (another
   `RobotHand` adapter), not the default.

## Next stages

1. **Contact-gated learning.** Use the tactile sensors: no updates while a
   finger touches something, since contact, not calibration, explains the error.
2. **Metric depth.** Use MediaPipe's world landmarks (metric 3D) for the loss
   instead of image-normalised z.
3. **Smoothing across features (PDE-style).** Neighbouring fingers share
   calibration (diffusion over the finger graph), so a noisy finger borrows
   from its neighbours.
4. **Small learned optimizer.** A tiny network that maps (error history,
   signal) to parameter updates, trained on replays.
5. **Universal comparison space.** Features that work for any number of
   fingers (fingertip-to-palm distances, thumb-to-finger gaps), then a learned
   shared embedding. New robots get an adapter (a map from their bodies/sites
   to hand landmarks, or MediaPipe on their image) plus their actuator map.
