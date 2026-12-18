# How the hand works

This page follows one webcam frame all the way to robot joint torques and touch forces, in seven schemes.
Every number comes from the code: [`shadow_hand/model.py`](../shadow_hand/model.py),
[`shadow_hand/settings.py`](../shadow_hand/settings.py) and the MuJoCo model
[`space_assets/shadow_hand/right_hand.xml`](../space_assets/shadow_hand/right_hand.xml).
It is also published, with the same diagrams, at
[yaroslavry.github.io/projects/shadow-hand/how-it-works.html](https://yaroslavry.github.io/projects/shadow-hand/how-it-works.html).

For more detail, see [RETARGETING.md](RETARGETING.md) on other retargeting approaches and
[SELF_CALIBRATION.md](SELF_CALIBRATION.md) on the calibration loop.

## 1. The whole pipeline, one frame

A camera frame passes through four transformations, and each one changes what the numbers mean:
**pixels → points → signals → angles → torques**. Touch readings come back out of the physics.

![Pipeline: camera, MediaPipe, signals, actuator map, smoothing, MuJoCo, touch, dashboard](images/how-it-works/01-pipeline.svg)

## 2. Two skeletons: 21 points vs. 24 joints

MediaPipe gives **positions**: 21 points and no angles. The robot is defined by **angles**: 24 joints
driven by 20 motors. Retargeting is the step that converts one into the other. Both skeletons show a right hand seen from the back,
as in the mirrored camera preview, so the thumb is on the left.

![The 21 MediaPipe landmarks next to the Shadow Hand's joints](images/how-it-works/02-skeletons.svg)

- **Four fingers:** each has J4, which spreads the finger sideways at the knuckle, and J3, which bends the knuckle. J2 and J1 are the two outer
  joints. **One** motor (J0) drives their sum through a fixed tendon, so q₂ + q₁ = u. This mimics the coupled
  human fingertip.
- **Little finger:** it has an extra joint, J5, that cups the palm.
- **Thumb:** it has five joints: J5 rotates it, J4 abducts it, J3 is the hub (held at 0), J2 bends the middle and J1 bends the tip.
- **Wrist:** WRJ2 moves it side to side and WRJ1 pitches it.

## 3. Curl: chord against path

How bent is a finger? Compare two lengths:
- the **straight-line distance** from knuckle to tip (the chord)
- the **length along the bones** (the path)

A straight finger has chord = path. Bending shortens the chord, while the path stays the same because bones don't stretch. The ratio of the two doesn't depend on
hand size or distance from the camera.

```
curl = clip( 2 · (1 − |tip − mcp| / (|pip − mcp| + |dip − pip| + |tip − dip|)), 0, 1 )
```

![A half-bent finger with its chord, the curl arithmetic, curl over the whole bend, and the robot finger it commands](images/how-it-works/03-curl.svg)

On the [site version](https://yaroslavry.github.io/projects/shadow-hand/how-it-works.html#s3) this figure is interactive: drag the three joints and watch every number change.

One curl value drives two motors per finger:
- J3 = 1.57·curl, which covers 0 to 90°
- J0 = 3.14·curl, which covers J2 + J1 from 0 to 180°

The ×2 in the formula means curl already reaches 1 once the chord is half the path.

## 4. Spread: a signed angle in the image plane

Spread is the angle between a finger's first bone and the middle finger's first bone. It is measured in the
image plane (x, y). Depth is dropped because MediaPipe's z is noisy. The angle is **signed**, so the
robot can tell a finger fanning outward from one crossing inward.

```
spread = atan2( v_mid × v_finger , v_mid · v_finger )      v = MCP → PIP, 2D
index: sign flipped (it sits on the other side of middle) · middle: not driven, held at 0
```

![Spread when the fingers fan out, lie parallel and cross inward](images/how-it-works/04-spread.svg)

The spread targets are FFJ4, RFJ4 = −0.9·spread and LFJ4 = −0.45·spread. All three are clipped to ±0.34 rad (±19.5°),
which is the robot's knuckle limit. The minus sign comes from the joint axis in the MJCF, (0 −1 0).

## 5. Thumb: one distance and three angles

The thumb moves in 3D more than any finger, so it gets four signals:

```
oppose    = 1 − |thumb tip(4) − pinky MCP(17)| / (1.5 · palm width |5 − 17|)   → THJ5 = clip(4.0·s − 0.5, ±1.05)
abduct    = ∠( wrist→index MCP , thumb 1→2 )                              → THJ4 = clip(1.5·s − 0.2, 0…1.22)
mid bend  = ∠( bone 1→2 , bone 2→3 )                                        → THJ2 = clip(2.0·s, ±0.70)
tip bend  = ∠( bone 2→3 , bone 3→4 )                                        → THJ1 = clip(2.0·s, −0.26…1.57)
```

![Opposition for an open, halfway and opposed thumb](images/how-it-works/05-thumb.svg)

## 6. From 13 signals to 20 motors

Each motor listens to exactly one signal. The signal passes through a straight line, which is cut off at the joint's limits:

```
target = clip( gain · signal + offset , joint limits )
```

![Every signal and the motors it drives, with gain, offset and limits](images/how-it-works/06-signal-map.svg)

![Mapping curves for FFJ3, FFJ0, THJ5 and FFJ4, flat at the joint limits](images/how-it-works/06-mapping-curves.svg)

When a target hits a limit, moving the hand further changes nothing, and the line goes **flat**.
Self-calibration watches for this ("anti-windup"), so it doesn't keep pushing a gain against a wall.

## 7. Physics: a target angle becomes torque, motion and touch

Each motor is a **position servo**: a spring that pulls the joint toward its target. The servo's strength is capped,
so a finger pressing on the ball stalls instead of passing through it. MuJoCo integrates the equations below 16 times
per camera frame.

```
τ = clip( kp · (u − q), ±F )        kp = 0.4–1.5 for fingers and thumb, 8–10 for the wrist · F = 1 N·m on most finger joints
I·q̈ = τ − 0.05·q̇ − friction + contact forces      dt = 2 ms · 16 steps ≈ one 33 ms camera frame
u_frame = 0.1·u_previous + 0.9·u_new            (EMA smoothing between camera frames)
```

![Servo, joint, contact and touch sensor, and the 16 physics steps in one camera frame](images/how-it-works/07-physics.svg)

A **touch sensor** is an invisible ellipsoid (a "site") on a fingertip, finger pad or the palm. It reports the
sum of the normal contact forces inside its volume, in newtons. There are 13: 5 tips, 5 pads and 3 palm zones.
The ball hangs on a thread from two hinges, so it swings like a pendulum when touched.

## 8. Where self-calibration plugs in

Calibration doesn't change the physics or the map. It inserts one correction per signal, **s′ = g·s + b**, just
before step 6. A spring–damper controller tunes g and b from the pose loss. See
[SELF_CALIBRATION.md](SELF_CALIBRATION.md).

The diagrams are exported from the published page. To change one, edit
`projects/shadow-hand/how-it-works.html` in the site repo and export the diagrams again with
`python3 scripts/export_how_it_works_svgs.py --site <site repo>`.
