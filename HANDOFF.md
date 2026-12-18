# Handoff — shadow-hand

Updated 2026-12-18.

## Now
- Running: local preview server `python3 -m http.server 8765` in `~/Documents/Projects/MyGithubIO/site-shadow-hand` (stop: `pkill -f "http.server 8765"`).
- **Live (2026-12-18):** the user's YouTube video https://youtu.be/Va3_z57CZOg opens the site project page .
- **Pushed 2026-12-18:** site `8f6fe11` (icons + sticky ToC on both pages, live); repo `80a7740` (README YouTube thumbnail, PR #6).
- **Committed locally, NOT pushed (2026-12-18):** interactive curl figure (section 03: MCP/PIP/DIP sliders, presets straight/half/fist/hook, live arithmetic, curl-vs-bend curve, robot finger J3/J0). Site `4e0e985` on `shadow-hand-project`; repo `2055eec` (re-exported `03-curl.svg`, doc alt text). Preview: http://localhost:8765/projects/shadow-hand/how-it-works.html#s3
- Done earlier: the **how-it-works explainer**:
  - Site page `projects/shadow-hand/how-it-works.html`, linked from the project page.
  - Repo doc `docs/HOW_IT_WORKS.md`, with 8 SVGs in `docs/images/how-it-works/`, exported by `scripts/export_how_it_works_svgs.py`.
  - Pushed 2026-12-18: repo `41bfaf4` → PR #6; site `86d3330` → site `main` (live).

```
camera → MediaPipe 21 pts → 13 signals → clip(g·s+b) → EMA → MuJoCo 20 servos / 24 joints → 13 touch sensors
                                ↑ self-calibration: s' = g·s + b (spring–damper on pose loss)
```

## Next
1. On the user's yes: in `../MyGithubIO/site-shadow-hand`, `git fetch origin` (merge `origin/main` if it moved), then `git push origin shadow-hand-project && git push origin HEAD:main`; check the page after about 1 min; stop the preview server.
2. After the user's live test of `uv run mjpython -m shadow_hand.main --self-calibrate`, and their go-ahead, merge PR #6. Merging auto-deploys the README and demo GIF to the HF Space.
3. Optional ideas the user hasn't chosen:
   - Joint-axis arrows on the skeleton diagram.
   - A live servo step-response plot in section 07.
   - Showing both curl measures.
   - A note on thumb jitter (THJ5 gain ×4).
4. Deferred calibration work:
   - Contact-gated learning.
   - MediaPipe world landmarks for depth.
   - `--hand left` mirrored mode.
   - MediaPipe-on-robot adapter.
   - PDE smoothing.
   - A small learned optimizer.

## Waiting for the user
- **Push approval** for the interactive curl figure: site `main` and PR #6 (asked 2026-12-18).
- More interactive figures? (spread, thumb, servo step response): offered, not chosen.
- **Unpause the HF Space.** It is still PAUSED as of 2026-12-18, and only the owner can unpause it.
- **Live camera test of self-calibration**, then a merge decision for PR #6.
- **Site cards:** Light & Form looks like a duplicate of FLAME Head (both show a head; Light & Form has only a gradient preview). The user should choose between a real thumbnail and merging the two cards.
- **LinkedIn:** the user posts it. The draft text is in `build/media/linkedin-post.md` (gitignored, next to the MP4). Attach the MP4 and, ideally, their own 10–15 s screen recording of the live app.
- **Old merged branches** (`chore/*`, `ci/*`, `feat/dashboard-redesign`): delete or keep? Not decided.

## Results
| what | value |
|---|---|
| Calibration replay, 5 passes, ball off | pose loss 0.0348 → 0.0292 (**−16%** vs uncalibrated twin); parameters within ±20% |
| Calibration, single pass with ball on (demo video) | about −7% vs twin (0.0459 vs 0.0557, 1419 frames, 153 updates) |
| Recording `data/hand_log.csv` | 1420 frames at 30 fps (47 s); ball contact in 741 frames, up to 5/13 sensors |
| Demo MP4 | H.264, 1920×1080, 30 fps, 47 s, 5.2 MB: `build/media/shadow-hand-demo.mp4` (gitignored; rebuild with `uv run python -m shadow_hand.media`, about 4 min) |
| Demo GIF | `docs/images/demo.gif`, 960×540, 8 s, 4.8 MB |
| Tests | 38 pass locally; CI green on PR #6 (lint, py3.10–3.12) |

## Decisions
- Right hand only for now; a mirrored left-hand mode comes later.
- The ball is off by default while calibrating and toggled with **B**.
- The controller is a spring–damper (default) or proportional. MediaPipe-on-robot is kept only as a future optional adapter.
- Media: replay only, captioned "Recorded hand session replayed in MuJoCo". Never present it as live.
- Explainer: both a site page and a repo doc, linked from the project page (2026-12-18).
- Site work goes through a separate worktree, `../MyGithubIO/site-shadow-hand`. The user's main site checkout is not touched.
- Push, merge or publish only on an explicit yes in the current session. The user wants to preview site changes before they reach `main`.

## Live links
- Repo: https://github.com/YaroslavRy/shadow-hand. PR #6, "Add a self-calibration loop with a live panel", is open and CLEAN.
- HF Space: https://huggingface.co/spaces/ErickCrick/ShadowHandTeleop (PAUSED; last deploy was Space commit `6fdd58b`, main after PR #5).
- Site project page (live): https://yaroslavry.github.io/projects/shadow-hand/ .
- Live prototype video (YouTube): https://youtu.be/Va3_z57CZOg
- Explainer (live; site `main` = `8f6fe11`): https://yaroslavry.github.io/projects/shadow-hand/how-it-works.html
