import mujoco
import pytest
from test_calibration import _hand

from shadow_hand.media import render
from shadow_hand.settings import SCENE_PATH


def _offscreen_gl() -> bool:
    try:
        mujoco.Renderer(mujoco.MjModel.from_xml_path(str(SCENE_PATH)), 32, 32).close()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _offscreen_gl(), reason="no offscreen OpenGL context")
def test_media_renders_video_gif_and_stills(tmp_path):
    frames = [_hand(curl=i / 10) for i in range(10)] * 3
    render(frames, tmp_path, None, "spring", (0.0, 1.0))
    for name in ("shadow-hand-demo.mp4", "shadow-hand-demo.gif", "still-composite.png",
                 "still-tactile-panel.png", "still-robot.png", "still-calibration-panel.png"):
        assert (tmp_path / name).stat().st_size > 0, name
