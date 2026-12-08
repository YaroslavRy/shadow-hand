"""Detect the display's backing scale (1 on standard screens, 2 on Retina).

The panel is drawn at 2x either way. On a 2x display it is shown as-is in a
window sized in points, so every pixel maps to a physical pixel; on a 1x display
it is downsampled, which doubles as anti-aliasing.

Override with SHADOW_HAND_UI_SCALE=1 or 2.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys


def display_scale() -> int:
    override = os.environ.get("SHADOW_HAND_UI_SCALE", "").strip()
    if override in {"1", "2"}:
        return int(override)
    if sys.platform == "darwin":
        return _macos_main_display_scale()
    return 1


def _macos_main_display_scale() -> int:
    try:
        cg = ctypes.CDLL(ctypes.util.find_library("CoreGraphics"))
        cg.CGMainDisplayID.restype = ctypes.c_uint32
        cg.CGDisplayCopyDisplayMode.restype = ctypes.c_void_p
        cg.CGDisplayCopyDisplayMode.argtypes = [ctypes.c_uint32]
        for name in ("CGDisplayModeGetPixelWidth", "CGDisplayModeGetWidth"):
            getattr(cg, name).restype = ctypes.c_size_t
            getattr(cg, name).argtypes = [ctypes.c_void_p]
        cg.CGDisplayModeRelease.argtypes = [ctypes.c_void_p]
        mode = cg.CGDisplayCopyDisplayMode(cg.CGMainDisplayID())
        if not mode:
            return 1
        try:
            pixels = cg.CGDisplayModeGetPixelWidth(mode)
            points = cg.CGDisplayModeGetWidth(mode)
        finally:
            cg.CGDisplayModeRelease(mode)
        return 2 if points and pixels >= 2 * points else 1
    except (OSError, AttributeError, TypeError):
        return 1
