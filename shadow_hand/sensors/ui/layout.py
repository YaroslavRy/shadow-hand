"""Geometry for the native diagnostics UI, in logical pixels."""

from __future__ import annotations

from dataclasses import dataclass

Rect = tuple[int, int, int, int]  # x, y, width, height


@dataclass(frozen=True)
class DiagnosticsLayout:
    width: int = 980
    height: int = 640
    margin: int = 20
    gap: int = 14
    header_height: int = 40
    tile_height: int = 78
    right_column_width: int = 300
    trace_height: int = 214
    fingers_width: int = 372
    # Values at or above these fill a bar completely.
    finger_full_scale: float = 0.6
    channel_full_scale: float = 0.35
    # History window shown on the trace, for the x-axis label.
    trace_seconds: float = 24.0

    @property
    def body_top(self) -> int:
        return self.margin + self.header_height

    @property
    def left_width(self) -> int:
        return self.width - 2 * self.margin - self.gap - self.right_column_width

    def tiles(self, count: int = 4) -> list[Rect]:
        w = (self.left_width - (count - 1) * self.gap) // count
        y = self.body_top
        return [
            (self.margin + i * (w + self.gap), y, w, self.tile_height) for i in range(count)
        ]

    @property
    def trace(self) -> Rect:
        y = self.body_top + self.tile_height + self.gap
        return (self.margin, y, self.left_width, self.trace_height)

    @property
    def _bottom_row_y(self) -> int:
        tx, ty, tw, th = self.trace
        return ty + th + self.gap

    @property
    def fingers(self) -> Rect:
        y = self._bottom_row_y
        return (self.margin, y, self.fingers_width, self.height - self.margin - y)

    @property
    def tactile_map(self) -> Rect:
        y = self._bottom_row_y
        x = self.margin + self.fingers_width + self.gap
        return (x, y, self.margin + self.left_width - x, self.height - self.margin - y)

    @property
    def channels(self) -> Rect:
        x = self.width - self.margin - self.right_column_width
        y = self.body_top
        return (x, y, self.right_column_width, self.height - self.margin - y)


DEFAULT_DIAGNOSTICS_LAYOUT = DiagnosticsLayout()
