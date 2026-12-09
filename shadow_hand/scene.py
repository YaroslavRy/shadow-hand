"""Runtime switches for the scene around the hand."""

from __future__ import annotations

import numpy as np


class Props:
    """The tactile ball and its thread: on or off while the sim runs.

    Off removes them from contact and hides them; the bodies keep simulating,
    invisibly, so switching back on needs no model reload.
    """

    def __init__(self, model) -> None:
        self.model = model
        hand = {i for i in range(model.nbody) if model.body(i).name.startswith("rh_")}
        self.geoms = [
            g for g in range(model.ngeom)
            if model.geom_bodyid[g] != 0 and model.geom_bodyid[g] not in hand
        ]
        self._contype = model.geom_contype[self.geoms].copy()
        self._conaffinity = model.geom_conaffinity[self.geoms].copy()
        self._alpha = model.geom_rgba[self.geoms, 3].copy()
        self.enabled = True

    def set_enabled(self, enabled: bool) -> None:
        m, g = self.model, self.geoms
        m.geom_contype[g] = self._contype if enabled else 0
        m.geom_conaffinity[g] = self._conaffinity if enabled else 0
        m.geom_rgba[g, 3] = self._alpha if enabled else np.zeros_like(self._alpha)
        self.enabled = enabled

    def toggle(self) -> bool:
        self.set_enabled(not self.enabled)
        return self.enabled
