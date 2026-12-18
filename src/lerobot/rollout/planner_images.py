"""Choose the RGB frames a planner request is allowed to see."""
from __future__ import annotations

import numpy as np


def select_planner_images(obs: dict, camera_keys: list[str] | None) -> list[tuple[str, np.ndarray]]:
    """RGB images for one planner observation, in ``camera_keys`` order.

    ``camera_keys is None`` keeps every HxWx3 array already in ``obs``, in dict order.
    A configured key that is missing is an error. Other keys, including the wrist camera, are omitted.
    """
    if camera_keys is None:
        items = list(obs.items())
    else:
        missing = [key for key in camera_keys if key not in obs]
        if missing:
            raise KeyError(f"planner observation is missing {missing}")
        items = [(key, obs[key]) for key in camera_keys]
    selected = []
    for key, value in items:
        array = np.asarray(value)
        if array.ndim == 3 and array.shape[-1] == 3:
            selected.append((key, array))
    return selected
