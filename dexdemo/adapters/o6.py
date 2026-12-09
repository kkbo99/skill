"""Read-only LinkerHand O6 CAN SDK 3.1.1 telemetry. Never opens a device."""
from dataclasses import dataclass
from time import monotonic
from types import MappingProxyType
from typing import Mapping

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "little")


@dataclass(frozen=True)
class O6Feedback:
    started_at: float
    received_at: float
    channels: tuple[int, ...]
    radians: tuple[float, ...]
    tactile: Mapping[str, tuple[tuple[int, ...], ...]]
    # SDK getters expose cached buffers without a device timestamp or sequence.
    device_stamp: None = None


def _bytes(value, shape):
    a = np.array(value, dtype=object, copy=True)
    if a.shape != shape or any(type(v) is bool or not isinstance(v, (int, np.integer))
                               or not 0 <= v <= 255 for v in a.flat):
        raise ValueError(f"missing or invalid O6 byte buffer, expected {shape}")
    return np.asarray(a, dtype=np.uint8).tolist()


class O6SDKAdapter:
    """Inject an already initialized right O6 API. Reads never establish freshness."""

    def __init__(self, api):
        if api.hand_type != "right" or api.hand_joint.upper() != "O6":
            raise ValueError("right LinkerHand O6 required")
        self._state = api.get_state
        self._convert = api.range_to_arc_right
        self._sensors = {finger: getattr(api, f"get_{finger}_matrix_touch") for finger in FINGERS}

    def read(self):
        started = monotonic()
        channels = tuple(_bytes(self._state(), (6,)))
        radians = np.asarray(self._convert(list(channels), "O6"), dtype=float)
        if radians.shape != (6,) or not np.isfinite(radians).all():
            raise ValueError("invalid O6 angle conversion")
        tactile = {key: tuple(map(tuple, _bytes(getter(), (10, 4))))
                   for key, getter in self._sensors.items()}
        return O6Feedback(started, monotonic(), channels, tuple(radians.tolist()), MappingProxyType(tactile))
