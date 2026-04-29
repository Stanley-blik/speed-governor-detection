from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import List, Tuple


DEFAULT_NORMAL_SPEED_LIMIT = 80.0
DEFAULT_TAMPERED_SPEED_RANGE = (100.0, 130.0)
DEFAULT_DURATION_RANGE_SECONDS = (180, 1200)
DEFAULT_NOISE_SIGMA = 2.5


@dataclass(slots=True)
class RidingProfile:
    speed_limit: float
    ride_duration_seconds: int
    is_tampered: bool
    cruise_speed: float = 0.0
    idle_phases: List[Tuple[int, int]] = field(default_factory=list)
