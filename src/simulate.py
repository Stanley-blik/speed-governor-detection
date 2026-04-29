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


def build_normal_profile(rng: random.Random, duration_seconds: int | None = None) -> RidingProfile:
    ride_duration_seconds = duration_seconds or rng.randint(*DEFAULT_DURATION_RANGE_SECONDS)
    cruise_speed = rng.uniform(45.0, 72.0)
    return RidingProfile(
        speed_limit=DEFAULT_NORMAL_SPEED_LIMIT,
        ride_duration_seconds=ride_duration_seconds,
        is_tampered=False,
        cruise_speed=min(cruise_speed, DEFAULT_NORMAL_SPEED_LIMIT),
    )


def build_tampered_profile(rng: random.Random, duration_seconds: int | None = None) -> RidingProfile:
    ride_duration_seconds = duration_seconds or rng.randint(*DEFAULT_DURATION_RANGE_SECONDS)
    tampered_limit = rng.uniform(*DEFAULT_TAMPERED_SPEED_RANGE)
    cruise_speed = rng.uniform(70.0, tampered_limit - 5.0)
    return RidingProfile(
        speed_limit=tampered_limit,
        ride_duration_seconds=ride_duration_seconds,
        is_tampered=True,
        cruise_speed=cruise_speed,
    )


def assign_idle_phases(profile: RidingProfile, rng: random.Random) -> RidingProfile:
    max_idle_phases = max(1, profile.ride_duration_seconds // 240)
    idle_phases: List[Tuple[int, int]] = []
    for _ in range(rng.randint(1, max_idle_phases)):
        idle_duration = rng.randint(10, 60)
        start = rng.randint(0, max(0, profile.ride_duration_seconds - idle_duration - 1))
        end = start + idle_duration
        idle_phases.append((start, end))

    profile.idle_phases = sorted(idle_phases)
    return profile
