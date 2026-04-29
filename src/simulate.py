from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path
import random
from typing import Dict, List, Tuple


DEFAULT_NORMAL_SPEED_LIMIT = 80.0
DEFAULT_TAMPERED_SPEED_RANGE = (100.0, 130.0)
DEFAULT_DURATION_RANGE_SECONDS = (180, 1200)
DEFAULT_NOISE_SIGMA = 2.5
RAW_FIELDNAMES = [
    "ride_id",
    "timestamp",
    "speed_kmh",
    "acceleration_ms2",
    "is_tampered",
]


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


def _is_idle_second(profile: RidingProfile, second: int) -> bool:
    return any(start <= second < end for start, end in profile.idle_phases)


def _target_speed(profile: RidingProfile, second: int, rng: random.Random) -> float:
    if _is_idle_second(profile, second):
        return 0.0

    traffic_drag = rng.uniform(0.7, 1.0)
    return min(profile.speed_limit, profile.cruise_speed * traffic_drag)


def build_event_schedule(profile: RidingProfile, rng: random.Random) -> Dict[int, str]:
    event_schedule: Dict[int, str] = {}
    for start, end in profile.idle_phases:
        event_schedule[start] = "stop"
        if end < profile.ride_duration_seconds:
            event_schedule[end] = "start"

    braking_events = rng.randint(2, max(2, profile.ride_duration_seconds // 180))
    pothole_events = rng.randint(1, max(1, profile.ride_duration_seconds // 300))
    for _ in range(braking_events):
        event_schedule[rng.randint(5, profile.ride_duration_seconds - 1)] = "sharp_brake"
    for _ in range(pothole_events):
        event_schedule[rng.randint(5, profile.ride_duration_seconds - 1)] = "pothole_response"

    return event_schedule


def simulate_ride(profile: RidingProfile, rng: random.Random) -> List[Dict[str, float | bool]]:
    rows: List[Dict[str, float | bool]] = []
    current_speed = 0.0
    previous_speed_ms = 0.0
    event_schedule = build_event_schedule(profile, rng)

    for second in range(profile.ride_duration_seconds):
        desired_speed = _target_speed(profile, second, rng)
        event = event_schedule.get(second)
        if event == "sharp_brake":
            desired_speed = max(0.0, desired_speed - rng.uniform(18.0, 32.0))
        elif event == "pothole_response":
            desired_speed = max(0.0, desired_speed - rng.uniform(5.0, 12.0))
        elif event == "start":
            desired_speed = max(desired_speed, rng.uniform(8.0, 18.0))
        delta = desired_speed - current_speed
        current_speed += max(min(delta, 6.0), -10.0)
        current_speed = max(0.0, min(current_speed, profile.speed_limit))
        observed_speed = max(0.0, min(rng.gauss(current_speed, DEFAULT_NOISE_SIGMA), profile.speed_limit))
        speed_ms = observed_speed / 3.6
        acceleration_ms2 = speed_ms - previous_speed_ms
        previous_speed_ms = speed_ms
        rows.append(
            {
                "timestamp": float(second),
                "speed_kmh": round(observed_speed, 3),
                "acceleration_ms2": round(acceleration_ms2, 3),
                "is_tampered": profile.is_tampered,
            }
        )

    return rows


def generate_batch(
    n_rides: int = 500,
    tamper_ratio: float = 0.3,
    seed: int = 42,
) -> List[Dict[str, float | bool]]:
    rng = random.Random(seed)
    dataset: List[Dict[str, float | bool]] = []
    tampered_rides = round(n_rides * tamper_ratio)

    for ride_index in range(n_rides):
        if ride_index < tampered_rides:
            profile = build_tampered_profile(rng)
        else:
            profile = build_normal_profile(rng)
        profile = assign_idle_phases(profile, rng)
        ride_rows = simulate_ride(profile, rng)
        ride_id = f"ride_{ride_index + 1:04d}"
        for row in ride_rows:
            row["ride_id"] = ride_id
        dataset.extend(ride_rows)

    return dataset


def export_dataset(rows: List[Dict[str, float | bool]], output_path: str) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RAW_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic SpeedSentinel ride telemetry.")
    parser.add_argument("--n_rides", type=int, default=500, help="Number of ride sessions to generate.")
    parser.add_argument(
        "--tamper_ratio",
        type=float,
        default=0.3,
        help="Fraction of rides that should be simulated as tampered.",
    )
    parser.add_argument(
        "--output",
        default="data/simulated/rides_raw.csv",
        help="CSV path for generated telemetry output.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = generate_batch(n_rides=args.n_rides, tamper_ratio=args.tamper_ratio, seed=args.seed)
    output = export_dataset(rows, args.output)
    print(f"Generated {len(rows)} telemetry rows at {output}")


if __name__ == "__main__":
    main()
