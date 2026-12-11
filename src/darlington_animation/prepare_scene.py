"""Prepare a static scene or a complete replay using the HDF5 loader."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import AnimationData, CarData, load_animation

WHEEL_RADIUS_M = 0.33


def scene_snapshot(data: AnimationData, frame: int) -> dict:
    """Select a one-based frame and serialise its Blender-space geometry."""
    if not 1 <= frame <= len(data.time_seconds):
        raise ValueError(f"Frame must be between 1 and {len(data.time_seconds)}.")
    i = frame - 1
    track = data.track
    return {
        "schema": "darlington_scene_snapshot_v1",
        "frame": frame,
        "time_seconds": float(data.time_seconds[i]),
        "move_number": int(data.move_number[i]),
        "track": {
            "vertices_m": track.vertices_m.tolist(),
            "faces": track.faces.tolist(),
            "inner_edge_m": track.inner_edge_m.tolist(),
            "outer_edge_m": track.outer_edge_m.tolist(),
        },
        "cars": {
            role: {
                "position_m": car.position_m[i].tolist(),
                "basis": car.basis[i].tolist(),
            }
            for role, car in (
                ("leader", data.drafting.leader),
                ("follower", data.drafting.follower),
            )
        },
    }


def _car_animation(car: CarData) -> dict:
    distances = np.linalg.norm(np.diff(car.position_m, axis=0), axis=1)
    # This visual wheel rotation uses the distance travelled and wheel radius.
    roll = np.concatenate(([0.0], np.cumsum(distances) / WHEEL_RADIUS_M))
    return {
        "position_m": car.position_m.tolist(),
        "basis": car.basis.tolist(),
        "steering_angle_rad": car.channels["steering_angle_rad"].tolist(),
        "wheel_roll_rad": roll.tolist(),
    }


def scene_replay(data: AnimationData, frame: int) -> dict:
    """Add every frame of the drafting and available no-drafting runs."""
    snapshot = scene_snapshot(data, frame)
    cars = {
        "leader": _car_animation(data.drafting.leader),
        "follower": _car_animation(data.drafting.follower),
    }
    events = {"Drafting overtake": data.drafting.overtake_time_seconds}
    if data.no_drafting is not None:
        cars["ghost_leader"] = _car_animation(data.no_drafting.leader)
        cars["ghost_follower"] = _car_animation(data.no_drafting.follower)
        events["No-drafting overtake"] = data.no_drafting.overtake_time_seconds
    snapshot["animation"] = {
        "frames_per_second": data.frames_per_second,
        "time_seconds": data.time_seconds.tolist(),
        "cars": cars,
        "events": events,
    }
    return snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a static Blender scene or replay.")
    parser.add_argument("export", type=Path, help="Path to the MATLAB HDF5 export.")
    parser.add_argument("--frame", type=int, default=1, help="One-based opening sample number.")
    parser.add_argument("--animate", action="store_true", help="Include the full replay timeline.")
    parser.add_argument("--output", type=Path, required=True, help="Output scene JSON.")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".json":
        parser.error("--output must name a .json file")

    try:
        data = load_animation(args.export)
        snapshot = scene_replay(data, args.frame) if args.animate else scene_snapshot(data, args.frame)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as stream:
            json.dump(snapshot, stream, separators=(",", ":"), allow_nan=False)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")

    if args.animate:
        print(f"Saved {len(data.time_seconds)} replay frames to {args.output}")
    else:
        print(f"Saved snapshot of frame {args.frame} to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
