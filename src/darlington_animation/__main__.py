"""Print HDF5 checks and samples for comparison with the MATLAB report."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .data import AnimationData, AnimationDataError, GameData, load_animation


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read, check and inspect a Darlington animation HDF5 export."
    )
    parser.add_argument("export", type=Path, help="Path to the MATLAB HDF5 export.")
    parser.add_argument(
        "--frame",
        type=int,
        action="append",
        metavar="N",
        help="One-based frame number, matching MATLAB indexing. Repeat to select several.",
    )
    parser.add_argument(
        "--map-cell",
        type=int,
        nargs=2,
        metavar=("ROW", "COLUMN"),
        help="One-based row and column of a drafting map cell. Defaults to the centre.",
    )
    args = parser.parse_args()

    try:
        data = load_animation(args.export)
    except (AnimationDataError, OSError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")

    frame_count = len(data.time_seconds)
    frames = _default_frames(data) if args.frame is None else args.frame
    if any(not 1 <= frame <= frame_count for frame in frames):
        parser.error(f"--frame must be between 1 and {frame_count}")

    cd_map = data.drafting_map
    rows, columns = cd_map.delta_cd.shape
    row, column = args.map_cell or ((rows + 1) // 2, (columns + 1) // 2)
    if not (1 <= row <= rows and 1 <= column <= columns):
        parser.error(f"--map-cell must be inside the {rows} x {columns} grid")

    print(f"Read {args.export}")
    print(
        f"{frame_count} frames at {data.frames_per_second:g} Hz, "
        f"last sample {data.time_seconds[-1]:.6f} s, "
        f"{np.unique(data.move_number).size} of {data.number_of_moves} moves represented"
    )
    print(f"Road mesh: {len(data.track.vertices_m)} vertices, {len(data.track.faces)} quads")
    print(f"Drafting map: {rows} rows (y), {columns} columns (x)")
    print(
        f"MATLAB map cell ({row}, {column}): x={cd_map.x[column - 1]:.8g}, "
        f"y={cd_map.y[row - 1]:.8g}, delta_cd={cd_map.delta_cd[row - 1, column - 1]:.8g}"
    )
    print(f"Drafting overtake: {_event_label(data.drafting)}")
    if data.no_drafting is not None:
        print(f"No-drafting overtake: {_event_label(data.no_drafting)}")

    for frame in frames:
        i = frame - 1
        print(
            f"\nFrame {frame}: t={data.time_seconds[i]:.6f} s, "
            f"source t={data.source_time_seconds[i]:.6f} s, move {data.move_number[i]}"
        )
        _print_game("Drafting", data.drafting, i)
        if data.no_drafting is not None:
            _print_game("No drafting", data.no_drafting, i)
    return 0


def _default_frames(data: AnimationData) -> list[int]:
    frames = {1, len(data.time_seconds)}
    event = data.drafting.overtake_time_seconds
    if event is not None:
        frames.add(int(np.searchsorted(data.time_seconds, event)) + 1)
    return sorted(frames)


def _event_label(game: GameData) -> str:
    event = game.overtake_time_seconds
    return "none" if event is None else f"{event:.6f} s"


def _print_game(label: str, game: GameData, i: int) -> None:
    for role, car, relative in (
        ("Leader", game.leader, game.leader_relative_xy),
        ("Follower", game.follower, game.follower_relative_xy),
    ):
        c = car.channels
        print(
            f"  {label} {role}: s={c['s_m'][i]:.6f} m, n={c['n_m'][i]:.6f} m, "
            f"steer={c['steering_angle_deg'][i]:.6f} deg, "
            f"output={c['output_power_kw'][i]:.3f} kW, brake={c['braking_power_kw'][i]:.3f} kW"
        )
        print(
            f"    Blender xyz={_format_vector(car.position_m[i])}, "
            f"forward={_format_vector(car.basis[i, :, 0])}, up={_format_vector(car.basis[i, :, 2])}"
        )
        print(f"    Drafting map xy={_format_vector(relative[i])}")


def _format_vector(values: np.ndarray) -> str:
    return "(" + ", ".join(f"{value:.6f}" for value in values) + ")"


if __name__ == "__main__":
    raise SystemExit(main())
