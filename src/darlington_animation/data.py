"""Reader for the MATLAB Darlington animation HDF5 schema, version 1.0."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_SAE_TO_BLENDER = np.array([1.0, -1.0, -1.0])
_CAR_CHANNELS = (
    "s_m",
    "n_m",
    "xi_rad",
    "chi_rad",
    "longitudinal_speed_mps",
    "lateral_speed_mps",
    "speed_mps",
    "yaw_rate_radps",
    "steering_angle_rad",
    "steering_angle_deg",
    "output_power_kw",
    "braking_power_kw",
    "rear_axle_power_kw",
)


class AnimationDataError(ValueError):
    """The file does not match the supported animation data contract."""


@dataclass(frozen=True)
class CarData:
    # Pose columns are Blender-space vectors. Each basis maps local to world.
    position_m: FloatArray
    basis: FloatArray
    channels: dict[str, FloatArray]
    power_limit_kw: float


@dataclass(frozen=True)
class GameData:
    leader: CarData
    follower: CarData
    leader_relative_xy: FloatArray
    follower_relative_xy: FloatArray
    overtake_time_seconds: float | None


@dataclass(frozen=True)
class TrackData:
    vertices_m: FloatArray
    faces: IntArray
    centreline_m: FloatArray
    inner_edge_m: FloatArray
    outer_edge_m: FloatArray
    s_m: FloatArray
    width_m: FloatArray
    longitudinal_samples: int
    lateral_samples: int


@dataclass(frozen=True)
class DraftingMap:
    x: FloatArray
    y: FloatArray
    # delta_cd[i, j] is the coefficient at x[j], y[i].
    delta_cd: FloatArray


@dataclass(frozen=True)
class AnimationData:
    time_seconds: FloatArray
    source_time_seconds: FloatArray
    move_number: IntArray
    frames_per_second: float
    move_interval_seconds: float
    number_of_moves: int
    track: TrackData
    drafting_map: DraftingMap
    drafting: GameData
    no_drafting: GameData | None


def load_animation(path: str | Path) -> AnimationData:
    """Load the exported data into NumPy arrays with Blender-ready poses."""
    try:
        with h5py.File(Path(path).expanduser(), "r") as source:
            return _load(source)
    except KeyError as exc:
        raise AnimationDataError(f"Missing HDF5 entry in {path}: {exc}") from exc


def to_blender_xyz(values: FloatArray) -> FloatArray:
    """Convert SAE (x, y, z) to Blender (x, -y, -z). This is its own inverse."""
    return values * _SAE_TO_BLENDER


def _load(source: h5py.File) -> AnimationData:
    schema = _attribute_text(source, "schema_name")
    version = _attribute_text(source, "schema_version")
    _require(
        (schema, version) == ("darlington_stackelberg_animation", "1.0"),
        f"Unsupported animation schema {schema!r} version {version!r}.",
    )

    fps = float(_scalar(source.attrs["frames_per_second"]))
    interval = float(_scalar(source.attrs["move_interval_seconds"]))
    moves = _positive_integer(source.attrs["number_of_moves"], "number_of_moves")
    has_no_drafting = _scalar(source.attrs["has_no_drafting"])
    _require(has_no_drafting in (0, 1), "Invalid has_no_drafting flag.")
    _require(np.isfinite(fps) and fps > 0, "Frame rate must be positive.")
    _require(np.isfinite(interval) and interval > 0, "Move interval must be positive.")

    time = _vector(source, "time_seconds")
    count = len(time)
    _require(
        count >= 2 and abs(time[0]) <= 1e-12 and np.all(np.diff(time) > 0)
        and np.allclose(np.diff(time), 1.0 / fps, rtol=0, atol=1e-12),
        "Animation time must start at zero and advance at the declared frame rate.",
    )
    source_time = _vector(source, "source_time_seconds", count)
    _require(
        np.allclose(source_time - source_time[0], time, rtol=0, atol=1e-10),
        "Source and animation clocks must differ only by a constant offset.",
    )
    move_number = _vector(source, "move_number", count)
    _require(
        np.all(move_number == np.floor(move_number))
        and np.all((1 <= move_number) & (move_number <= moves))
        and np.all(np.diff(move_number) >= 0),
        "Move numbers must be increasing or repeated integers in the declared range.",
    )
    return AnimationData(
        time_seconds=time,
        source_time_seconds=source_time,
        move_number=move_number.astype(np.int64),
        frames_per_second=fps,
        move_interval_seconds=interval,
        number_of_moves=moves,
        track=_read_track(source["track"]),
        drafting_map=_read_map(source["drafting_map"]),
        drafting=_read_game(source, "drafting", time),
        no_drafting=_read_game(source, "no_drafting", time) if has_no_drafting else None,
    )


def _read_track(group: h5py.Group) -> TrackData:
    ns = _positive_integer(group["longitudinal_samples"][()], "track/longitudinal_samples")
    nn = _positive_integer(group["lateral_samples"][()], "track/lateral_samples")
    _require(ns >= 2 and nn >= 2, "The road mesh requires at least two samples in each direction.")
    vertices = _position(group, "vertex", ns * nn)
    face_count = (ns - 1) * (nn - 1)
    face_ids = np.column_stack(
        [_vector(group, f"face_v{i}", face_count) for i in range(4)]
    )
    _require(
        np.all(face_ids == np.floor(face_ids))
        and np.all((0 <= face_ids) & (face_ids < len(vertices))),
        "Track faces must reference valid zero-based vertex indices.",
    )
    # The exported winding points down in SAE. Reverse it for the road top.
    faces = face_ids[:, [0, 3, 2, 1]].astype(np.int64)
    corners = vertices[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 3] - corners[:, 0])
    _require(np.all(normals[:, 2] > 0), "Road faces must have upward-facing normals.")

    s = _vector(group, "s_m", ns)
    width = _vector(group, "width_m", ns)
    _require(np.all(np.diff(s) > 0) and np.all(width > 0), "Invalid road station or width.")
    return TrackData(
        vertices_m=vertices,
        faces=faces,
        centreline_m=_position(group, "centreline", ns),
        inner_edge_m=_position(group, "inner", ns),
        outer_edge_m=_position(group, "outer", ns),
        s_m=s,
        width_m=width,
        longitudinal_samples=ns,
        lateral_samples=nn,
    )


def _read_map(group: h5py.Group) -> DraftingMap:
    rows = _positive_integer(group["rows"][()], "drafting_map/rows")
    columns = _positive_integer(group["columns"][()], "drafting_map/columns")
    x = _vector(group, "x_axis", columns)
    y = _vector(group, "y_axis", rows)
    _require(
        _attribute_text(group, "flatten_order") == "MATLAB column-major",
        "Unsupported drafting map flatten order.",
    )
    for axis in (x, y):
        step = np.diff(axis)
        _require(
            len(axis) >= 2 and (np.all(step > 0) or np.all(step < 0)),
            "Drafting map axes must be strictly monotonic.",
        )
    delta_cd = _vector(group, "delta_cd_flat", rows * columns).reshape(
        (rows, columns), order="F"
    )
    return DraftingMap(x=x, y=y, delta_cd=delta_cd)


def _read_game(source: h5py.File, name: str, time: FloatArray) -> GameData:
    group = source["games"][name]
    leader = _read_car(group["leader"], len(time))
    follower = _read_car(group["follower"], len(time))
    relative = group["relative"]
    leader_xy = _components(relative, ("leader_x", "leader_y"), len(time))
    follower_xy = _components(relative, ("follower_x", "follower_y"), len(time))
    _require(
        np.allclose(leader_xy, -follower_xy, rtol=0, atol=1e-10),
        f"{name}: the relative map coordinates must be mirrored across the origin.",
    )

    # The MATLAB plotting convention uses follower minus leader on both axes.
    gap = follower.channels["s_m"] - leader.channels["s_m"]
    lateral = follower.channels["n_m"] - leader.channels["n_m"]
    for offset, relative_axis in zip((gap, lateral), follower_xy.T):
        _require(
            np.allclose(offset, 0, atol=1e-10)
            if np.allclose(relative_axis, 0, atol=1e-10)
            else _matches_positive_scale(offset, relative_axis),
            f"{name}: relative coordinates do not match the exported car positions.",
        )

    event = float(_scalar(source["events"][f"{name}_overtake_time_seconds"][()]))
    crossings = np.flatnonzero((gap[:-1] < 0) & (gap[1:] >= 0))
    if crossings.size:
        i = int(crossings[0])
        expected = float(np.interp(0, gap[i:i + 2], time[i:i + 2]))
        _require(
            np.isclose(event, expected, rtol=0, atol=1e-9),
            f"{name}: the overtake event must match the first centreline crossing.",
        )
    else:
        _require(np.isnan(event), f"{name}: an overtake is recorded without a crossing.")
    return GameData(leader, follower, leader_xy, follower_xy, None if np.isnan(event) else event)


def _matches_positive_scale(offset: FloatArray, relative_axis: FloatArray) -> bool:
    index = int(np.argmax(np.abs(relative_axis)))
    scale = offset[index] / relative_axis[index]
    return bool(scale > 0 and np.allclose(offset, scale * relative_axis, rtol=0, atol=1e-9))


def _read_car(group: h5py.Group, count: int) -> CarData:
    position = _position(group, "position", count)
    forward = to_blender_xyz(_components(group, ("forward_x", "forward_y", "forward_z"), count))
    up = to_blender_xyz(_components(group, ("up_x", "up_y", "up_z"), count))
    left = np.cross(up, forward)
    basis = np.stack((forward, left, up), axis=-1)
    _require(
        np.allclose(basis.transpose(0, 2, 1) @ basis, np.eye(3), rtol=0, atol=1e-8)
        and np.allclose(np.linalg.det(basis), 1, rtol=0, atol=1e-8)
        and np.all(up[:, 2] > 0),
        f"{group.name}: expected a right-handed pose with the up vector pointing upwards.",
    )
    channels = {name: _vector(group, name, count) for name in _CAR_CHANNELS}
    power_limit = float(_scalar(group["power_limit_kw"][()]))
    _require(np.isfinite(power_limit) and power_limit > 0, f"{group.name}: invalid power limit.")
    return CarData(position, basis, channels, power_limit)


def _position(group: h5py.Group, prefix: str, count: int) -> FloatArray:
    fields = (f"{prefix}_x_m", f"{prefix}_y_m", f"{prefix}_z_model_m")
    return to_blender_xyz(_components(group, fields, count))


def _components(group: h5py.Group, fields: tuple[str, ...], count: int) -> FloatArray:
    return np.column_stack([_vector(group, name, count) for name in fields])


def _vector(group: h5py.Group, name: str, count: int | None = None) -> FloatArray:
    dataset = group[name]
    values = np.asarray(dataset[()], dtype=np.float64)
    _require(values.ndim == 1 or (values.ndim == 2 and 1 in values.shape),
             f"{dataset.name}: expected a row or column vector.")
    values = values.reshape(-1)
    _require(count is None or len(values) == count, f"{dataset.name}: unexpected vector length.")
    _require(np.all(np.isfinite(values)), f"{dataset.name}: non-finite data.")
    return values


def _attribute_text(group: h5py.Group, name: str) -> str:
    value = _scalar(group.attrs[name])
    return (value.decode("utf-8") if isinstance(value, bytes) else str(value)).rstrip("\0 ")


def _scalar(value: object) -> int | float | str | bytes:
    array = np.asarray(value)
    _require(array.size == 1, "Expected a scalar HDF5 value.")
    return array.item()


def _positive_integer(value: object, name: str) -> int:
    number = float(_scalar(value))
    _require(np.isfinite(number) and number >= 1 and number.is_integer(),
             f"{name}: expected a positive integer.")
    return int(number)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AnimationDataError(message)
