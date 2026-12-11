"""Resolve camera shot boundaries against the exported replay clock."""

from bisect import bisect_left
from dataclasses import dataclass
import math
import re


PRESETS = (
    "trailing_follower", "ahead_facing_back", "trailing_leader",
    "trackside_static", "overhead",
)
_EVENT_LABELS = {
    "overtake": "Drafting overtake",
    "drafting_overtake": "Drafting overtake",
    "no_drafting_overtake": "No-drafting overtake",
}
_EVENT_TIME = re.compile(
    r"([a-z_]+)(?:\s*([+-])\s*(\d+(?:\.\d+)?|\.\d+)\s*s)?"
)
_TIME_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Shot:
    start_frame: int
    end_frame: int  # Exclusive.
    camera: str
    blend_frames: int = 0


@dataclass(frozen=True)
class Schedule:
    shots: list[Shot]
    smoothing_frames: int


def _seconds(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number of seconds.")
    return value


def _camera(value):
    if value not in PRESETS:
        raise ValueError(f"Unknown camera {value!r}. Presets: {', '.join(PRESETS)}.")
    return value


def _frame(value, times, end_time, events, label, *, allow_end=False):
    if value == "animation_end" and allow_end:
        return len(times) + 1
    if isinstance(value, str):
        match = _EVENT_TIME.fullmatch(value.strip())
        if match is None or match[1] not in _EVENT_LABELS:
            raise ValueError(f"{label}: unknown time or event {value!r}.")
        event = events.get(_EVENT_LABELS[match[1]])
        if event is None:
            raise ValueError(f"{label}: event {match[1]!r} is absent from the replay.")
        offset = float(match[3]) if match[3] else 0.0
        value = event - offset if match[2] == "-" else event + offset

    seconds = _seconds(value, label)
    if seconds < times[0] - _TIME_TOLERANCE or seconds > end_time + _TIME_TOLERANCE:
        raise ValueError(f"{label}: {seconds:g} s is outside the replay timeline.")
    frame = bisect_left(times, seconds - _TIME_TOLERANCE) + 1
    if frame > len(times) and not allow_end:
        raise ValueError(f"{label}: no replay frame at or after {seconds:g} s.")
    return frame


def resolve_schedule(config, animation, default_camera):
    """Fill unassigned intervals with the default and resolve shots to frames."""
    if not isinstance(config, dict):
        raise ValueError("The shot list must be a JSON object.")
    unknown = config.keys() - {"default_camera", "shots", "smoothing_seconds"}
    if unknown:
        raise ValueError(f"Unknown camera schedule fields: {', '.join(sorted(unknown))}.")
    default_camera = _camera(config.get("default_camera", default_camera))
    times = animation["time_seconds"]
    events = animation["events"]
    fps = animation["frames_per_second"]
    end_time = times[-1] + 1 / fps
    smoothing = _seconds(config.get("smoothing_seconds", 0), "smoothing_seconds")
    if smoothing < 0:
        raise ValueError("smoothing_seconds must be non-negative.")

    entries = config.get("shots", [])
    if not isinstance(entries, list):
        raise ValueError("shots must be a JSON array.")
    explicit = []
    for i, entry in enumerate(entries, 1):
        label = f"Shot {i}"
        if not isinstance(entry, dict) or not {"camera", "start"} <= entry.keys():
            raise ValueError(f"{label} must specify start and camera.")
        unknown = entry.keys() - {"camera", "start", "end", "blend_seconds"}
        if unknown:
            raise ValueError(f"{label}: unknown fields {', '.join(sorted(unknown))}.")
        start = _frame(entry["start"], times, end_time, events, f"{label} start")
        end = _frame(
            entry.get("end", "animation_end"), times, end_time, events,
            f"{label} end", allow_end=True,
        )
        blend = _seconds(entry.get("blend_seconds", 0), f"{label} blend_seconds")
        if start >= end or blend < 0:
            raise ValueError(f"{label} must cover at least one frame with a non-negative blend.")
        blend_frames = math.ceil(blend * fps - _TIME_TOLERANCE)
        if blend_frames >= end - start:
            raise ValueError(f"{label} blend must finish before the shot ends.")
        explicit.append(Shot(start, end, _camera(entry["camera"]), blend_frames))

    shots = []
    cursor = 1
    for shot in sorted(explicit, key=lambda item: item.start_frame):
        if shot.start_frame < cursor:
            raise ValueError(f"Camera shots overlap at frame {shot.start_frame}.")
        if cursor < shot.start_frame:
            shots.append(Shot(cursor, shot.start_frame, default_camera))
        if shot.blend_frames and (
            not shots or "overhead" in (shots[-1].camera, shot.camera)
        ):
            raise ValueError("Blends need a preceding shot and two perspective cameras.")
        shots.append(shot)
        cursor = shot.end_frame
    if cursor <= len(times):
        shots.append(Shot(cursor, len(times) + 1, default_camera))
    return Schedule(shots, min(len(times) - 1, round(smoothing * fps)))
