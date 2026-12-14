"""Create, keyframe and schedule Blender camera views for the replay."""

from typing import NamedTuple

import bpy
from mathutils import Matrix, Quaternion, Vector


_TITLES = {
    "trailing_follower": "Follower chase",
    "ahead_facing_back": "Follower ahead, looking back",
    "trailing_leader": "Leader chase",
    "trackside_static": "Trackside",
    "overhead": "Full circuit",
}


class CameraSample(NamedTuple):
    eye: Vector
    rotation: Quaternion
    lens: float


def _camera(collection, name):
    data = bpy.data.cameras.new(name)
    data.clip_end = 2500.0
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    return obj


def _horizontal_forward(basis):
    forward = Matrix(basis).col[0].copy()
    forward.z = 0.0
    return forward.normalized()


def _follow_points(position, basis, *, ahead=False):
    position = Vector(position)
    forward = _horizontal_forward(basis)
    if ahead:
        return (
            position + 11.5 * forward + Vector((0, 0, 4.0)),
            position - 3.5 * forward + Vector((0, 0, 0.8)),
        )
    right = Vector((forward.y, -forward.x, 0.0))
    return (
        position - 9.6 * forward + Vector((0, 0, 3.2)),
        position + 2.5 * forward + 0.7 * right + Vector((0, 0, 0.5)),
    )


def _view(eye, target, lens):
    return CameraSample(eye, (target - eye).to_track_quat("-Z", "Y"), lens)


def _set_camera(camera, sample):
    camera.location = sample.eye
    camera.rotation_mode = "QUATERNION"
    camera.rotation_quaternion = sample.rotation
    camera.data.lens = sample.lens


def create_preview_views(scene, collection, bounds, follower, preset):
    # Keep the static preview cameras available in every build.
    chase = _camera(collection, "Preview | Follower chase")
    eye, target = _follow_points(follower["position_m"], follower["basis"])
    _set_camera(chase, _view(eye, target, 30))

    xlo, xhi = bounds[0]
    ylo, yhi = bounds[1]
    overview = _camera(collection, "Preview | full circuit")
    overview.data.type = "ORTHO"
    overview.data.ortho_scale = 1.08 * max(xhi - xlo, (yhi - ylo) * 16 / 9)
    overview.location = ((xlo + xhi) / 2, (ylo + yhi) / 2, bounds[2][1] + 700)
    cameras = {"trailing_follower": chase, "overhead": overview}
    scene.camera = cameras[preset]
    return cameras


def keyframe_pose(obj, frame, position, rotation, previous):
    # q and -q encode the same pose. Keep neighbouring keys on the same branch.
    if previous is not None and previous.dot(rotation) < 0:
        rotation = rotation.copy()
        rotation.negate()
    obj.location = position
    obj.rotation_quaternion = rotation
    obj.keyframe_insert(data_path="location", frame=frame, group="Pose")
    obj.keyframe_insert(data_path="rotation_quaternion", frame=frame, group="Pose")
    return rotation


def _average_points(points, radius):
    if radius == 0:
        return points
    sums = [(0.0, 0.0, 0.0)]
    for point in points:
        sums.append(tuple(total + component for total, component in zip(sums[-1], point, strict=True)))
    averaged = []
    for i in range(len(points)):
        start = max(i - radius, 0)
        end = min(i + radius + 1, len(points))
        averaged.append(Vector(tuple(
            (sums[end][axis] - sums[start][axis]) / (end - start)
            for axis in range(3)
        )))
    return averaged


def _moving_views(car, preset, smoothing):
    ahead = preset == "ahead_facing_back"
    eyes, targets = zip(*(
        _follow_points(position, basis, ahead=ahead)
        for position, basis in zip(car["position_m"], car["basis"], strict=True)
    ), strict=True)
    return [
        _view(eye, target, 28 if ahead else 30)
        for eye, target in zip(
            _average_points(eyes, smoothing), _average_points(targets, smoothing), strict=True,
        )
    ]


def _trackside_view(follower, anchor_frame):
    i = anchor_frame - 1
    position = Vector(follower["position_m"][i])
    forward = _horizontal_forward(follower["basis"][i])
    right = Vector((forward.y, -forward.x, 0.0))
    eye = position + 21.0 * right + 2.0 * forward + Vector((0, 0, 5.5))
    target = position + Vector((0, 0, 0.85))
    return _view(eye, target, 42)


def _key_camera(camera, views, start_frame=1, *, animate_lens=False):
    _set_camera(camera, views[0])
    previous = None
    for frame, sample in enumerate(views, start_frame):
        previous = keyframe_pose(camera, frame, sample.eye, sample.rotation, previous)
        if animate_lens:
            camera.data.lens = sample.lens
            camera.data.keyframe_insert(data_path="lens", frame=frame)


def _blend_views(before, after, start, frames):
    views = []
    for i in range(start - 1, start + frames):
        # Ease the change in pose while evaluating both cameras at this frame.
        fraction = (i - (start - 1)) / frames
        weight = fraction * fraction * (3 - 2 * fraction)
        first, last = before[i], after[i]
        rotation = last.rotation.copy()
        if first.rotation.dot(rotation) < 0:
            rotation.negate()
        views.append(CameraSample(
            first.eye.lerp(last.eye, weight),
            first.rotation.slerp(rotation, weight),
            (1 - weight) * first.lens + weight * last.lens,
        ))
    return views


def _bind(scene, times, frame, camera, label):
    marker = scene.timeline_markers.new(f"Camera | {label}", frame=frame)
    marker.camera = camera
    print(f"Camera at frame {frame} ({times[frame - 1]:.6f} s): {label}")


def animate_cameras(scene, collection, cameras, animation, schedule):
    times = animation["time_seconds"]
    follower = animation["cars"]["follower"]
    smoothing = 0 if schedule is None else schedule.smoothing_frames
    views = {"trailing_follower": _moving_views(follower, "trailing_follower", smoothing)}
    _key_camera(cameras["trailing_follower"], views["trailing_follower"])
    if schedule is None:
        return

    for shot in schedule.shots:
        preset = shot.camera
        if preset in cameras:
            continue
        camera = cameras[preset] = _camera(collection, f"Shot | {_TITLES[preset]}")
        if preset == "trackside_static":
            anchor = (shot.start_frame + shot.end_frame - 1) // 2
            view = _trackside_view(follower, anchor)
            views[preset] = [view] * len(times)
            _set_camera(camera, view)
        else:
            car = animation["cars"]["leader"] if preset == "trailing_leader" else follower
            views[preset] = _moving_views(car, preset, smoothing)
            _key_camera(camera, views[preset])

    preceding = None
    for shot in schedule.shots:
        preset = shot.camera
        if preceding == preset:
            continue
        cut_frame = shot.start_frame
        if shot.blend_frames:
            camera = _camera(collection, f"Blend at {cut_frame:04d}")
            transition = _blend_views(views[preceding], views[preset], cut_frame, shot.blend_frames)
            _key_camera(camera, transition, cut_frame, animate_lens=True)
            _bind(scene, times, cut_frame, camera, f"Blend to {_TITLES[preset]}")
            cut_frame += shot.blend_frames
        _bind(scene, times, cut_frame, cameras[preset], _TITLES[preset])
        preceding = preset
