"""Build a Darlington preview or replay using Blender's bundled Python."""

import argparse
from bisect import bisect_left
import json
import math
from pathlib import Path
import sys
from typing import NamedTuple

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera_rig import animate_cameras, create_preview_views, keyframe_pose
from camera_schedule import resolve_schedule


class CarRig(NamedTuple):
    root: bpy.types.Object
    steering_pivots: list[bpy.types.Object]
    wheel_pivots: list[bpy.types.Object]


def new_collection(scene, name):
    collection = bpy.data.collections.new(name)
    scene.collection.children.link(collection)
    return collection


def material(name, rgb, roughness, metallic=0.0):
    result = bpy.data.materials.new(name)
    colour = (*rgb, 1.0)
    result.diffuse_color = colour
    result.use_nodes = True
    surface = next(node for node in result.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    surface.inputs["Base Color"].default_value = colour
    surface.inputs["Roughness"].default_value = roughness
    surface.inputs["Metallic"].default_value = metallic
    return result


def asphalt_material(name, colour, roughness):
    result = material(name, colour, roughness)
    nodes = result.node_tree.nodes
    links = result.node_tree.links
    surface = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    coords = nodes.new("ShaderNodeTexCoord").outputs["Object"]

    tone = nodes.new("ShaderNodeTexNoise")
    tone.label = "Asphalt tone variation"
    tone.inputs["Scale"].default_value = 0.7
    tone.inputs["Detail"].default_value = 2.0
    links.new(coords, tone.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    for stop, position, multiplier in zip(
        ramp.color_ramp.elements, (0.15, 0.85), (0.83, 1.13), strict=True,
    ):
        stop.position = position
        stop.color = (*(value * multiplier for value in colour), 1.0)
    links.new(tone.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], surface.inputs["Base Color"])

    aggregate = nodes.new("ShaderNodeTexNoise")
    aggregate.label = "Fine asphalt aggregate"
    aggregate.inputs["Scale"].default_value = 18.0
    aggregate.inputs["Detail"].default_value = 1.0
    links.new(coords, aggregate.inputs["Vector"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.20
    bump.inputs["Distance"].default_value = 0.009
    links.new(aggregate.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], surface.inputs["Normal"])
    return result


def ghost_material(name, colour):
    result = material(name, colour, 0.5)
    result.diffuse_color = (*colour, 0.16)
    nodes = result.node_tree.nodes
    surface = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    surface.inputs["Alpha"].default_value = 0.16
    surface.inputs["Emission Color"].default_value = (*colour, 1.0)
    edge = nodes.new("ShaderNodeLayerWeight")
    strength = nodes.new("ShaderNodeMath")
    strength.operation = "MULTIPLY"
    strength.inputs[1].default_value = 0.35
    result.node_tree.links.new(edge.outputs["Fresnel"], strength.inputs[0])
    result.node_tree.links.new(strength.outputs[0], surface.inputs["Emission Strength"])
    if hasattr(result, "surface_render_method"):
        result.surface_render_method = "DITHERED"
    else:
        result.blend_method = "HASHED"
        result.shadow_method = "NONE"
    return result


def mesh_object(collection, name, vertices, faces, materials, parent=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for surface in materials:
        mesh.materials.append(surface)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.parent = parent
    return obj


def bevel_edges(obj, width):
    bevel = obj.modifiers.new("Soft edges", "BEVEL")
    bevel.limit_method = "ANGLE"
    bevel.angle_limit = math.radians(32)
    bevel.width = width
    bevel.segments = 2


def offset_edge(edge, across, distance, lift=0.0, follow_slope=False):
    """Offset towards the other road edge for positive distances."""
    result = []
    for point, other in zip(edge, across):
        delta = other - point
        if not follow_slope:
            delta.z = 0.0
        horizontal_span = math.hypot(delta.x, delta.y)
        shifted = point + (distance / horizontal_span) * delta
        shifted.z += lift
        result.append(shifted)
    return result


def ribbon(collection, name, first, second, surface, *, towards=None):
    """Build a strip between corresponding station points."""
    vertices = first + second
    n = len(first)
    faces = []
    for i in range(n - 1):
        face = (i, i + 1, n + i + 1, n + i)
        normal = (first[i + 1] - first[i]).cross(second[i] - first[i])
        alignment = normal.z if towards is None else normal.dot(towards[i] - first[i])
        faces.append(face if alignment >= 0 else face[::-1])
    return mesh_object(collection, name, vertices, faces, [surface])


def build_track(road, trackside, track):
    asphalt = asphalt_material("Road | charcoal asphalt", (0.054, 0.059, 0.069), 0.92)
    apron_material = asphalt_material("Apron | weathered asphalt", (0.115, 0.122, 0.132), 0.93)
    grass = material("Grass | muted green", (0.105, 0.19, 0.071), 1.0)
    paint = material("Markings | off-white", (0.82, 0.81, 0.72), 0.74)
    concrete = material("Wall | light concrete", (0.55, 0.57, 0.59), 0.86)

    vertices = track["vertices_m"]
    surface = mesh_object(road, "Darlington road", vertices, track["faces"], [asphalt])
    for polygon in surface.data.polygons:
        polygon.use_smooth = True

    inner = [Vector(point) for point in track["inner_edge_m"]]
    outer = [Vector(point) for point in track["outer_edge_m"]]
    ground_z = min(point[2] for point in vertices) - 0.55

    apron_edge = offset_edge(inner, outer, -4.0, lift=-0.18)
    ribbon(trackside, "Infield apron", inner, apron_edge, apron_material)
    verge = offset_edge(inner, outer, -19.0)
    for point in verge:
        point.z = ground_z + 0.02
    ribbon(trackside, "Infield verge", apron_edge, verge, grass)

    wall_base = offset_edge(outer, inner, -0.35, lift=-0.05)
    wall_top = offset_edge(outer, inner, -0.35, lift=1.05)
    ribbon(trackside, "Outer shoulder", outer, wall_base, apron_material)
    wall = ribbon(trackside, "Outer concrete wall", wall_base, wall_top, concrete, towards=inner)
    thickness = wall.modifiers.new("Wall thickness", "SOLIDIFY")
    thickness.thickness = 0.22
    thickness.offset = -1.0
    bevel_edges(wall, 0.025)
    outside_verge = offset_edge(outer, inner, -14.0)
    for point in outside_verge:
        point.z = ground_z + 0.02
    ribbon(trackside, "Outer verge", wall_base, outside_verge, grass)

    for name, edge, other in (("Inner", inner, outer), ("Outer", outer, inner)):
        first = offset_edge(edge, other, 0.08, lift=0.02, follow_slope=True)
        second = offset_edge(edge, other, 0.23, lift=0.02, follow_slope=True)
        ribbon(trackside, f"{name} edge line", first, second, paint)

    axes = list(zip(*vertices))
    bounds = [(min(values), max(values)) for values in axes]
    xlo, xhi = bounds[0]
    ylo, yhi = bounds[1]
    margin = 220.0
    mesh_object(
        trackside, "Grass base",
        [(xlo - margin, ylo - margin, ground_z), (xhi + margin, ylo - margin, ground_z),
         (xhi + margin, yhi + margin, ground_z), (xlo - margin, yhi + margin, ground_z)],
        [(0, 1, 2, 3)], [grass],
    )
    return bounds


def loft(collection, name, stations, materials, parent):
    """Loft four-corner cross-sections along the car's local forward axis."""
    vertices = []
    for x, lower_halfwidth, upper_halfwidth, bottom, top in stations:
        vertices.extend([
            (x, -lower_halfwidth, bottom), (x, lower_halfwidth, bottom),
            (x, upper_halfwidth, top), (x, -upper_halfwidth, top),
        ])
    faces = [(3, 2, 1, 0)]
    for section in range(len(stations) - 1):
        base = 4 * section
        for corner in range(4):
            a = base + corner
            b = base + (corner + 1) % 4
            faces.append((a, b, b + 4, a + 4))
    faces.append(tuple(range(len(vertices) - 4, len(vertices))))
    return mesh_object(collection, name, vertices, faces, materials, parent)


def wheel_mesh(collection, name, parent, radius, width, surface, sidewall=None):
    segments = 20
    vertices = [
        (radius * math.cos(theta), y, radius * math.sin(theta))
        for y in (-width / 2, width / 2)
        for theta in (math.tau * i / segments for i in range(segments))
    ]
    faces = []
    for i in range(segments):
        j = (i + 1) % segments
        faces.append((i, i + segments, j + segments, j))
    faces += [tuple(range(segments)), tuple(range(2 * segments - 1, segments - 1, -1))]
    surfaces = [surface] if sidewall is None else [surface, sidewall]
    obj = mesh_object(collection, name, vertices, faces, surfaces, parent)
    for polygon in obj.data.polygons[:segments]:
        polygon.use_smooth = True
    if sidewall is not None:
        for polygon in obj.data.polygons[segments:]:
            polygon.material_index = 1
    return obj


def add_car_fascia(collection, name, root, trim):
    headlamp = material(f"{name} | headlamp lenses", (0.72, 0.78, 0.85), 0.30)
    taillamp = material(f"{name} | taillamp lenses", (0.40, 0.018, 0.024), 0.30)
    parts = [
        ("front grille", 2.632, -0.48, 0.48, 0.44, 0.62, trim),
        ("rear lower trim", -2.302, -0.78, 0.78, 0.39, 0.53, trim),
    ]
    for side, left, right in (("L", 0.54, 0.80), ("R", -0.80, -0.54)):
        parts.append((f"headlamp {side}", 2.632, left, right, 0.57, 0.65, headlamp))
        parts.append((f"taillamp {side}", -2.302, left, right, 0.65, 0.76, taillamp))
    for label, x, y0, y1, z0, z1, surface in parts:
        vertices = [(x, y0, z0), (x, y1, z0), (x, y1, z1), (x, y0, z1)]
        face = (0, 1, 2, 3) if x > 0 else (3, 2, 1, 0)
        mesh_object(collection, f"{name} | {label}", vertices, [face], [surface], root)


def build_car(collection, name, pose, colour, trim, glass, tread, sidewall, metal, *, ghost=False):
    if ghost:
        paint = ghost_material(f"{name} | translucent", colour)
        trim = glass = tread = sidewall = metal = paint
    else:
        paint = material(f"{name} | paint", colour, 0.35, 0.13)
    root = bpy.data.objects.new(f"{name} | road reference", None)
    collection.objects.link(root)
    root.empty_display_type = "ARROWS"
    root.empty_display_size = 0.45
    root.location = pose["position_m"]
    root.rotation_mode = "QUATERNION"
    root.rotation_quaternion = Matrix(pose["basis"]).to_quaternion()

    car = loft(collection, f"{name} | body", [
        (-2.30, 0.85, 0.92, 0.34, 0.88), (-1.71, 0.91, 1.01, 0.33, 0.91),
        (-1.51, 0.91, 1.015, 0.61, 0.92), (-1.24, 0.90, 1.015, 0.68, 0.93),
        (-0.95, 0.91, 1.015, 0.59, 0.94), (-0.76, 0.93, 1.01, 0.30, 0.95),
        (1.08, 0.93, 0.99, 0.30, 0.86), (1.31, 0.90, 1.00, 0.61, 0.84),
        (1.55, 0.88, 1.00, 0.68, 0.83), (1.82, 0.90, 1.00, 0.59, 0.81),
        (2.01, 0.90, 0.98, 0.32, 0.78), (2.63, 0.80, 0.89, 0.34, 0.70),
    ], [paint], root)
    cabin = loft(collection, f"{name} | cabin", [
        (-1.42, 0.71, 0.71, 0.91, 0.94), (-0.61, 0.80, 0.59, 0.93, 1.34),
        (0.35, 0.81, 0.59, 0.90, 1.36), (1.04, 0.77, 0.76, 0.85, 0.87),
    ], [glass, paint], root)
    # The top section above the windows is the painted roof.
    cabin.data.polygons[1 + 4 + 2].material_index = 1
    spoiler = loft(collection, f"{name} | rear spoiler", [
        (-2.21, 0.86, 0.88, 0.87, 1.06), (-2.07, 0.86, 0.86, 0.88, 1.02),
    ], [trim], root)
    if not ghost:
        bevel_edges(car, 0.040)
        bevel_edges(cabin, 0.032)
        bevel_edges(spoiler, 0.012)
        add_car_fascia(collection, name, root, trim)

    # Axle centres and wheel radius from the MATLAB model, in metres.
    steering_pivots = []
    wheel_pivots = []
    for axle, x, half_track in (("front", 1.5536, 1.5534 / 2), ("rear", -1.2415, 1.5762 / 2)):
        for side, sign in (("left", 1), ("right", -1)):
            pivot_name = f"{name} | {axle} {side}"
            pivot = bpy.data.objects.new(pivot_name, None)
            collection.objects.link(pivot)
            pivot.parent = root
            pivot.empty_display_size = 0.10
            pivot.location = (x, sign * half_track, 0.33)
            if axle == "front":
                steering_pivots.append(pivot)
            spin = bpy.data.objects.new(f"{pivot_name} | spin", None)
            collection.objects.link(spin)
            spin.parent = pivot
            spin.empty_display_size = 0.08
            wheel_pivots.append(spin)
            wheel_mesh(collection, f"{pivot_name} tyre", spin, 0.33, 0.38, tread, sidewall)
            hub = wheel_mesh(collection, f"{pivot_name} hub", spin, 0.17, 0.035, metal)
            hub.location.y = sign * 0.19
    return CarRig(root, steering_pivots, wheel_pivots)


def animate_car(rig, channels):
    previous = None
    samples = zip(
        channels["position_m"], channels["basis"],
        channels["steering_angle_rad"], channels["wheel_roll_rad"],
        strict=True,
    )
    for frame, (position, basis, steering, roll) in enumerate(samples, 1):
        previous = keyframe_pose(rig.root, frame, position, Matrix(basis).to_quaternion(), previous)
        for pivot in rig.steering_pivots:
            # Positive MATLAB steering is about the model's down axis.
            pivot.rotation_euler.z = -steering
            pivot.keyframe_insert(data_path="rotation_euler", index=2, frame=frame)
        for pivot in rig.wheel_pivots:
            pivot.rotation_euler.y = roll
            pivot.keyframe_insert(data_path="rotation_euler", index=1, frame=frame)


def animate_replay(scene, animation, rigs, cameras, collection, schedule, start_frame):
    times = animation["time_seconds"]
    fps = animation["frames_per_second"]
    scene.frame_start = 1
    scene.frame_end = len(times)
    scene.render.fps = max(1, round(fps))
    scene.render.fps_base = scene.render.fps / fps
    scene.sync_mode = "FRAME_DROP"

    # Set interpolation before the first key on each newly created channel.
    preferences = bpy.context.preferences.edit
    original = preferences.keyframe_new_interpolation_type
    preferences.keyframe_new_interpolation_type = "LINEAR"
    try:
        for role, rig in rigs.items():
            animate_car(rig, animation["cars"][role])
        animate_cameras(scene, collection, cameras, animation, schedule)
    finally:
        preferences.keyframe_new_interpolation_type = original

    for label, time in animation["events"].items():
        if time is not None:
            scene.timeline_markers.new(label, frame=bisect_left(times, time) + 1)
    scene.frame_set(start_frame)
    if schedule is not None:
        active = max(
            (marker for marker in scene.timeline_markers
             if marker.camera is not None and marker.frame <= start_frame),
            key=lambda marker: marker.frame,
        )
        scene.camera = active.camera


def lighting(scene, collection):
    world = bpy.data.worlds.new("Preview daylight")
    world.use_nodes = True
    background = next(node for node in world.node_tree.nodes if node.type == "BACKGROUND")
    background.inputs["Color"].default_value = (0.29, 0.47, 0.74, 1.0)
    background.inputs["Strength"].default_value = 0.65
    scene.world = world

    for name, energy, direction in (
        ("Sun | key", 2.6, (0.40, -0.45, -0.78)),
        ("Sun | fill", 0.75, (-0.6, 0.45, -0.66)),
    ):
        data = bpy.data.lights.new(name, "SUN")
        data.energy = energy
        data.angle = math.radians(7)
        data.use_shadow = name == "Sun | key"
        obj = bpy.data.objects.new(name, data)
        collection.objects.link(obj)
        obj.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()


def build_scene(snapshot, view, show_ghosts, schedule):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    animation = snapshot.get("animation")
    scene.name = "Darlington | replay" if animation is not None else "Darlington | static preview"
    scene.unit_settings.system = "METRIC"
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene["source_frame"] = snapshot["frame"]
    scene["source_time_seconds"] = snapshot["time_seconds"]
    scene["move_number"] = snapshot["move_number"]

    road = new_collection(scene, "Race surface")
    trackside = new_collection(scene, "Procedural trackside")
    vehicles = new_collection(scene, "Drafting cars")
    preview = new_collection(scene, "Preview cameras and lighting")
    bounds = build_track(road, trackside, snapshot["track"])
    trim = material("Car | dark trim", (0.017, 0.019, 0.024), 0.65)
    glass = material("Car | dark glass", (0.042, 0.068, 0.093), 0.29, 0.24)
    tread = material("Car | tyre tread", (0.023, 0.024, 0.027), 0.96)
    sidewall = material("Car | tyre sidewall", (0.014, 0.015, 0.017), 0.84)
    metal = material("Car | wheel hubs", (0.34, 0.36, 0.40), 0.46, 0.38)
    rigs = {}
    for role, colour in (("leader", (0.022, 0.15, 0.69)), ("follower", (0.72, 0.025, 0.032))):
        rigs[role] = build_car(
            vehicles, role.capitalize(), snapshot["cars"][role],
            colour, trim, glass, tread, sidewall, metal,
        )
    cameras = create_preview_views(scene, preview, bounds, snapshot["cars"]["follower"], view)
    lighting(scene, preview)

    ghosts = None
    if animation is not None:
        car_tracks = animation["cars"]
        if "ghost_leader" in car_tracks:
            ghosts = new_collection(scene, "No-drafting ghosts")
            i = snapshot["frame"] - 1
            for role, name, colour in (
                ("ghost_leader", "Leader ghost", (0.36, 0.08, 0.72)),
                ("ghost_follower", "Follower ghost", (0.92, 0.36, 0.028)),
            ):
                channels = car_tracks[role]
                pose = {"position_m": channels["position_m"][i], "basis": channels["basis"][i]}
                rigs[role] = build_car(
                    ghosts, name, pose, colour, trim, glass, tread, sidewall, metal, ghost=True,
                )
        animate_replay(scene, animation, rigs, cameras, preview, schedule, snapshot["frame"])
    if ghosts is not None:
        ghost_layer = bpy.context.view_layer.layer_collection.children[ghosts.name]
        ghost_layer.exclude = not show_ghosts

    # Start in the active camera view when the file is opened in the GUI.
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
                area.spaces.active.shading.color_type = "MATERIAL"


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Build a Darlington Blender preview.")
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera", choices=("chase", "overview"), default="chase")
    parser.add_argument("--shots", type=Path, help="JSON shot list for a replay.")
    parser.add_argument(
        "--ghosts", action=argparse.BooleanOptionalAction, default=False,
        help="Show the no-drafting ghost collection in the saved scene.",
    )
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".blend":
        parser.error("--output must name a .blend file")

    with args.snapshot.open(encoding="utf-8") as stream:
        snapshot = json.load(stream)
    if snapshot.get("schema") != "darlington_scene_snapshot_v1":
        parser.error("Unsupported scene snapshot. Use darlington_animation.prepare_scene.")
    animation = snapshot.get("animation")
    if args.ghosts and (animation is None or "ghost_leader" not in animation["cars"]):
        parser.error("--ghosts needs a replay JSON with no-drafting data. Prepare it with --animate.")
    view = "trailing_follower" if args.camera == "chase" else "overhead"
    schedule = None
    if args.shots is not None:
        if animation is None:
            parser.error("--shots needs a replay JSON prepared with --animate.")
        try:
            with args.shots.open(encoding="utf-8") as stream:
                schedule = resolve_schedule(json.load(stream), animation, view)
        except (ValueError, OSError) as exc:
            parser.error(f"{args.shots}: {exc}")

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    build_scene(snapshot, view, args.ghosts, schedule)
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    if animation is not None:
        frame_count = len(animation["time_seconds"])
        print(f"Saved {frame_count}-frame replay to {output}")
    else:
        print(f"Saved {args.camera} preview of source frame {snapshot['frame']} to {output}")


if __name__ == "__main__":
    main()
