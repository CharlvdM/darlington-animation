# Darlington animation

Scene and data tooling for the Darlington Stackelberg replay. The MATLAB
exporter in the sibling `optimal-racing-1` project supplies the HDF5 input.

## Inspect a MATLAB export

```sh
cd /home/charl/Dev/PhD/darlington-animation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
darlington-inspect ../optimal-racing-1/Results/AnimationExport/darlington_game_animation.h5
```

The command reads the file, checks the schema and prints the scene dimensions,
overtake times and car data at selected frames. By default it prints the start,
the first sample at or after the drafting overtake if present, and the last sample.

Use one-based indices to compare a specific frame or map cell in MATLAB.

```sh
darlington-inspect ../optimal-racing-1/Results/AnimationExport/darlington_game_animation.h5 \
    --frame 454 --map-cell 181 241
```

The current export was reported by MATLAB as 900 frames at 60 Hz, with 30 moves,
30,000 mesh vertices, 28,776 quads and a 361-by-481 drafting grid. The MATLAB
overtake times were 7.5504 s with drafting and 7.7980 s without drafting.

For a direct sample comparison, read the same entries in MATLAB and apply the
scene transform to the world vectors.

```matlab
file = '/home/charl/Dev/PhD/optimal-racing-1/Results/AnimationExport/darlington_game_animation.h5';
group = '/games/drafting/follower/';
frame = 454;
row = 181;
column = 241;

position = [h5read(file, [group 'position_x_m']), ...
    h5read(file, [group 'position_y_m']), ...
    h5read(file, [group 'position_z_model_m'])];
forward = [h5read(file, [group 'forward_x']), ...
    h5read(file, [group 'forward_y']), h5read(file, [group 'forward_z'])];
up = [h5read(file, [group 'up_x']), ...
    h5read(file, [group 'up_y']), h5read(file, [group 'up_z'])];
sceneSign = [1, -1, -1];
disp([position(frame,:); forward(frame,:); up(frame,:)] .* sceneSign)

map = '/drafting_map/';
x = h5read(file, [map 'x_axis']);
y = h5read(file, [map 'y_axis']);
cd = reshape(h5read(file, [map 'delta_cd_flat']), ...
    double(h5read(file, [map 'rows'])), double(h5read(file, [map 'columns'])));
disp([x(column), y(row), cd(row,column)])
```

## Use the loader

```python
from darlington_animation import load_animation

data = load_animation("../optimal-racing-1/Results/AnimationExport/darlington_game_animation.h5")
follower = data.drafting.follower
first_position = follower.position_m[0]
first_rotation = follower.basis[0]
```

- Scene positions and directions use `(x, -y, -z)` from the MATLAB SAE frame.
  The metre scale and road vertex order are preserved. Quad winding is reversed
  so the track surface faces upwards in Blender.
- Rotation matrices map local car coordinates to world coordinates. Their
  columns are the car's forward (+X), left (+Y) and up (+Z) vectors. The
  position is the exported road reference point, so fit the car mesh's vertical
  offset when building its rig.
- Scalar telemetry keeps the MATLAB values, units and signs. The stored power
  limit is available alongside the data for the HUD.
- Map axes and relative trajectories keep the MATLAB plot convention. Rebuild
  the grid in column-major order and draw the lateral axis increasing downwards
  to match the existing report. In Python, `delta_cd[i, j]` is the coefficient
  at `(x[j], y[i])`.
- Both games share the same frame clock. `data.no_drafting` is `None` for a
  drafting-only export. The scene builder uses the no-drafting game for
  ghost cars and the HUD uses both games for the drafting-map comparison.

## Build and check a static Blender preview

Run this from the project directory with the Step 4 virtual environment
active. Blender 5.2 LTS is the target for the scene builder. If Blender is
installed outside your shell path, replace `blender` with its executable path.

```sh
cd /home/charl/Dev/PhD/darlington-animation
source .venv/bin/activate
python -m darlington_animation.prepare_scene \
    ../optimal-racing-1/Results/AnimationExport/darlington_game_animation.h5 \
    --frame 454 --output build/frame-454.json

blender --background --factory-startup --python-exit-code 1 \
    --python scripts/build_scene.py -- build/frame-454.json \
    --output build/frame-454.blend
```

The first command packages the road mesh and the two drafting car poses for
one time sample. The second builds the scene in Blender using the JSON
snapshot. Blender's Python can read this directly with its standard library.
Frame 454 is the one-based MATLAB sample at 7.55 s. The Blender scene records
that sample number in its `source_frame` property.

Open `build/frame-454.blend` in Blender. Use the active chase camera and render
one still with **Render → Render Image**. In the viewport, use **Numpad 0**
to enter the active camera if needed.

1. Find the red Follower and blue Leader side by side on the banking. The
   Leader should be on the outer line next to the wall. Check that the cars'
   noses point along the road and the wheels sit close to the asphalt.
2. Select the Follower object named `Follower | road reference` in the
   Outliner. Check its location in the viewport's **Item** panel against the
   Step 4 Python result, about `(103.601101, 412.130915, 3.780188)` m.
   The mesh and wheel offsets are local to that reference.
3. For the full circuit, select `Preview | full circuit` in the Outliner,
   move the pointer into the viewport, and press **Ctrl + Numpad 0**.
   Alternatively, repeat the builder command with
   `--camera overview --output build/frame-454-overview.blend` in place of
   the original output option. Check that the road forms a complete oval,
   the concrete wall follows the outer edge, and the apron is on the inside.

The road geometry comes from the export. Surroundings and body meshes are
procedural preview assets. The car reference objects, wheel pivots and
collections are available for the later animation and graphics work.

## Build and check the replay

From the project directory with `.venv` active, prepare the full replay and
build a scene with the ghost cars visible.

```sh
python -m darlington_animation.prepare_scene \
    ../optimal-racing-1/Results/AnimationExport/darlington_game_animation.h5 \
    --animate --output build/replay.json

blender --background --factory-startup --python-exit-code 1 \
    --python scripts/build_scene.py -- build/replay.json \
    --ghosts --output build/replay.blend

blender build/replay.blend
```

The **No-drafting ghosts** collection has an Outliner checkbox that toggles
both ghosts for the active view layer, including its renders. Use `--no-ghosts`
or omit `--ghosts` to save the scene with that collection excluded initially.
Both variants can use the same replay JSON.

- Press **Space** in the viewport to play. The timeline should run from
  frame 1 to 900 at 60 fps. The chase camera should follow the solid red Follower.
- Inspect frames **455** and **469**, the first samples after the drafting
  and no-drafting centreline crossings. There are markers for both times.
  The ghost and solid cars start at the same positions, so also check frames
  around the overtakes where the two games have diverged.
- Enable **Rendered** viewport shading or press **F12** on a selected frame
  to check the ghost translucency. Toggle the ghost collection and confirm
  that the two solid cars and the camera stay in place.

Each car's pose is keyed from the MATLAB export. Front wheel steering uses
the exported steering angle and wheel spin is a visual approximation based
on travelled distance and a 0.33 m tyre radius.

## Programme and check the camera shots

The moving Follower chase is the default. Use `--shots` to load a shot list
into a new Blender scene. The same `build/replay.json` works for either
version.

```sh
blender --background --factory-startup --python-exit-code 1 \
    --python scripts/build_scene.py -- build/replay.json \
    --shots camera-shots.example.json --ghosts --output build/replay-camera-cut.blend

blender build/replay-camera-cut.blend
```

The example keeps the chase until 0.25 s after the drafting overtake,
then cuts to a camera ahead of the solid red Follower, looking back at it.
The build prints each camera switch and creates a corresponding Blender
timeline marker. Camera switching and ghost visibility are independent.

1. Look for the camera markers at frames **1** and **470** in the current
   60 Hz replay. The draft overtake marker is a separate event.
2. In camera view (**Numpad 0**), scrub to **469**, then **470**. The first
   should show the rear of the red Follower and the second should show its
   nose. Advance a few frames to check that the new camera moves with the car.
3. Play or scrub back across the cut. The scene should resume the trailing
   view before frame 470. To check the default-only replay, build again
   without `--shots` into a separate output file.

Edit a copy of `camera-shots.example.json` to try another sequence. Use
numeric replay seconds or the named events `overtake` (drafting),
`drafting_overtake` and `no_drafting_overtake`. Event expressions can include
an offset such as `overtake + 0.25 s`. The first sample at or after a shot
boundary is used. A shot includes its start frame and ends before its end
boundary. Omit the end for a shot through `animation_end`. Gaps use the
default camera.

Available presets are `trailing_follower`, `ahead_facing_back`,
`trailing_leader`, `trackside_static` and `overhead`. The trackside camera is
fixed at a viewpoint set around the midpoint of its first shot. A shot can
specify `"blend_seconds": 0.3` for a short pose transition from the preceding
perspective camera. Use a hard cut when reversing the view, since blending
between opposite follow offsets can move the camera through the car.
Optional top-level `smoothing_seconds` controls a centred smoothing window
for the moving camera positions and aim points.

## Render and composite the HUD

The HUD renderer uses the same HDF5 export as the replay. It writes transparent
PNG frames numbered to match the Blender timeline. The mini-map shows the
drafting cars, and the drag map has both games using their exported relative
coordinates. The lateral axis increases downwards as in the MATLAB plot.
The no-drafting map traces are controlled by the source data and remain visible
with the 3D ghosts hidden.

Run from the project directory with `.venv` active. These commands use the
newest `Optimised` export and the existing replay with the camera cut at
frame 462. The selected frames produce a one-second preview.

```sh
python -m pip install -e '.[hud]'

python -m darlington_animation.render_hud \
    ../optimal-racing-1/Results/AnimationExport/darlington_game_animation_optimised.h5 \
    --start-frame 432 --end-frame 491 --output build/hud-preview

blender -b build/replay-optimised-camera-cut.blend \
    -o "$PWD/build/hud-preview/scene_####" -F PNG -s 432 -e 491 -a

ffmpeg -framerate 60 -start_number 432 -i build/hud-preview/scene_%04d.png \
    -framerate 60 -start_number 432 -i build/hud-preview/hud_%04d.png \
    -filter_complex '[0:v][1:v]overlay=shortest=1:format=auto' -frames:v 60 \
    -c:v libx264 -crf 18 -pix_fmt yuv420p build/hud-preview.mp4
```

The scene and HUD should both be 1280×720 for this preview. Use
`--size WIDTH HEIGHT` when the Blender render uses a different 16:9
resolution. Keep the same start frame, end frame and frame rate for both
image sequences and the composite.

The drafting-map trails accumulate from the start of the game. Filled dots
in each trace colour mark the interpolated positions every 0.5 seconds.
The larger, same-size filled and hollow markers show the current positions.
A preview of a later frame includes
its earlier trail, so frame 900 on its own shows the completed comparison.

In the preview, check that the view changes at source frame 462 while the HUD
stays in place and time advances from about 7.667 s to 7.683 s. The two main
cars should have filled blue and red map markers. Purple and orange hollow
markers and dashed trails are the no-drafting comparison. Power gauges share
the same scales for both cars, and the numeric readings retain the exported
values even if the output gauge reaches its limit.

## Progress

- MATLAB export and validation complete in the source project.
- Python ingestion checked by the user against MATLAB at frame 454 and map
  cell (181, 241).
- Static procedural scene preview built and reviewed by the user.
- Vehicle animation and the optional ghosts reviewed by the user.
- Programmable camera shots and the overtake cut reviewed by the user.
- HUD composite preview reviewed by the user. Drafting-map trails now
  accumulate with markers every 0.5 s.
- Final video rendering remains open.
