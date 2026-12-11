"""Render transparent, frame-numbered HUD overlays for the Darlington replay."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

from matplotlib import get_data_path
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from .data import AnimationData, CarData, DraftingMap, TrackData, load_animation


Colour = tuple[int, int, int]
Rect = tuple[int, int, int, int]
Points = NDArray[np.float64]

LEADER = (70, 165, 255)
FOLLOWER = (255, 91, 96)
GHOST_LEADER = (196, 138, 255)
GHOST_FOLLOWER = (255, 181, 72)
TEXT = (244, 249, 255)
MUTED = (179, 194, 213)
PANEL = (13, 21, 32, 232)
OUTLINE = (98, 121, 147, 230)
HALO = (9, 15, 24)
GAUGE = (51, 65, 83)

MINI_BOX = (20, 20, 256, 164)
LEADER_BOX = (20, 176, 256, 306)
FOLLOWER_BOX = (20, 318, 256, 448)
CLOCK_BOX = (505, 20, 775, 65)
MAP_BOX = (788, 414, 1260, 700)
PLOT_BOX = (799, 450, 1249, 665)
FONT_DIR = Path(get_data_path()) / "fonts" / "ttf"
DOT_INTERVAL_SECONDS = 0.5
TIME_TOLERANCE_SECONDS = 1e-9


@dataclass(frozen=True)
class MapTrace:
    label: str
    colour: Colour
    points: Points
    hollow: bool = False


@dataclass(frozen=True)
class PlotProjection:
    """Map the exported positive-down plot coordinates to image pixels."""

    left: float
    top: float
    width: float
    height: float
    x_limit: float
    y_limit: float

    def project(self, points: Points) -> Points:
        return np.column_stack((
            self.left + self.width * (points[:, 0] + self.x_limit) / (2 * self.x_limit),
            self.top + self.height * (points[:, 1] + self.y_limit) / (2 * self.y_limit),
        ))


@dataclass(frozen=True)
class CircuitProjection:
    rotate: bool
    origin: Points
    midpoint: Points
    pixels_per_metre: float

    def project(self, points: Points) -> Points:
        return self.origin + (_plan_view(points, self.rotate) - self.midpoint) * self.pixels_per_metre


def _plan_view(points: Points, rotate: bool) -> Points:
    # The rotation fits the long axis of Darlington into the landscape inset.
    if rotate:
        return points[:, [1, 0]]
    return points[:, :2] * (1, -1)


def _circuit_projection(track: TrackData, rect: Rect) -> CircuitProjection:
    left, top, right, bottom = rect
    edges = np.vstack((track.inner_edge_m, track.outer_edge_m))
    rotate = bool(np.ptp(edges[:, 1]) > np.ptp(edges[:, 0]))
    plan = _plan_view(edges, rotate)
    low, high = plan.min(axis=0), plan.max(axis=0)
    factor = min((right - left) / (high[0] - low[0]), (bottom - top) / (high[1] - low[1]))
    return CircuitProjection(rotate, np.array([(left + right) / 2, (top + bottom) / 2]),
                             (low + high) / 2, factor)


def _traces(data: AnimationData) -> list[MapTrace]:
    result = [
        MapTrace("Leader", LEADER, data.drafting.leader_relative_xy),
        MapTrace("Follower", FOLLOWER, data.drafting.follower_relative_xy),
    ]
    if data.no_drafting is not None:
        result.extend((
            MapTrace("No draft L", GHOST_LEADER, data.no_drafting.leader_relative_xy, True),
            MapTrace("No draft F", GHOST_FOLLOWER, data.no_drafting.follower_relative_xy, True),
        ))
    return result


def _contour_panel(
    drafting_map: DraftingMap, traces: list[MapTrace], box: Rect, scale: float,
) -> tuple[Image.Image, PlotProjection]:
    # Use the MATLAB plot window as a minimum. Enlarge it if needed so the
    # actual markers stay visible, with blank space beyond the sampled grid.
    limits = np.max(np.abs(np.vstack([trace.points for trace in traces])), axis=0)
    x_limit = max(9.0, math.ceil(limits[0] + 0.15))
    y_limit = max(2.0, math.ceil(2 * (limits[1] + 0.12)) / 2)
    x_order = np.argsort(drafting_map.x)
    y_order = np.argsort(drafting_map.y)
    grid = drafting_map.delta_cd[np.ix_(y_order, x_order)]
    limit = float(np.max(np.abs(grid))) or 1.0
    cmap = LinearSegmentedColormap.from_list("drafting_map", (
        "#352071", "#3242C7", "#167CCA", "#159FA7", "#61BC73", "#B7D64A", "#FFE64A",
    ))

    left, top, right, bottom = box
    width, height = right - left, bottom - top
    dpi = 128  # Exactly represents integer pixel sizes as binary inch fractions.
    fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="none")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0.128, 0.216, 0.703, 0.756), facecolor="#152334")
    x = drafting_map.x[x_order]
    y = drafting_map.y[y_order]
    shaded = ax.contourf(x, y, grid, levels=np.linspace(-limit, limit, 21),
                         vmin=-limit, vmax=limit, cmap=cmap)
    if grid.min() < grid.max():
        levels = np.linspace(grid.min(), grid.max(), 12)[1:-1]
        ax.contour(x, y, grid, levels=levels, colors="#142137",
                   linewidths=0.48 * scale, alpha=0.76)
    for half, dash in ((1.0, "--"), (0.5, "-")):
        ax.add_patch(Rectangle(
            (-half, -half), 2 * half, 2 * half, fill=False, edgecolor="#EEF6FF",
            linewidth=0.65 * scale, alpha=0.85, linestyle=dash,
        ))
    ax.set_xlim(-x_limit, x_limit)
    ax.set_ylim(y_limit, -y_limit)
    ax.set_xticks(np.linspace(-x_limit, x_limit, 5))
    ax.set_yticks(np.linspace(-y_limit, y_limit, 5))
    ax.xaxis.set_major_formatter("{x:g}")
    ax.yaxis.set_major_formatter("{x:g}")
    label_size = 12 * scale * 72 / dpi
    tick_size = 11 * scale * 72 / dpi
    ax.set_xlabel("Longitudinal gap [car lengths]", color="#ECF5FF", fontsize=label_size)
    ax.set_ylabel("Lateral gap [car widths]", color="#ECF5FF", fontsize=label_size)
    ax.tick_params(axis="both", colors="#C3D4E8", labelsize=tick_size, length=2 * scale)
    for spine in ax.spines.values():
        spine.set_color("#7C91AB")
    cax = fig.add_axes((0.858, 0.216, 0.026, 0.756))
    cb = fig.colorbar(shaded, cax=cax, ticks=[-limit, 0, limit], format="%.2f")
    cb.ax.tick_params(colors="#C3D4E8", labelsize=tick_size, length=2 * scale)
    cb.outline.set_edgecolor("#7C91AB")

    canvas.draw()
    area = ax.get_window_extent()
    project = PlotProjection(left + area.x0, top + height - area.y1,
                             area.width, area.height, x_limit, y_limit)
    return Image.fromarray(np.asarray(canvas.buffer_rgba()).copy()), project


class HUDRenderer:
    def __init__(self, data: AnimationData, size: tuple[int, int]):
        self.data = data
        self.scale = size[0] / 1280
        self.fonts: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

        cars = (data.drafting.leader, data.drafting.follower)
        self.drive_scale = max(car.power_limit_kw for car in cars)
        self.brake_scale = max(50.0, 50 * math.ceil(max(
            np.max(car.channels["braking_power_kw"]) for car in cars
        ) / 50))
        self.steer_scale = max(1.0, math.ceil(max(
            np.max(np.abs(car.channels["steering_angle_deg"])) for car in cars
        )))
        traces = _traces(data)
        plot_image, plot_projection = _contour_panel(
            data.drafting_map, traces, self._rect(PLOT_BOX), self.scale,
        )
        self.traces = [
            MapTrace(trace.label, trace.colour, plot_projection.project(trace.points), trace.hollow)
            for trace in traces
        ]
        time = data.time_seconds
        dot_count = math.floor((time[-1] + TIME_TOLERANCE_SECONDS) / DOT_INTERVAL_SECONDS) + 1
        self.dot_times = np.arange(dot_count) * DOT_INTERVAL_SECONDS
        self.dot_positions = [
            np.column_stack([
                np.interp(self.dot_times, time, coordinate)
                for coordinate in trace.points.T
            ])
            for trace in self.traces
        ]

        track = data.track
        projection = _circuit_projection(track, self._rect((33, 57, 243, 150)))
        self.mini_points = [
            projection.project(car.position_m) for car in cars
        ]
        self.background = Image.new("RGBA", size)
        draw = ImageDraw.Draw(self.background)
        for box in (MINI_BOX, LEADER_BOX, FOLLOWER_BOX, CLOCK_BOX, MAP_BOX):
            draw.rounded_rectangle(self._rect(box), self._px(9), fill=PANEL,
                                   outline=OUTLINE, width=max(1, self._px(1)))

        self._text(draw, (34, 39), "DARLINGTON", 16, bold=True)
        for edge in (track.inner_edge_m, track.outer_edge_m):
            points = projection.project(edge)
            draw.line([tuple(pt) for pt in points], fill=(106, 128, 150),
                      width=max(1, self._px(1)))
        centre = projection.project(track.centreline_m)
        draw.line([tuple(pt) for pt in centre], fill=(219, 231, 249),
                  width=max(1, self._px(2)))
        start_line = projection.project(np.stack((track.inner_edge_m[0], track.outer_edge_m[0])))
        draw.line([tuple(pt) for pt in start_line], fill=(245, 248, 254),
                  width=max(1, self._px(2)))

        for box, label, colour in ((LEADER_BOX, "LEADER", LEADER),
                                   (FOLLOWER_BOX, "FOLLOWER", FOLLOWER)):
            x, y, _, _ = box
            draw.rounded_rectangle(self._rect((x + 13, y + 13, x + 18, y + 28)),
                                   self._px(2), fill=colour)
            self._text(draw, (x + 26, y + 20), label, 16, bold=True)
            for row, name in enumerate(("POWER", "BRAKE", "STEER")):
                self._text(draw, (x + 14, y + 49 + 29 * row), name, 12, colour=MUTED)

        self._text(draw, (804, 435), "DRAFTING", 17, bold=True)
        self._text(draw, (911, 435), "ΔC", 17, bold=True)
        self._text(draw, (936, 440), "D", 11, bold=True)
        self.background.alpha_composite(plot_image, dest=self._rect(PLOT_BOX)[:2])
        draw = ImageDraw.Draw(self.background)
        for i, trace in enumerate(traces):
            x, y = 810 + i * 108, 682
            self._marker(draw, (self._px(x), self._px(y)), trace.colour,
                         hollow=trace.hollow, radius=3)
            self._text(draw, (x + 10, y), trace.label, 12, colour=MUTED)

    def _px(self, value: float) -> int:
        return round(value * self.scale)

    def _rect(self, box: Rect) -> Rect:
        left, top, right, bottom = box
        return self._px(left), self._px(top), self._px(right), self._px(bottom)

    def _text(self, draw, point, text, size, *, colour=TEXT, anchor="lm", bold=False, mono=False):
        name = "DejaVuSansMono" if mono else "DejaVuSans-Bold" if bold else "DejaVuSans"
        key = name, self._px(size)
        if key not in self.fonts:
            self.fonts[key] = ImageFont.truetype(str(FONT_DIR / f"{name}.ttf"), key[1])
        draw.text(tuple(self._px(value) for value in point), text, font=self.fonts[key],
                  fill=colour, anchor=anchor)

    def _marker(self, draw, point, colour, *, hollow=False, radius=5):
        x, y = point
        size = self._px(radius)
        padding = max(1, self._px(2))
        outer = (x - size - padding, y - size - padding, x + size + padding, y + size + padding)
        inner = (x - size, y - size, x + size, y + size)
        if hollow:
            draw.ellipse(outer, outline=HALO, width=2 * padding)
            draw.ellipse(inner, outline=colour, width=padding)
        else:
            draw.ellipse(outer, fill=HALO)
            draw.ellipse(inner, fill=colour)

    def _gauges(self, draw, frame: int, car: CarData, box: Rect, colour: Colour):
        channels = car.channels
        drive = float(channels["output_power_kw"][frame])
        brake = float(channels["braking_power_kw"][frame])
        angle = round(float(channels["steering_angle_deg"][frame]), 1) or 0.0
        rows = (
            (drive / self.drive_scale, f"{drive:.1f} kW", False),
            (brake / self.brake_scale, f"{abs(brake):.1f} kW", False),
            (angle / self.steer_scale, f"{angle:+.1f}°", True),
        )
        x, top, right, _ = box
        for row, (fraction, value, signed) in enumerate(rows):
            y = top + 49 + row * 29
            left, end = x + 82, x + 143
            draw.rectangle(self._rect((left, y - 3, end, y + 3)), fill=GAUGE)
            origin = (left + end) / 2 if signed else left
            fraction = min(1.0, max(-1.0 if signed else 0.0, fraction))
            stop = origin + (end - origin) * fraction
            if stop != origin:
                draw.rectangle(self._rect((min(origin, stop), y - 3, max(origin, stop), y + 3)),
                               fill=colour)
            if signed:
                draw.line([self._px(origin), self._px(y - 5), self._px(origin), self._px(y + 5)],
                          fill=MUTED, width=max(1, self._px(1)))
            self._text(draw, (right - 13, y), value, 14, anchor="rm", mono=True)

    def _trail(self, draw, trace: MapTrace, frame: int):
        points = trace.points[:frame + 1]
        if len(points) < 2:
            return
        width = max(1, self._px(2 if trace.hollow else 3))
        if not trace.hollow:
            draw.line([tuple(point) for point in points], fill=trace.colour, width=width)
            return

        dash = max(1, self._px(5))
        phase = 0.0
        for a, b in zip(points[:-1], points[1:], strict=True):
            direction = b - a
            distance = float(np.hypot(*direction))
            if distance < 1e-6:
                continue
            position = -phase
            # Pixel spacing keeps the dashes independent of sample density.
            while position < distance:
                lo, hi = max(0.0, position), min(distance, position + dash)
                if lo < hi:
                    p = a + direction * (lo / distance)
                    q = a + direction * (hi / distance)
                    draw.line([tuple(p), tuple(q)], fill=trace.colour, width=width)
                position += 2 * dash
            phase = (phase + distance) % (2 * dash)

    def _history_dots(self, draw, trace: MapTrace, points: Points):
        radius = max(1, self._px(2.5))
        for x, y in points:
            circle = (x - radius, y - radius, x + radius, y + radius)
            if trace.hollow:
                draw.ellipse(circle, fill=HALO, outline=trace.colour, width=max(1, self._px(1)))
            else:
                draw.ellipse(circle, fill=trace.colour)

    def render(self, frame: int) -> Image.Image:
        """Render a zero-based HDF5 sample to a full-size RGBA image."""
        image = self.background.copy()
        draw = ImageDraw.Draw(image)
        time = self.data.time_seconds[frame]
        move = self.data.move_number[frame]
        self._text(draw, (575, 42), f"MOVE {move:02d} / {self.data.number_of_moves:02d}",
                   15, bold=True, anchor="mm")
        self._text(draw, (703, 42), f"{time:06.3f} s", 15, mono=True, anchor="mm")
        draw.line(self._rect((641, 31, 641, 53)), fill=OUTLINE, width=max(1, self._px(1)))
        self._gauges(draw, frame, self.data.drafting.leader, LEADER_BOX, LEADER)
        self._gauges(draw, frame, self.data.drafting.follower, FOLLOWER_BOX, FOLLOWER)
        leader_xy, follower_xy = (points[frame] for points in self.mini_points)
        nearby = float(np.hypot(*(leader_xy - follower_xy))) < self._px(10)
        self._marker(draw, leader_xy, LEADER, hollow=nearby, radius=7 if nearby else 4)
        self._marker(draw, follower_xy, FOLLOWER, radius=3 if nearby else 4)

        for trace in self.traces:
            self._trail(draw, trace, frame)
        visible_dots = int(np.searchsorted(
            self.dot_times, time + TIME_TOLERANCE_SECONDS, side="right",
        ))
        for trace, dots in zip(self.traces, self.dot_positions, strict=True):
            self._history_dots(draw, trace, dots[:visible_dots])
        for trace in self.traces:
            # A larger hollow ring remains legible when a ghost and solid car overlap.
            self._marker(draw, trace.points[frame], trace.colour, hollow=trace.hollow,
                         radius=7 if trace.hollow else 4)
        return image


def main() -> int:
    parser = argparse.ArgumentParser(description="Render transparent Darlington HUD PNG frames.")
    parser.add_argument("export", type=Path, help="MATLAB HDF5 export used by the replay.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for hud_####.png.")
    parser.add_argument("--start-frame", type=int, default=1, help="One-based first frame.")
    parser.add_argument("--end-frame", type=int, help="One-based last frame, inclusive.")
    parser.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), default=(1280, 720))
    args = parser.parse_args()
    width, height = args.size
    if width < 640 or height < 360 or width * 9 != height * 16:
        parser.error("--size must be 16:9 and at least 640 by 360.")

    try:
        data = load_animation(args.export)
        frame_count = len(data.time_seconds)
        end = frame_count if args.end_frame is None else args.end_frame
        if not 1 <= args.start_frame <= end <= frame_count:
            parser.error(f"Choose an inclusive frame range within 1–{frame_count}.")
        hud = HUDRenderer(data, (width, height))
        args.output.mkdir(parents=True, exist_ok=True)
        for frame in range(args.start_frame, end + 1):
            hud.render(frame - 1).save(args.output / f"hud_{frame:04d}.png", compress_level=3)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"Saved HUD frames {args.start_frame}–{end} at {data.frames_per_second:g} Hz to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
