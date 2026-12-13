"""G-code level pre-print preview simulator for the GRBL pen plotter.

The previewer deliberately *reverse-parses the final ``.gcode`` file* instead of
re-using the intermediate SVG / polyline layers.  Everything that is drawn on
the paper preview is therefore exactly what the machine will execute, including
mistakes such as a missing pen-lift (which shows up as a real ink line).

Supported G-code state machine
------------------------------
``G0`` / ``G1`` / ``G90`` / ``G91`` / ``G20`` / ``G21`` / ``X`` / ``Y`` / ``Z``
/ ``F`` / ``G4 P``.  The pen-down decision is made *only* from the real-time Z
position and ``z_down_threshold = (z_up + z_down) / 2``.  Both machine
directions are supported (``z_down > z_up`` or ``z_down < z_up``).

Outputs
-------
* ``*_preview_paper.png``    – realistic A4 paper render of the ink.
* ``*_preview_overlay.png``  – faded source PDF page + real ink overlay.
* ``*_preview_toolpath.png`` – diagnostic tool-path with travel and warnings.
* ``*_preview.html``         – standalone interactive replay (no CDN).
"""

from __future__ import annotations

import base64
import gzip
import html
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .models import MachineProfile, Point, bbox_of_points, bbox_to_dict

try:  # Pillow is a project dependency, keep import failures diagnosable
    from PIL import Image, ImageDraw, ImageFont, ImageOps
except Exception as exc:  # pragma: no cover
    raise RuntimeError("Pillow is required for G-code preview rendering") from exc


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class MotionSegment:
    """One XY motion command extracted from the G-code stream."""

    start_xy: Point
    end_xy: Point
    pen_down: bool
    line_no: int
    raw_cmd: str
    out_of_bounds: bool
    duration_sec: float
    layer_hint: str
    motion: str = "G1"
    feed_mm_min: float = 0.0
    start_machine: Point = (0.0, 0.0)
    end_machine: Point = (0.0, 0.0)
    z_at_start: float = 0.0

    @property
    def length_mm(self) -> float:
        return math.hypot(
            self.end_xy[0] - self.start_xy[0], self.end_xy[1] - self.start_xy[1]
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_xy": [round(self.start_xy[0], 4), round(self.start_xy[1], 4)],
            "end_xy": [round(self.end_xy[0], 4), round(self.end_xy[1], 4)],
            "pen_down": bool(self.pen_down),
            "line_no": int(self.line_no),
            "raw_cmd": self.raw_cmd,
            "out_of_bounds": bool(self.out_of_bounds),
            "duration_sec": round(self.duration_sec, 6),
            "layer_hint": self.layer_hint,
            "motion": self.motion,
            "feed_mm_min": round(self.feed_mm_min, 3),
            "length_mm": round(self.length_mm, 4),
        }


@dataclass
class GCodeSimulation:
    """Result of reverse-parsing and replaying one ``.gcode`` file."""

    source_path: Path
    machine: MachineProfile
    segments: List[MotionSegment]
    metrics: Dict[str, Any]
    gcode_lines: int
    page_width_mm: float
    page_height_mm: float
    z_down_threshold: float
    lower_is_down: bool
    pdf_path: Optional[Path] = None
    pdf_page: Optional[int] = None

    # -- convenience -------------------------------------------------------
    @property
    def total_time_sec(self) -> float:
        return float(self.metrics["estimated_time_sec"])

    def pen_segments(self) -> List[MotionSegment]:
        return [segment for segment in self.segments if segment.pen_down]

    def travel_segments(self) -> List[MotionSegment]:
        return [segment for segment in self.segments if not segment.pen_down]

    @property
    def ink_bounds(self) -> Dict[str, float]:
        """Page-space bounds of real pen-down ink (never (0,0) travel)."""

        return dict(self.metrics.get("ink_bounds") or {})

    @property
    def bounds_xy(self) -> Dict[str, float]:
        """Backwards-compatible alias for every reverse-parsed XY point."""

        return dict(self.metrics.get("bounds_xy") or {})


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
_WORD_RE = re.compile(
    r"([A-Za-z])\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)
_LAYER_RE = re.compile(r";\s*Layer:\s*([A-Za-z_][A-Za-z0-9_]*)", re.IGNORECASE)
_PAREN_COMMENT_RE = re.compile(r"\([^)]*\)")


def pen_is_down(z: float, machine: MachineProfile, epsilon: float = 1e-9) -> bool:
    """Return whether ``z`` is on the pen-down side of the mid threshold."""
    threshold = (float(machine.z_up) + float(machine.z_down)) / 2.0
    if abs(float(machine.z_down) - float(machine.z_up)) <= epsilon:
        return abs(z - machine.z_down) <= epsilon
    if float(machine.z_down) > float(machine.z_up):
        return z > threshold + epsilon
    return z < threshold - epsilon


def machine_to_page(machine: MachineProfile, mx: float, my: float) -> Point:
    """Invert :meth:`MachineProfile.map_point` back to physical page mm.

    Delegates to :meth:`MachineProfile.machine_to_page` so the transform order
    (swap -> flips -> origin mirror -> offsets) can never drift between the
    G-code generator and the previewer.
    """
    return machine.machine_to_page(mx, my)


def _fmt_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes, sec = divmod(seconds, 60.0)
    if minutes >= 60:
        hours, minutes = divmod(int(minutes), 60)
        return f"{hours}h{minutes:02d}m{sec:04.1f}s"
    return f"{int(minutes)}m{sec:04.1f}s"


def _fmt_bounds(bounds: Dict[str, float]) -> str:
    return (
        f"{bounds['min_x']:.1f},{bounds['min_y']:.1f} -> "
        f"{bounds['max_x']:.1f},{bounds['max_y']:.1f}"
    )


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------
_ORIGIN_REF_RE = re.compile(r";\s*OriginRef:\s*([A-Za-z0-9_-]+)", re.IGNORECASE)
_ORIGIN_BOX_RE = re.compile(
    r";\s*OriginBox:\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,"
    r"\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def parse_gcode_origin_metadata(text: str) -> Tuple[Optional[str], Optional[Tuple[float, float, float, float]]]:
    """Read optional ``; OriginRef`` and ``; OriginBox`` headers from G-code."""

    ref_match = _ORIGIN_REF_RE.search(text)
    box_match = _ORIGIN_BOX_RE.search(text)
    ref = ref_match.group(1).strip().lower() if ref_match else None
    box = (
        (
            float(box_match.group(1)),
            float(box_match.group(2)),
            float(box_match.group(3)),
            float(box_match.group(4)),
        )
        if box_match
        else None
    )
    return ref, box


def simulate_gcode(
    gcode_path: str | Path,
    machine: MachineProfile,
    *,
    page_width_mm: Optional[float] = None,
    page_height_mm: Optional[float] = None,
    pdf_path: Optional[str | Path] = None,
    pdf_page: Optional[int] = None,
) -> GCodeSimulation:
    """Reverse-parse ``gcode_path`` and replay it as real pen motion."""
    gcode_path = Path(gcode_path)
    text = gcode_path.read_text(encoding="utf-8", errors="replace")
    raw_lines = text.splitlines()

    header_ref, header_box = parse_gcode_origin_metadata(text[:4096])
    if machine.origin_box is None and header_box is not None and (
        machine.origin_reference == "ink_bounds" or header_ref == "ink_bounds"
    ):
        machine = machine.with_origin_box(header_box)
        if header_ref == "ink_bounds":
            machine.origin_reference = "ink_bounds"

    lower_is_down = float(machine.z_down) < float(machine.z_up)
    threshold = (float(machine.z_up) + float(machine.z_down)) / 2.0

    # Machine state ---------------------------------------------------------
    pos_m = (0.0, 0.0)  # machine mm, same initial cursor as GCodeGenerator
    z = float(machine.z_up)
    absolute = True
    inch_mode = False
    feed_mm_min = float(machine.feed_rate)
    layer_hint = "unknown"
    segments: List[MotionSegment] = []

    # Metrics ---------------------------------------------------------------
    total_time = 0.0
    pending_time = 0.0  # Z moves / dwells waiting for the next XY segment
    feed_sec = rapid_sec = z_sec = dwell_sec = 0.0
    pen_down_mm = travel_mm = 0.0
    lift_count = 0
    prev_pen = pen_is_down(z, machine)
    out_of_bounds_count = 0
    machine_points: List[Point] = [(pos_m[0], pos_m[1])]
    z_values: List[float] = [z]
    ink_points: List[Point] = []

    for line_no, raw in enumerate(raw_lines, start=1):
        raw_cmd = raw.strip()
        layer_match = _LAYER_RE.search(raw)
        if layer_match:
            layer_hint = layer_match.group(1).lower()

        code = _PAREN_COMMENT_RE.sub("", raw)
        code = code.split(";", 1)[0]
        code = code.split("*", 1)[0].strip()
        if not code:
            continue
        words = [(letter.upper(), float(value)) for letter, value in _WORD_RE.findall(code)]
        if not words:
            continue

        g_values: List[int] = []
        for letter, value in words:
            if letter == "G":
                g_values.append(int(round(value)))

        # Modal unit / distance state --------------------------------------
        if 20 in g_values:
            inch_mode = True
        if 21 in g_values:
            inch_mode = False
        if 90 in g_values:
            absolute = True
        if 91 in g_values:
            absolute = False

        unit = 25.4 if inch_mode else 1.0

        # Feed word is modal.  G20 F is inch/min -> mm/min.
        for letter, value in words:
            if letter == "F":
                feed_mm_min = abs(value) * unit

        # G4 dwell ----------------------------------------------------------
        if 4 in g_values:
            dwell = 0.0
            for letter, value in words:
                if letter == "P":
                    dwell = max(0.0, value)
            if dwell > 0:
                total_time += dwell
                dwell_sec += dwell
                pending_time += dwell
            continue

        # Z-only and Z component of a motion --------------------------------
        has_xy_word = any(letter in ("X", "Y") for letter, _ in words)
        has_z_word = any(letter == "Z" for letter, _ in words)
        is_motion = 1 in g_values or 0 in g_values
        if not is_motion:
            # A pure G90/G91/G20/G21/F line has no motion.
            continue

        motion = "G0" if 0 in g_values and 1 not in g_values else "G1"
        target_m = list(pos_m)
        z_target = z
        if has_xy_word:
            for letter, value in words:
                if letter == "X":
                    target_m[0] = value * unit if absolute else target_m[0] + value * unit
                elif letter == "Y":
                    target_m[1] = value * unit if absolute else target_m[1] + value * unit
        if has_z_word:
            for letter, value in words:
                if letter == "Z":
                    z_target = value * unit if absolute else z + value * unit

        z_delta = abs(z_target - z)
        z_move_time = z_delta / machine.z_speed * 60.0 if machine.z_speed > 0 else 0.0
        if z_move_time > 0:
            total_time += z_move_time
            z_sec += z_move_time
            pending_time += z_move_time
            z_values.extend([z, z_target])
            z = z_target
        if not has_xy_word:
            # Pure Z move: update the real pen state, no ink segment.
            pen_now = pen_is_down(z, machine)
            if pen_now and not prev_pen:
                lift_count += 1
            prev_pen = pen_now
            pos_m = (target_m[0], target_m[1])
            machine_points.append((pos_m[0], pos_m[1]))
            continue

        # XY motion ---------------------------------------------------------
        start_m = (float(pos_m[0]), float(pos_m[1]))
        end_m = (float(target_m[0]), float(target_m[1]))
        distance = math.hypot(end_m[0] - start_m[0], end_m[1] - start_m[1])
        pen_down = pen_is_down(z, machine)
        if pen_down and not prev_pen:
            lift_count += 1
        prev_pen = pen_down

        rate = machine.rapid_rate if motion == "G0" else feed_mm_min
        if rate <= 0:
            rate = machine.rapid_rate if motion == "G0" else machine.feed_rate
        xy_time = distance / rate * 60.0 if rate > 0 else 0.0
        total_time += xy_time
        if pen_down:
            feed_sec += xy_time
            pen_down_mm += distance
        else:
            rapid_sec += xy_time
            travel_mm += distance

        start_page = machine_to_page(machine, start_m[0], start_m[1])
        end_page = machine_to_page(machine, end_m[0], end_m[1])
        inside = machine.is_inside(start_m[0], start_m[1]) and machine.is_inside(
            end_m[0], end_m[1]
        )
        if not inside:
            out_of_bounds_count += 1

        if distance > 1e-9:
            if pen_down:
                # Only real pen-down motion contributes to the text outline.
                ink_points.append(start_page)
                ink_points.append(end_page)
            segments.append(
                MotionSegment(
                    start_xy=start_page,
                    end_xy=end_page,
                    pen_down=pen_down,
                    line_no=line_no,
                    raw_cmd=raw_cmd,
                    out_of_bounds=not inside,
                    duration_sec=xy_time + pending_time,
                    layer_hint=layer_hint,
                    motion=motion,
                    feed_mm_min=rate,
                    start_machine=start_m,
                    end_machine=end_m,
                    z_at_start=z,
                )
            )
            pending_time = 0.0
        pos_m = end_m
        machine_points.append((pos_m[0], pos_m[1]))
        z_values.append(z)

    # Left-over dwell/Z time belongs to the tail of the last motion.
    if pending_time > 0 and segments:
        segments[-1].duration_sec += pending_time
        pending_time = 0.0

    # Bounds ---------------------------------------------------------------
    page_points = [machine_to_page(machine, x, y) for x, y in machine_points]
    if page_points:
        xs = [point[0] for point in page_points]
        ys = [point[1] for point in page_points]
        bounds_xy = {
            "min_x": round(min(xs), 4),
            "min_y": round(min(ys), 4),
            "max_x": round(max(xs), 4),
            "max_y": round(max(ys), 4),
        }
    else:
        bounds_xy = {"min_x": 0.0, "min_y": 0.0, "max_x": 0.0, "max_y": 0.0}
    bounds_z = {
        "min_z": round(min(z_values), 4) if z_values else round(z, 4),
        "max_z": round(max(z_values), 4) if z_values else round(z, 4),
    }
    machine_bounds = {
        "min_x": round(min(p[0] for p in machine_points), 4),
        "min_y": round(min(p[1] for p in machine_points), 4),
        "max_x": round(max(p[0] for p in machine_points), 4),
        "max_y": round(max(p[1] for p in machine_points), 4),
    }
    ink_bounds = bbox_to_dict(bbox_of_points(ink_points))

    pen_down_segments = sum(1 for segment in segments if segment.pen_down)
    travel_segments = len(segments) - pen_down_segments
    metrics: Dict[str, Any] = {
        "pen_down_mm": round(pen_down_mm, 4),
        "travel_mm": round(travel_mm, 4),
        "pen_lift_count": int(lift_count),
        "pen_down_segments": int(pen_down_segments),
        "travel_segments": int(travel_segments),
        "out_of_bounds_segments": int(out_of_bounds_count),
        "estimated_time_sec": round(total_time, 4),
        "bounds_xy": bounds_xy,
        # Legacy alias: older callers used ``metrics["bounds"]``.
        "bounds": bounds_xy,
        "ink_bounds": ink_bounds,
        "bounds_z": bounds_z,
        "bounds_machine": machine_bounds,
        "motion_segments": len(segments),
        "gcode_lines": len(raw_lines),
        "z_up": round(float(machine.z_up), 4),
        "z_down": round(float(machine.z_down), 4),
        "z_down_threshold": round(threshold, 4),
        "pen_down_side": "low" if lower_is_down else "high",
        "pen_down_rule": (
            f"z < {threshold:.3f} is pen-down"
            if lower_is_down
            else f"z > {threshold:.3f} is pen-down"
        ),
        "z_speed": round(float(machine.z_speed), 4),
        "feed_rate": round(float(machine.feed_rate), 4),
        "rapid_rate": round(float(machine.rapid_rate), 4),
        "estimated_time_breakdown": {
            "feed_sec": round(feed_sec, 4),
            "rapid_sec": round(rapid_sec, 4),
            "z_sec": round(z_sec, 4),
            "dwell_sec": round(dwell_sec, 4),
        },
        "out_of_bounds": bool(out_of_bounds_count),
        # Where the machine work-zero (G92 X0 Y0) sits on the paper.  This is
        # exactly the icon the tool-path / live canvases draw as a crosshair.
        "origin_machine_xy": [0.0, 0.0],
        "origin_page_xy": [
            round(float(machine.machine_to_page(0.0, 0.0)[0]), 4),
            round(float(machine.machine_to_page(0.0, 0.0)[1]), 4),
        ],
        "axis_status": machine.axis_status,
        "page_origin": machine.page_origin,
        "origin_reference": machine.origin_reference,
        "origin_box": (
            [round(float(v), 4) for v in machine.origin_box]
            if machine.origin_box is not None
            else None
        ),
        "flip_x": bool(machine.flip_x),
        "flip_y": bool(machine.flip_y),
        "swap_xy": bool(machine.swap_xy),
        "source_gcode": str(gcode_path),
    }

    width = float(page_width_mm if page_width_mm is not None else machine.bed_width_mm)
    height = float(page_height_mm if page_height_mm is not None else machine.bed_height_mm)
    return GCodeSimulation(
        source_path=gcode_path,
        machine=machine,
        segments=segments,
        metrics=metrics,
        gcode_lines=len(raw_lines),
        page_width_mm=width,
        page_height_mm=height,
        z_down_threshold=threshold,
        lower_is_down=lower_is_down,
        pdf_path=Path(pdf_path) if pdf_path else None,
        pdf_page=int(pdf_page) if pdf_page else None,
    )


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def _load_font(size: int, bold: bool = False):
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default()
    except Exception:  # pragma: no cover
        return None


def _hex_rgb(color: str) -> Tuple[int, int, int]:
    color = color.lstrip("#")
    return tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _gradient_color(fraction: float) -> Tuple[int, int, int]:
    """Deep blue -> cyan -> emerald gradient."""
    fraction = max(0.0, min(1.0, float(fraction)))
    stops = [
        (0.0, (11, 42, 107)),    # #0B2A6B deep blue
        (0.5, (0, 167, 196)),    # #00A7C4 cyan
        (1.0, (0, 168, 107)),    # #00A86B emerald
    ]
    for index in range(len(stops) - 1):
        f0, c0 = stops[index]
        f1, c1 = stops[index + 1]
        if f0 <= fraction <= f1:
            t = (fraction - f0) / max(1e-12, f1 - f0)
            return tuple(int(round(c0[i] + (c1[i] - c0[i]) * t)) for i in range(3))  # type: ignore[return-value]
    return stops[-1][1]


def _dashed_line(
    draw: "ImageDraw.ImageDraw",
    start: Tuple[float, float],
    end: Tuple[float, float],
    fill: Any,
    width: int,
    dash: float = 12.0,
    gap: float = 8.0,
) -> None:
    x0, y0 = start
    x1, y1 = end
    total = math.hypot(x1 - x0, y1 - y0)
    if total <= 1e-9:
        return
    ux, uy = (x1 - x0) / total, (y1 - y0) / total
    cursor = 0.0
    while cursor < total:
        segment_end = min(total, cursor + dash)
        draw.line(
            [
                (x0 + ux * cursor, y0 + uy * cursor),
                (x0 + ux * segment_end, y0 + uy * segment_end),
            ],
            fill=fill,
            width=width,
        )
        cursor += dash + gap


def _draw_pen_line(
    draw: "ImageDraw.ImageDraw",
    start: Tuple[float, float],
    end: Tuple[float, float],
    fill: Any,
    width: int,
    rounded: bool = True,
) -> None:
    draw.line([start, end], fill=fill, width=width)
    if rounded and width > 2:
        radius = width / 2.0
        for x, y in (start, end):
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=fill)


def _render_paper(
    sim: GCodeSimulation,
    output_path: Path,
    *,
    dpi: int = 200,
    pen_width_mm: float = 0.45,
    ink_color: str = "#112244",
    supersample: int = 2,
) -> Path:
    """Realistic white-paper render at ``dpi`` (default A4 @ 200 DPI)."""
    ss = max(1, int(supersample))
    final_w = max(1, int(round(sim.page_width_mm / 25.4 * dpi)))
    final_h = max(1, int(round(sim.page_height_mm / 25.4 * dpi)))
    scale = dpi / 25.4 * ss
    width_px = final_w * ss
    height_px = final_h * ss
    image = Image.new("RGB", (width_px, height_px), "white")
    draw = ImageDraw.Draw(image)

    # 10 mm light grid, 50 mm slightly stronger, page boundary.
    grid_step = 10.0 * scale
    grid_color = (233, 235, 238)
    major_color = (214, 218, 224)
    x = 0.0
    while x <= sim.page_width_mm + 1e-6:
        color = major_color if abs((x / 10.0) % 5.0) < 1e-6 else grid_color
        draw.line([(x * scale, 0), (x * scale, height_px)], fill=color, width=max(1, supersample))
        x += 10.0
    y = 0.0
    while y <= sim.page_height_mm + 1e-6:
        color = major_color if abs((y / 10.0) % 5.0) < 1e-6 else grid_color
        draw.line([(0, y * scale), (width_px, y * scale)], fill=color, width=max(1, supersample))
        y += 10.0
    draw.rectangle(
        [0, 0, width_px - 1, height_px - 1],
        outline=(150, 155, 162),
        width=max(1, 2 * supersample),
    )

    ink = _hex_rgb(ink_color)
    line_width = max(1, int(round(pen_width_mm * scale)))
    for segment in sim.segments:
        if not segment.pen_down:
            continue
        _draw_pen_line(
            draw,
            (segment.start_xy[0] * scale, segment.start_xy[1] * scale),
            (segment.end_xy[0] * scale, segment.end_xy[1] * scale),
            ink,
            line_width,
        )

    if supersample > 1:
        image = image.resize((final_w, final_h), Image.LANCZOS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, "PNG", optimize=True)
    return output_path


def _render_overlay(
    sim: GCodeSimulation,
    output_path: Path,
    *,
    dpi: int = 200,
    pdf_path: Optional[str | Path] = None,
    pdf_page: Optional[int] = None,
    ink_color: str = "#0B5ED7",
) -> Path:
    """Faded original PDF page with the real G-code ink overlaid."""
    pdf_path = Path(pdf_path) if pdf_path else sim.pdf_path
    page_number = int(pdf_page or sim.pdf_page or 1)
    scale = dpi / 25.4
    width_px = max(1, int(round(sim.page_width_mm * scale)))
    height_px = max(1, int(round(sim.page_height_mm * scale)))

    if pdf_path and pdf_path.is_file():
        import fitz

        doc = fitz.open(str(pdf_path))
        try:
            page_index = max(0, min(len(doc) - 1, page_number - 1))
            page = doc[page_index]
            matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            base = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        finally:
            doc.close()
        if base.size != (width_px, height_px):
            base = base.resize((width_px, height_px), Image.LANCZOS)
        grey = ImageOps.grayscale(base).convert("RGB")
        image = Image.blend(Image.new("RGB", (width_px, height_px), "white"), grey, 0.25)
    else:
        image = Image.new("RGB", (width_px, height_px), "white")
        draw = ImageDraw.Draw(image)
        step = 10.0 * scale
        value = 0.0
        while value <= sim.page_width_mm:
            draw.line([(value * scale, 0), (value * scale, height_px)], fill=(236, 238, 241), width=1)
            value += 10.0
        value = 0.0
        while value <= sim.page_height_mm:
            draw.line([(0, value * scale), (width_px, value * scale)], fill=(236, 238, 241), width=1)
            value += 10.0

    draw = ImageDraw.Draw(image, "RGBA")
    ink = _hex_rgb(ink_color)
    line_width = max(1, int(round(0.5 * scale)))
    for segment in sim.segments:
        if not segment.pen_down:
            continue
        _draw_pen_line(
            draw,
            (segment.start_xy[0] * scale, segment.start_xy[1] * scale),
            (segment.end_xy[0] * scale, segment.end_xy[1] * scale),
            ink + (235,),
            line_width,
        )

    # Page border + compact English legend (no CJK glyphs in raster previews).
    draw.rectangle(
        [0, 0, width_px - 1, height_px - 1], outline=(180, 184, 190), width=2
    )
    font = _load_font(max(14, int(scale * 1.8)), bold=True)
    legend = "G-CODE OVERLAY  |  ink #0B5ED7  |  faded source PDF @25%"
    if font is not None:
        box = draw.textbbox((0, 0), legend, font=font)
        pad = 10
        draw.rectangle(
            [18, 18, 18 + (box[2] - box[0]) + 2 * pad, 18 + (box[3] - box[1]) + 2 * pad],
            fill=(255, 255, 255, 220),
            outline=(180, 190, 205),
        )
        draw.text((18 + pad, 18 + pad), legend, fill=(20, 40, 80), font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, "PNG", optimize=True)
    return output_path


def _render_toolpath(
    sim: GCodeSimulation,
    output_path: Path,
    *,
    dpi: int = 200,
) -> Path:
    """Diagnostic tool-path drawing with travel, order gradient and OOB marks."""
    width_px = max(1200, int(round(sim.page_width_mm / 25.4 * dpi)))
    height_px = max(1600, int(round(sim.page_height_mm / 25.4 * dpi)))
    margin = 36

    pen_segments = [segment for segment in sim.segments if segment.pen_down]
    oob_segments = [segment for segment in sim.segments if segment.out_of_bounds]
    oob_count = sim.metrics["out_of_bounds_segments"]
    ink_bounds = sim.metrics.get("ink_bounds") or sim.metrics["bounds_xy"]
    metrics = [
        ("Pen Down (mm)", f"{sim.metrics['pen_down_mm']:.2f}"),
        ("Travel (mm)", f"{sim.metrics['travel_mm']:.2f}"),
        ("Lifts", f"{sim.metrics['pen_lift_count']}"),
        ("Est Time", _fmt_duration(sim.metrics["estimated_time_sec"])),
        ("Ink Bounds (mm)", _fmt_bounds(ink_bounds)),
        ("OOB Count", f"{oob_count}"),
        ("Axes", sim.metrics.get("axis_status", sim.machine.axis_status)),
    ]
    metric_rows = max(1, (len(metrics) + 2) // 3)
    header_h = 66 + 60 * metric_rows
    footer_h = 54

    image = Image.new("RGB", (width_px, height_px + header_h + footer_h), "#F4F5F7")
    draw = ImageDraw.Draw(image, "RGBA")

    # Header ---------------------------------------------------------------
    draw.rectangle([0, 0, width_px, header_h], fill=(18, 28, 48))
    draw.rectangle([0, header_h - 4, width_px, header_h], fill=(11, 94, 215))

    label_font = _load_font(17)
    value_font = _load_font(26, bold=True)
    for index, (label, value) in enumerate(metrics):
        row, col = divmod(index, 3)
        cell_w = width_px / 3.0
        x = col * cell_w + 28
        y = 22 + row * 60
        if label_font is not None:
            draw.text((x, y), label.upper(), fill=(150, 166, 190), font=label_font)
        if value_font is not None:
            color = (255, 92, 92) if (label == "OOB Count" and oob_count) else (240, 244, 250)
            draw.text((x, y + 23), value, fill=color, font=value_font)

    # Page area ------------------------------------------------------------
    content_top = header_h + margin
    content_height = height_px - content_top - margin
    content_width = width_px - 2 * margin
    scale = min(
        content_width / max(1e-9, sim.page_width_mm),
        content_height / max(1e-9, sim.page_height_mm),
    )
    page_w = sim.page_width_mm * scale
    page_h = sim.page_height_mm * scale
    origin_x = (width_px - page_w) / 2.0
    origin_y = content_top + (content_height - page_h) / 2.0

    draw.rectangle(
        [origin_x - 1, origin_y - 1, origin_x + page_w + 1, origin_y + page_h + 1],
        fill=(255, 255, 255, 255),
        outline=(170, 176, 184, 255),
        width=2,
    )

    # 10 mm grid inside the page.
    step_x = 10.0 * scale
    x = step_x
    while x < page_w - 1e-6:
        draw.line(
            [(origin_x + x, origin_y), (origin_x + x, origin_y + page_h)],
            fill=(236, 238, 242, 255),
            width=1,
        )
        x += step_x
    step_y = 10.0 * scale
    y = step_y
    while y < page_h - 1e-6:
        draw.line(
            [(origin_x, origin_y + y), (origin_x + page_w, origin_y + y)],
            fill=(236, 238, 242, 255),
            width=1,
        )
        y += step_y

    def transform(point: Point) -> Tuple[float, float]:
        return (origin_x + point[0] * scale, origin_y + point[1] * scale)

    # Travel moves: translucent dashed red.
    for segment in sim.segments:
        if segment.pen_down:
            continue
        _dashed_line(
            draw,
            transform(segment.start_xy),
            transform(segment.end_xy),
            (232, 84, 84, 120),
            max(1, int(round(0.35 * scale))),
            dash=max(5.0, 1.5 * scale),
            gap=max(4.0, 1.0 * scale),
        )

    # Ink segments: colour follows the writing order.
    total_pen = max(1, len(pen_segments))
    for order, segment in enumerate(pen_segments):
        color = _gradient_color(order / max(1, total_pen - 1))
        _draw_pen_line(
            draw,
            transform(segment.start_xy),
            transform(segment.end_xy),
            color + (255,),
            max(2, int(round(0.55 * scale))),
        )

    # Out-of-bounds warning segments.
    for segment in oob_segments:
        _draw_pen_line(
            draw,
            transform(segment.start_xy),
            transform(segment.end_xy),
            (255, 30, 30, 255),
            max(4, int(round(1.4 * scale))),
            rounded=False,
        )

    # Start (green circle) / end (orange square).
    if pen_segments:
        first = transform(pen_segments[0].start_xy)
        last = transform(pen_segments[-1].end_xy)
        radius = max(6, int(round(1.2 * scale)))
        draw.ellipse(
            [first[0] - radius, first[1] - radius, first[0] + radius, first[1] + radius],
            fill=(0, 176, 80, 255),
            outline=(255, 255, 255, 255),
            width=2,
        )
        draw.rectangle(
            [last[0] - radius, last[1] - radius, last[0] + radius, last[1] + radius],
            fill=(255, 140, 0, 255),
            outline=(255, 255, 255, 255),
            width=2,
        )

    # Origin crosshair: the *machine* (0,0) mapped back into page millimetres.
    # With the CNC model page_origin decides this corner, while flips / swap
    # only invert motor directions, so the marker must jump between all four
    # corners as the user changes the origin.
    origin_px = transform(sim.machine.machine_to_page(0.0, 0.0))
    ox_px = max(1.0, min(float(width_px - 2), float(origin_px[0])))
    oy_px = max(1.0, min(float(image.height - 2), float(origin_px[1])))
    arm = max(24, int(round(5.0 * scale)))
    red = (214, 30, 30, 255)
    halo = (255, 255, 255, 245)
    horizontal = [
        (max(2.0, ox_px - arm), oy_px),
        (min(float(width_px - 2), ox_px + arm), oy_px),
    ]
    vertical = [
        (ox_px, max(2.0, oy_px - arm)),
        (ox_px, min(float(image.height - 2), oy_px + arm)),
    ]
    draw.line(horizontal, fill=halo, width=9)
    draw.line(vertical, fill=halo, width=9)
    draw.line(horizontal, fill=red, width=4)
    draw.line(vertical, fill=red, width=4)
    draw.ellipse(
        [ox_px - 7, oy_px - 7, ox_px + 7, oy_px + 7],
        outline=red,
        width=3,
    )
    origin_font = _load_font(20, bold=True)
    if origin_font is not None:
        label_text = "ORIGIN (0,0)"
        bbox = draw.textbbox((0, 0), label_text, font=origin_font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        pad = 8
        box_w, box_h = text_w + 2 * pad, text_h + 2 * pad
        # Always place the label towards the page interior: left corners grow
        # right, right corners grow left, top corners grow down, etc.  Then
        # clamp it inside the bitmap so it can never be cropped.
        toward_right = ox_px < origin_x + page_w / 2.0
        toward_bottom = oy_px < origin_y + page_h / 2.0
        label_left = ox_px + arm + 10 if toward_right else ox_px - arm - 10 - box_w
        label_top = oy_px + arm + 10 if toward_bottom else oy_px - arm - 10 - box_h
        label_left = max(4.0, min(float(width_px) - box_w - 4.0, label_left))
        label_top = max(4.0, min(float(image.height) - box_h - 4.0, label_top))
        draw.rectangle(
            [label_left, label_top, label_left + box_w, label_top + box_h],
            fill=(255, 255, 255, 240),
            outline=red,
            width=2,
        )
        draw.text(
            (label_left + pad, label_top + pad - bbox[1]),
            label_text,
            fill=(190, 20, 20, 255),
            font=origin_font,
        )

    # Footer legend.
    legend_y = header_h + height_px + 14
    legend_font = _load_font(18)
    if legend_font is not None:
        draw.text(
            (28, legend_y),
            "INK: deep blue -> cyan -> green (writing order)   "
            "TRAVEL: dashed red   START: green circle   END: orange square   "
            "OOB: bright red   ORIGIN (0,0): red crosshair",
            fill=(55, 65, 82),
            font=legend_font,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, "PNG", optimize=True)
    return output_path


# ---------------------------------------------------------------------------
# Standalone HTML replay
# ---------------------------------------------------------------------------
_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{
  --bg:#eef1f5; --panel:#ffffff; --ink:#111a2b; --muted:#61708a;
  --line:#dbe2ec; --accent:#0b5ed7; --danger:#d92d20;
}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;background:var(--bg);color:var(--ink);
  font-family:"Microsoft YaHei","Segoe UI",system-ui,-apple-system,"PingFang SC",sans-serif;}
header{display:flex;align-items:center;justify-content:space-between;gap:16px;
  padding:14px 22px;background:linear-gradient(100deg,#101b30,#17325c 60%,#0b5ed7);
  color:#fff;box-shadow:0 4px 18px rgba(16,27,48,.25);position:relative;z-index:2}
header h1{margin:0;font-size:18px;letter-spacing:.5px;font-weight:700}
header .sub{font-size:12px;color:#c8d6f0;margin-top:3px}
.badges{display:flex;gap:8px;flex-wrap:wrap}
.badge{background:rgba(255,255,255,.13);border:1px solid rgba(255,255,255,.25);
  padding:5px 10px;border-radius:999px;font-size:12px;white-space:nowrap}
.badge.ok{background:rgba(0,176,80,.22);border-color:rgba(80,220,140,.5)}
.badge.warn{background:rgba(217,45,32,.28);border-color:rgba(255,120,110,.6)}
main{display:grid;grid-template-columns:minmax(0,1fr) 330px;gap:16px;
  padding:16px;height:calc(100vh - 70px);min-height:620px}
.stage{display:flex;flex-direction:column;gap:10px;min-width:0}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;
  box-shadow:0 8px 24px rgba(17,26,43,.06)}
.controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:10px 12px}
button{font:inherit;cursor:pointer;border:none;border-radius:9px;padding:8px 16px;
  background:var(--accent);color:#fff;font-weight:600;transition:.15s}
button:hover{filter:brightness(1.08)}
button.ghost{background:#eef3fb;color:#1b3a6b}
select{font:inherit;padding:7px 9px;border:1px solid var(--line);border-radius:8px;background:#fff}
label.chk{display:flex;align-items:center;gap:5px;font-size:13px;color:#34425c;
  cursor:pointer;user-select:none}
input[type=checkbox]{accent-color:var(--accent);width:15px;height:15px}
.canvas-wrap{position:relative;flex:1;min-height:380px;overflow:hidden;
  background:radial-gradient(circle at 50% 35%,#fbfcfe,#e8ecf3);
  border-radius:14px;border:1px solid var(--line);box-shadow:0 8px 24px rgba(17,26,43,.06)}
canvas{display:block;width:100%;height:100%;cursor:grab;touch-action:none}
canvas.dragging{cursor:grabbing}
.oob-banner{position:absolute;top:12px;left:12px;background:rgba(217,45,32,.95);
  color:#fff;padding:7px 12px;border-radius:8px;font-size:13px;font-weight:700;
  box-shadow:0 4px 12px rgba(217,45,32,.35)}
.timeline{display:flex;align-items:center;gap:12px;padding:8px 14px}
input[type=range]{flex:1;min-width:0;accent-color:var(--accent);height:22px}
#clock{font-variant-numeric:tabular-nums;font-size:13px;color:var(--muted);min-width:140px;text-align:right}
.live{display:flex;align-items:center;gap:10px;padding:9px 12px;font-size:13px;min-height:44px}
.pill{background:#eef3fb;color:#1b3a6b;padding:4px 9px;border-radius:7px;white-space:nowrap;font-weight:600}
#cmd{font-family:Consolas,"Cascadia Mono",monospace;background:#0f172a;color:#d6e4ff;
  padding:6px 10px;border-radius:7px;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.penind{display:flex;align-items:center;gap:5px;color:var(--muted);white-space:nowrap}
.penind i{width:9px;height:9px;border-radius:50%;background:#b5bfd0}
.penind.down i{background:#e0342a;box-shadow:0 0 0 3px rgba(224,52,42,.16)}
aside{display:flex;flex-direction:column;gap:12px;overflow:auto}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px;
  box-shadow:0 8px 24px rgba(17,26,43,.06)}
.card h2{margin:0 0 10px;font-size:14px;color:#26344d;letter-spacing:.3px}
dl{display:grid;grid-template-columns:1fr auto;gap:7px 10px;margin:0;font-size:13px}
dt{color:var(--muted)}
dd{margin:0;font-weight:700;font-variant-numeric:tabular-nums;text-align:right}
.legend{font-size:12px;color:#4a5a75;line-height:1.9}
.sw{display:inline-block;width:22px;height:4px;border-radius:2px;vertical-align:middle;margin-right:7px}
footer{padding:0 22px 12px;color:#7b889e;font-size:12px}
@media(max-width:980px){
  header{flex-wrap:wrap;gap:8px;padding:12px 14px}
  header > div,.card,dd{min-width:0;overflow-wrap:anywhere}
  .badge{white-space:normal;max-width:100%}
  main{grid-template-columns:minmax(0,1fr);height:auto;padding:8px}
  .canvas-wrap{height:58vh}
  aside{flex-direction:row;flex-wrap:wrap}
  .card{flex:1 1 260px}
}
/* The workbench already supplies a page picker, title and file actions. */
.embedded header{display:none}
.embedded main{grid-template-columns:minmax(0,1fr);grid-template-rows:auto auto;
  padding:8px;gap:8px;height:auto;min-height:0}
.embedded .stage{gap:6px;height:calc(100dvh - 16px);min-height:320px}
.embedded .canvas-wrap{min-height:142px}
.embedded aside{flex-direction:row;flex-wrap:wrap;gap:8px}
.embedded .card{flex:1 1 260px}
.embedded .panel{padding:5px 8px;gap:8px;border-radius:8px}
.embedded .live{min-height:36px}
.embedded button,.embedded select{padding:5px 9px;font-size:13px}
@media(min-width:600px){
  /* Leave the workbench's bottom-right writing controls clear of the seek bar. */
  .embedded .timeline,.embedded .live{margin-right:222px}
}
@media(max-width:540px){
  .controls{gap:6px;padding:6px}
  label.chk{gap:2px;font-size:12px}
  .timeline,.live{padding:6px;gap:6px}
  #clock{min-width:0;font-size:12px}
  .embedded .controls{gap:4px 8px}
  .embedded .stage{min-height:350px}
}
@media(prefers-color-scheme:dark){
  :root.embedded{--bg:#0a0f15;--panel:#151c25;--ink:#e8eef7;--line:#26303d;--muted:#aebdd1}
  .embedded .chk,.embedded .legend,.embedded .card h2{color:var(--ink)}
  .embedded .canvas-wrap{background:#101824}
  .embedded .ghost,.embedded select,.embedded .pill{color:var(--ink);background:#29384c}
}
</style>
</head>
<body>
<header>
  <div>
    <h1>G-code 写前仿真 · 动态书写回放</h1>
    <div class="sub" id="subtitle"></div>
  </div>
  <div class="badges" id="badges"></div>
</header>
<main>
  <section class="stage">
    <div class="panel controls">
      <button id="play">▶ 播放</button>
      <button id="reset" class="ghost">⟲ 重置</button>
      <label class="chk">倍速
        <select id="speed">
          <option value="1">1x</option>
          <option value="5">5x</option>
          <option value="20">20x</option>
          <option value="50">50x</option>
          <option value="200">200x</option>
        </select>
      </label>
      <label class="chk"><input type="checkbox" id="chkTravel" checked> 空跑红虚线</label>
      <label class="chk"><input type="checkbox" id="chkPdf" checked> 原 PDF 底图</label>
      <label class="chk"><input type="checkbox" id="chkGrad" checked> 顺序渐变</label>
      <label class="chk"><input type="checkbox" id="chkGrid" checked> 网格</label>
    </div>
    <div class="canvas-wrap">
      <canvas id="cv"></canvas>
      <div id="oobBanner" class="oob-banner" hidden>⚠ 存在越界轨迹，请检查 OOB 段</div>
    </div>
    <div class="panel timeline">
      <input type="range" id="progress" aria-label="书写回放进度" min="0" max="1000" value="0" step="1">
      <span id="clock">0m00.0s / 0m00.0s</span>
    </div>
    <div class="panel live">
      <span class="pill">行 <b id="lineNo">-</b></span>
      <code id="cmd">等待播放…</code>
      <span class="penind" id="penInd"><i></i><span id="penState">抬笔</span></span>
    </div>
  </section>
  <aside>
    <div class="card">
      <h2>完整统计</h2>
      <dl id="stats"></dl>
    </div>
    <div class="card">
      <h2>Z 轴 / 运动参数</h2>
      <dl id="zstats"></dl>
    </div>
    <div class="card legend">
      <h2>图例</h2>
      <div><span class="sw" style="background:linear-gradient(90deg,#0b2a6b,#00a7c4,#00a86b)"></span>落笔轨迹（书写顺序渐变）</div>
      <div><span class="sw" style="background:#e85454"></span>抬笔空跑（虚线）</div>
      <div><span class="sw" style="background:#e0342a"></span>越界段警示</div>
      <div>滚轮缩放 · 鼠标拖拽平移 · 空格播放/暂停</div>
    </div>
  </aside>
</main>
<footer>本页面为单文件离线回放器：数据直接内嵌并经 gzip 压缩，无任何外部 CDN 依赖。</footer>
<script>
(function(){
  "use strict";
  document.documentElement.classList.toggle('embedded', window.self !== window.top);
  const DATA_B64 = "__PREVIEW_DATA__";
  const canvas = document.getElementById('cv');
  const ctx = canvas.getContext('2d');
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  let data = null, pdfImg = null;
  let view = {scale:1, ox:0, oy:0}, fit = {scale:1, ox:0, oy:0};
  let sim = 0, playing = false, speed = 1, lastTs = 0;
  let showTravel = true, showPdf = true, showGrad = true, showGrid = true;
  let dragging = false, dragStart = null, viewStart = null;
  let total = 1, N = 0, downTotal = 1, penOrder = [];

  const $ = (id) => document.getElementById(id);

  function fmt(sec){
    sec = Math.max(0, sec||0);
    const m = Math.floor(sec/60), s = sec - m*60;
    return String(m) + "m" + (s<10?"0":"") + s.toFixed(1) + "s";
  }
  function esc(v){ return String(v==null?"":v); }

  async function decodePayload(b64){
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i=0;i<bin.length;i++) bytes[i] = bin.charCodeAt(i);
    if (!("DecompressionStream" in window)) {
      throw new Error("当前浏览器不支持 DecompressionStream，请使用 Edge / Chrome 最新版打开。");
    }
    const stream = new Response(bytes).body.pipeThrough(new DecompressionStream("gzip"));
    const buffer = await new Response(stream).arrayBuffer();
    return JSON.parse(new TextDecoder("utf-8").decode(buffer));
  }

  function computeFit(){
    const cw = canvas.clientWidth, ch = canvas.clientHeight;
    if (!data || cw < 10 || ch < 10) return;
    const pad = 26;
    const s = Math.min((cw-2*pad)/data.page.width_mm, (ch-2*pad)/data.page.height_mm);
    fit = {scale:s, ox:(cw - data.page.width_mm*s)/2, oy:(ch - data.page.height_mm*s)/2};
    view = {scale:fit.scale, ox:fit.ox, oy:fit.oy};
  }

  function resize(){
    const rect = canvas.parentElement.getBoundingClientRect();
    canvas.width = Math.max(2, Math.round(rect.width*dpr));
    canvas.height = Math.max(2, Math.round(rect.height*dpr));
    canvas.style.width = rect.width + "px";
    canvas.style.height = rect.height + "px";
    computeFit();
    draw();
  }

  function setTransform(){
    ctx.setTransform(dpr,0,0,dpr,0,0);
  }

  function findIndex(t){
    // Index of the segment currently being executed: first segment whose
    // cumulative end time is strictly greater than t.
    let lo = 0, hi = N-1, ans = N-1;
    while (lo <= hi) {
      const mid = (lo+hi) >> 1;
      if (data.segments[mid][6] > t) { ans = mid; hi = mid-1; }
      else lo = mid+1;
    }
    return ans;
  }

  function segColor(i){
    if (!showGrad) return "#112244";
    const f = downTotal <= 1 ? 0 : (penOrder[i] || 0) / (downTotal - 1);
    const hue = 228 - 78*f;
    return "hsl(" + hue.toFixed(1) + ",85%,34%)";
  }

  function draw(){
    if (!data) return;
    setTransform();
    const cw = canvas.clientWidth, ch = canvas.clientHeight;
    ctx.clearRect(0,0,cw,ch);
    ctx.fillStyle = "#eef1f5";
    ctx.fillRect(0,0,cw,ch);

    ctx.save();
    ctx.translate(view.ox, view.oy);
    ctx.scale(view.scale, view.scale);

    const W = data.page.width_mm, H = data.page.height_mm;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0,0,W,H);
    ctx.shadowColor = "rgba(20,30,50,.18)";
    ctx.shadowBlur = 10/view.scale;
    ctx.strokeStyle = "#c7cfdb";
    ctx.lineWidth = 1/view.scale;
    ctx.strokeRect(0,0,W,H);
    ctx.shadowBlur = 0;

    if (showPdf && pdfImg) {
      ctx.globalAlpha = 0.34;
      ctx.drawImage(pdfImg, 0, 0, W, H);
      ctx.globalAlpha = 1;
    }

    if (showGrid) {
      ctx.strokeStyle = "#e8ebf0";
      ctx.lineWidth = 1/view.scale;
      ctx.beginPath();
      for (let x=10;x<W;x+=10){ ctx.moveTo(x,0); ctx.lineTo(x,H); }
      for (let y=10;y<H;y+=10){ ctx.moveTo(0,y); ctx.lineTo(W,y); }
      ctx.stroke();
    }

    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    if (showTravel) {
      ctx.setLineDash([2.2/view.scale*2, 1.8/view.scale*2]);
      ctx.strokeStyle = "rgba(226,72,72,.55)";
      ctx.lineWidth = 0.28;
      ctx.beginPath();
      for (let i=0;i<N;i++){
        const s = data.segments[i];
        if (s[4]) continue;
        ctx.moveTo(s[0],s[1]); ctx.lineTo(s[2],s[3]);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    const idx = findIndex(sim);
    let curX = null, curY = null;
    ctx.lineWidth = data.pen_width_mm;
    for (let i=0;i<=idx;i++){
      const s = data.segments[i];
      const t0 = i === 0 ? 0 : data.segments[i-1][6];
      const dur = Math.max(1e-9, s[6]-t0);
      const f = (i === idx) ? Math.max(0, Math.min(1, (sim-t0)/dur)) : 1;
      const ex = s[0] + (s[2]-s[0])*f;
      const ey = s[1] + (s[3]-s[1])*f;
      if (i === idx) { curX = ex; curY = ey; }
      if (!s[4]) continue;
      ctx.strokeStyle = s[7] ? "#e0342a" : segColor(i);
      ctx.lineWidth = s[7] ? Math.max(0.8, data.pen_width_mm*2.4) : data.pen_width_mm;
      ctx.beginPath();
      ctx.moveTo(s[0],s[1]);
      ctx.lineTo(ex,ey);
      ctx.stroke();
    }
    if (curX !== null) {
      ctx.beginPath();
      ctx.arc(curX,curY,Math.max(0.85, 1.5/view.scale),0,Math.PI*2);
      ctx.fillStyle = "#e0342a";
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = Math.max(0.25, 0.5/view.scale);
      ctx.stroke();
    }

    ctx.restore();
  }

  function updateHud(){
    if (!data) return;
    const p = Math.max(0, Math.min(1, sim/total));
    $('progress').value = String(Math.round(p*1000));
    $('clock').textContent = fmt(sim) + " / " + fmt(total);
    const idx = findIndex(sim);
    if (idx >= 0) {
      const s = data.segments[idx];
      $('lineNo').textContent = String(s[5]);
      $('cmd').textContent = data.commands[s[9]] || "";
      const down = !!s[4];
      $('penInd').classList.toggle('down', down);
      $('penState').textContent = down ? "落笔" : "抬笔";
    } else {
      $('lineNo').textContent = "-";
      $('cmd').textContent = "等待播放…";
      $('penInd').classList.remove('down');
      $('penState').textContent = "抬笔";
    }
  }

  function tick(ts){
    if (playing){
      if (!lastTs) lastTs = ts;
      const dt = Math.min(0.25, (ts-lastTs)/1000);
      lastTs = ts;
      sim += dt*speed;
      if (sim >= total){ sim = total; playing = false; $('play').textContent = "▶ 播放"; }
      draw();
      updateHud();
    }
    requestAnimationFrame(tick);
  }

  function setStats(){
    const st = data.stats;
    const items = [
      ["落笔长度", st.pen_down_mm.toFixed(2) + " mm"],
      ["空跑长度", st.travel_mm.toFixed(2) + " mm"],
      ["抬笔次数", String(st.pen_lift_count)],
      ["落笔段数", String(st.pen_down_segments)],
      ["空跑段数", String(st.travel_segments)],
      ["预计耗时", fmt(st.estimated_time_sec)],
      ["越界段数", String(st.out_of_bounds_segments)],
      ["文字落笔边界", (st.ink_bounds ? st.ink_bounds.min_x.toFixed(1)+","+st.ink_bounds.min_y.toFixed(1)+" → "+
                    st.ink_bounds.max_x.toFixed(1)+","+st.ink_bounds.max_y.toFixed(1) : "—")],
      ["纸张范围", st.bounds_xy.min_x.toFixed(1)+","+st.bounds_xy.min_y.toFixed(1)+" → "+
                    st.bounds_xy.max_x.toFixed(1)+","+st.bounds_xy.max_y.toFixed(1)],
      ["Z 范围", st.bounds_z.min_z.toFixed(2)+" … "+st.bounds_z.max_z.toFixed(2)+" mm"],
      ["G-code 行数", String(st.gcode_lines)]
    ];
    $('stats').innerHTML = items.map(function(it){
      return "<dt>"+it[0]+"</dt><dd>"+esc(it[1])+"</dd>";
    }).join("");

    const z = [
      ["z_up", st.z_up.toFixed(3) + " mm"],
      ["z_down", st.z_down.toFixed(3) + " mm"],
      ["落笔阈值", st.z_down_threshold.toFixed(3) + " mm"],
      ["落笔判定", st.pen_down_rule],
      ["轴向状态", st.axis_status || ("FLIP: X=" + (st.flip_x?"ON":"OFF") +
        " Y=" + (st.flip_y?"ON":"OFF") + " | SWAP=" + (st.swap_xy?"ON":"OFF"))],
      ["Z 速度", st.z_speed.toFixed(0) + " mm/min"],
      ["绘制进给", st.feed_rate.toFixed(0) + " mm/min"],
      ["空跑速度", st.rapid_rate.toFixed(0) + " mm/min"]
    ];
    $('zstats').innerHTML = z.map(function(it){
      return "<dt>"+it[0]+"</dt><dd>"+esc(it[1])+"</dd>";
    }).join("");

    const badges = [
      ["笔宽 " + data.pen_width_mm + " mm", ""],
      ["共 " + N + " 段运动", ""],
      ["总时长 " + fmt(total), ""],
      [st.axis_status || "FLIP: X=OFF Y=OFF | SWAP=OFF",
        (st.flip_x || st.flip_y || st.swap_xy) ? "warn" : ""]
    ];
    if (st.out_of_bounds) badges.push(["OOB " + st.out_of_bounds_segments, "warn"]);
    else badges.push(["无越界", "ok"]);
    $('badges').innerHTML = badges.map(function(b){
      return "<span class='badge " + b[1] + "'>" + esc(b[0]) + "</span>";
    }).join("");
    $('subtitle').textContent = data.title + " · " + data.page.width_mm + " × " + data.page.height_mm + " mm · " +
      (st.axis_status || "FLIP: X=OFF Y=OFF | SWAP=OFF");
    if (st.out_of_bounds) $('oobBanner').hidden = false;
  }

  function bind(){
    $('play').addEventListener('click', function(){
      if (!data) return;
      if (sim >= total){ sim = 0; }
      playing = !playing;
      lastTs = 0;
      this.textContent = playing ? "⏸ 暂停" : "▶ 播放";
      draw(); updateHud();
    });
    $('reset').addEventListener('click', function(){
      playing = false; sim = 0; lastTs = 0;
      $('play').textContent = "▶ 播放";
      view = {scale:fit.scale, ox:fit.ox, oy:fit.oy};
      draw(); updateHud();
    });
    $('speed').addEventListener('change', function(){ speed = parseFloat(this.value) || 1; });
    $('progress').addEventListener('input', function(){
      if (!data) return;
      playing = false; $('play').textContent = "▶ 播放";
      sim = total * (parseFloat(this.value)||0) / 1000;
      draw(); updateHud();
    });
    $('chkTravel').addEventListener('change', function(){ showTravel = this.checked; draw(); });
    $('chkPdf').addEventListener('change', function(){ showPdf = this.checked; draw(); });
    $('chkGrad').addEventListener('change', function(){ showGrad = this.checked; draw(); });
    $('chkGrid').addEventListener('change', function(){ showGrid = this.checked; draw(); });

    canvas.addEventListener('wheel', function(event){
      if (!data) return;
      event.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const mx = event.clientX - rect.left, my = event.clientY - rect.top;
      const wx = (mx - view.ox)/view.scale, wy = (my - view.oy)/view.scale;
      const factor = Math.exp(-event.deltaY * 0.0012);
      const next = Math.max(fit.scale*0.2, Math.min(fit.scale*24, view.scale*factor));
      view.scale = next;
      view.ox = mx - wx*next;
      view.oy = my - wy*next;
      draw();
    }, {passive:false});

    canvas.addEventListener('pointerdown', function(event){
      dragging = true; canvas.classList.add('dragging');
      dragStart = {x:event.clientX, y:event.clientY};
      viewStart = {ox:view.ox, oy:view.oy};
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener('pointermove', function(event){
      if (!dragging) return;
      view.ox = viewStart.ox + (event.clientX - dragStart.x);
      view.oy = viewStart.oy + (event.clientY - dragStart.y);
      draw();
    });
    function endDrag(event){
      if (!dragging) return;
      dragging = false; canvas.classList.remove('dragging');
      try { canvas.releasePointerCapture(event.pointerId); } catch (e) {}
    }
    canvas.addEventListener('pointerup', endDrag);
    canvas.addEventListener('pointercancel', endDrag);
    window.addEventListener('resize', resize);
    window.addEventListener('keydown', function(event){
      if (event.code === "Space" && event.target.tagName !== "INPUT" && event.target.tagName !== "SELECT"){
        event.preventDefault();
        $('play').click();
      }
    });
  }

  async function init(){
    bind();
    try {
      data = await decodePayload(DATA_B64);
    } catch (err) {
      $('cmd').textContent = "数据解码失败：" + err.message;
      return;
    }
    N = data.segments.length;
    total = Math.max(0.001, data.stats.estimated_time_sec);
    let order = 0;
    downTotal = 0;
    for (let i=0;i<N;i++){
      if (data.segments[i][4]) { penOrder[i] = downTotal; downTotal++; }
      else penOrder[i] = -1;
    }
    if (downTotal < 1) downTotal = 1;
    if (data.pdf_bg){
      pdfImg = new Image();
      pdfImg.onload = function(){ draw(); };
      pdfImg.src = "data:image/jpeg;base64," + data.pdf_bg;
    }
    setStats();
    resize();
    updateHud();
    requestAnimationFrame(tick);
  }

  init();
})();
</script>
</body>
</html>
"""


def _make_pdf_background(
    pdf_path: Path, page_number: int, width_mm: float, height_mm: float
) -> Optional[str]:
    """Render a low resolution faded-ish JPEG for embedding (base64)."""
    if not pdf_path.is_file():
        return None
    try:
        import fitz

        doc = fitz.open(str(pdf_path))
        try:
            page_index = max(0, min(len(doc) - 1, page_number - 1))
            page = doc[page_index]
            matrix = fitz.Matrix(110 / 72.0, 110 / 72.0)
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        finally:
            doc.close()
    except Exception:
        return None
    # Keep the aspect ratio of the G-code page; JPEG keeps the HTML small.
    target_w = max(320, int(round(width_mm / 25.4 * 110)))
    target_h = max(320, int(round(height_mm / 25.4 * 110)))
    if image.size != (target_w, target_h):
        image = image.resize((target_w, target_h), Image.LANCZOS)
    import io

    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=62, optimize=True, progressive=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _render_html(
    sim: GCodeSimulation,
    output_path: Path,
    *,
    title: str,
    pdf_path: Optional[str | Path] = None,
    pdf_page: Optional[int] = None,
    pen_width_mm: float = 0.45,
) -> Path:
    pdf = Path(pdf_path) if pdf_path else sim.pdf_path
    page_number = int(pdf_page or sim.pdf_page or 1)
    payload: Dict[str, Any] = {
        "title": title,
        "page": {
            "width_mm": round(sim.page_width_mm, 4),
            "height_mm": round(sim.page_height_mm, 4),
        },
        "stats": sim.metrics,
        "pen_width_mm": pen_width_mm,
        "layers": sorted({segment.layer_hint for segment in sim.segments}),
        "segments": [],
        "commands": [],
    }
    # Compact per-segment data + a command string table.  Time values are
    # cumulative end times so the browser can binary-search the play head.
    command_index: Dict[str, int] = {}
    layer_index = {name: index for index, name in enumerate(payload["layers"])}
    clock = 0.0
    for segment in sim.segments:
        clock += segment.duration_sec
        command = segment.raw_cmd
        if command not in command_index:
            command_index[command] = len(payload["commands"])
            payload["commands"].append(command)
        payload["segments"].append(
            [
                round(segment.start_xy[0], 3),
                round(segment.start_xy[1], 3),
                round(segment.end_xy[0], 3),
                round(segment.end_xy[1], 3),
                1 if segment.pen_down else 0,
                int(segment.line_no),
                round(clock, 4),
                1 if segment.out_of_bounds else 0,
                layer_index.get(segment.layer_hint, 0),
                command_index[command],
            ]
        )
    if payload["commands"] == []:
        payload["commands"].append("")
        payload["layers"].append("unknown")
    payload["pdf_bg"] = _make_pdf_background(
        pdf, page_number, sim.page_width_mm, sim.page_height_mm
    ) if pdf else None

    encoded = base64.b64encode(
        gzip.compress(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
            compresslevel=9,
        )
    ).decode("ascii")
    document = _HTML_TEMPLATE.replace("__TITLE__", html.escape(title)).replace(
        "__PREVIEW_DATA__", encoded
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
    return output_path


# ---------------------------------------------------------------------------
# Public facade
# ---------------------------------------------------------------------------
class GCodePreviewer:
    """Parse one G-code file and produce all pre-print preview artefacts."""

    def __init__(self, machine: MachineProfile, *, dpi: int = 200):
        self.machine = machine
        self.dpi = int(dpi)

    def simulate(
        self,
        gcode_path: str | Path,
        *,
        pdf_path: Optional[str | Path] = None,
        pdf_page: Optional[int] = None,
        page_width_mm: Optional[float] = None,
        page_height_mm: Optional[float] = None,
    ) -> GCodeSimulation:
        return simulate_gcode(
            gcode_path,
            self.machine,
            page_width_mm=page_width_mm,
            page_height_mm=page_height_mm,
            pdf_path=pdf_path,
            pdf_page=pdf_page,
        )

    def render_all(
        self,
        sim: GCodeSimulation,
        output_dir: str | Path,
        *,
        stem: Optional[str] = None,
        pdf_path: Optional[str | Path] = None,
        pdf_page: Optional[int] = None,
        write_overlay: bool = True,
        write_html: bool = True,
        pen_width_mm: float = 0.45,
    ) -> Dict[str, Path]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = stem or sim.source_path.stem
        paths: Dict[str, Path] = {}

        paths["paper"] = _render_paper(
            sim,
            output_dir / f"{stem}_preview_paper.png",
            dpi=self.dpi,
            pen_width_mm=pen_width_mm,
        )
        if write_overlay:
            paths["overlay"] = _render_overlay(
                sim,
                output_dir / f"{stem}_preview_overlay.png",
                dpi=self.dpi,
                pdf_path=pdf_path,
                pdf_page=pdf_page,
            )
        paths["toolpath"] = _render_toolpath(
            sim, output_dir / f"{stem}_preview_toolpath.png", dpi=self.dpi
        )
        if write_html:
            paths["html"] = _render_html(
                sim,
                output_dir / f"{stem}_preview.html",
                title=sim.source_path.name,
                pdf_path=pdf_path,
                pdf_page=pdf_page,
                pen_width_mm=pen_width_mm,
            )
        return paths

    def preview_file(
        self,
        gcode_path: str | Path,
        output_dir: str | Path,
        *,
        pdf_path: Optional[str | Path] = None,
        pdf_page: Optional[int] = None,
        stem: Optional[str] = None,
        page_width_mm: Optional[float] = None,
        page_height_mm: Optional[float] = None,
        write_overlay: bool = True,
        write_html: bool = True,
        write_stats: bool = True,
    ) -> Tuple[GCodeSimulation, Dict[str, Path]]:
        sim = self.simulate(
            gcode_path,
            pdf_path=pdf_path,
            pdf_page=pdf_page,
            page_width_mm=page_width_mm,
            page_height_mm=page_height_mm,
        )
        paths = self.render_all(
            sim,
            output_dir,
            stem=stem,
            pdf_path=pdf_path,
            pdf_page=pdf_page,
            write_overlay=write_overlay,
            write_html=write_html,
        )
        if write_stats:
            stats_path = Path(output_dir) / f"{stem or sim.source_path.stem}_sim_stats.json"
            stats_path.write_text(
                json.dumps(
                    {
                        "metrics": sim.metrics,
                        "segments": [segment.to_dict() for segment in sim.segments],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            paths["stats"] = stats_path
        return sim, paths


# ---------------------------------------------------------------------------
# index.html overview for a multi-page conversion
# ---------------------------------------------------------------------------
def build_preview_index(
    output_dir: str | Path,
    pages: Sequence[Dict[str, Any]],
    *,
    source_pdf: str = "",
    title: str = "Hybrid PDF Plotter · M3 写前预览总览",
) -> Path:
    """Create a single overview page linking every generated page preview."""
    output_dir = Path(output_dir)
    cards: List[str] = []
    rows: List[str] = []
    for page in pages:
        number = int(page["page"])
        # Calibration cards use ``calibration_card`` instead of ``page_01``;
        # honour an explicit label so the overview links stay valid.
        stem = str(page.get("label") or f"page_{number:02d}")
        stats = page.get("stats", {})
        oob = bool(stats.get("out_of_bounds") or stats.get("out_of_bounds_segments"))
        cards.append(
            f"""
      <article class="card{' oob' if oob else ''}">
        <div class="card-head">
          <h2>第 {number} 页</h2>
          <span class="tag {'bad' if oob else 'ok'}">{'含越界' if oob else '边界正常'}</span>
        </div>
        <div class="thumbs">
          <a href="{stem}_preview_paper.png" target="_blank">
            <img src="{stem}_preview_paper.png" alt="paper preview page {number}">
            <span>纸面成稿</span>
          </a>
          <a href="{stem}_preview_overlay.png" target="_blank">
            <img src="{stem}_preview_overlay.png" alt="pdf overlay page {number}" loading="lazy">
            <span>原 PDF 叠合</span>
          </a>
          <a href="{stem}_preview_toolpath.png" target="_blank">
            <img src="{stem}_preview_toolpath.png" alt="toolpath page {number}" loading="lazy">
            <span>刀路诊断</span>
          </a>
        </div>
        <div class="actions">
          <a class="btn primary" href="{stem}_preview.html" target="_blank">▶ 动态书写回放</a>
          <a class="btn" href="{stem}.gcode" download>下载 .gcode</a>
          <a class="btn" href="{stem}.svg" download>下载 .svg</a>
          <a class="btn" href="{stem}_stats.json" target="_blank">统计 JSON</a>
        </div>
      </article>"""
        )
        rows.append(
            f"""<tr>
          <td><a href="{stem}_preview.html" target="_blank">{number}</a></td>
          <td>{float(stats.get('pen_down_mm', stats.get('pen_down_length_mm', 0.0))):.2f}</td>
          <td>{float(stats.get('travel_mm', stats.get('travel_length_mm', 0.0))):.2f}</td>
          <td>{int(stats.get('pen_lift_count', 0))}</td>
          <td>{float(stats.get('estimated_time_sec', 0.0)):.1f}</td>
          <td>{int(stats.get('out_of_bounds_segments', 0))}</td>
        </tr>"""
        )

    document = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#eef1f5;color:#111a2b;
  font-family:"Microsoft YaHei","Segoe UI",system-ui,sans-serif}}
header{{padding:26px 30px;background:linear-gradient(100deg,#101b30,#17325c 60%,#0b5ed7);color:#fff}}
header h1{{margin:0 0 6px;font-size:24px}}
header p{{margin:0;color:#c9d7f1;font-size:13px;word-break:break-all}}
main{{max-width:1280px;margin:0 auto;padding:22px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:18px}}
.card{{background:#fff;border:1px solid #dbe2ec;border-radius:16px;padding:16px;
  box-shadow:0 10px 26px rgba(17,26,43,.07)}}
.card.oob{{border-color:#f0a7a2}}
.card-head{{display:flex;align-items:center;justify-content:space-between;margin-bottom:12px}}
.card h2{{margin:0;font-size:17px}}
.tag{{font-size:12px;padding:4px 10px;border-radius:999px;font-weight:700}}
.tag.ok{{background:#e6f7ee;color:#087443}}
.tag.bad{{background:#fde8e7;color:#b42318}}
.thumbs{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}}
.thumbs a{{display:block;text-decoration:none;color:#52617a;font-size:12px;text-align:center}}
.thumbs img{{width:100%;aspect-ratio:210/297;object-fit:cover;object-position:top;
  border:1px solid #dbe2ec;border-radius:8px;background:#f7f8fa}}
.thumbs span{{display:block;margin-top:5px}}
.actions{{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}}
.btn{{text-decoration:none;color:#1b3a6b;background:#eef3fb;padding:8px 12px;border-radius:8px;
  font-size:13px;font-weight:600}}
.btn.primary{{background:#0b5ed7;color:#fff}}
table{{width:100%;border-collapse:collapse;margin-top:20px;background:#fff;
  border-radius:12px;overflow:hidden;font-size:13px;box-shadow:0 8px 22px rgba(17,26,43,.06)}}
th,td{{padding:10px 14px;text-align:right;border-bottom:1px solid #edf0f5}}
th:first-child,td:first-child{{text-align:left}}
th{{background:#f6f8fc;color:#4a5a75;font-weight:600}}
.note{{margin-top:14px;font-size:12px;color:#6b7a92}}
</style>
</head>
<body>
<header>
  <h1>{html.escape(title)}</h1>
  <p>源文件：{html.escape(source_pdf or '—')} · 所有预览均由最终 .gcode 反解析生成 · 纯离线单文件回放</p>
</header>
<main>
  <div class="grid">{''.join(cards)}</div>
  <table>
    <thead><tr><th>页</th><th>落笔 mm</th><th>空跑 mm</th><th>抬笔</th><th>预计 s</th><th>越界段</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
  <p class="note">提示：点击任意图片可查看 200 DPI 原图；点击“动态书写回放”打开内嵌轨迹的交互式 HTML（支持 1x–200x 倍速、滚轮缩放、拖拽平移）。</p>
</main>
</body>
</html>
"""
    index_path = output_dir / "index.html"
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path.write_text(document, encoding="utf-8")
    return index_path


__all__ = [
    "GCodePreviewer",
    "GCodeSimulation",
    "MotionSegment",
    "build_preview_index",
    "machine_to_page",
    "pen_is_down",
    "simulate_gcode",
]
