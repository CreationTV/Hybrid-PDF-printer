"""GRBL Z-axis height / dwell calibration card generator (60 x 60 mm).

The card contains:

* a 50 x 50 mm reference square and a cross hair (XY scale + orthogonality);
* four groups of short strokes with ``G4 P0.05 / 0.10 / 0.15 / 0.25`` dwells
  to tune the start/stop ink flow of the pen;
* representative monoline glyphs ``工 机 J5=-90°`` to validate the real
  pen-down pressure.

The generated G-code is then reverse-parsed by :mod:`src.gcode_previewer` to
produce the paper render, tool-path diagnostic and interactive HTML replay.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .gcode_previewer import GCodePreviewer, GCodeSimulation
from .handwrite_engine import HandwritingEngine
from .models import (
    LayerBundle,
    MachineProfile,
    PipelineConfig,
    Point,
    Polyline,
    save_layers_json,
)

CARD_SIZE_MM = 60.0
FRAME_MIN_MM = 5.0
FRAME_MAX_MM = 55.0
DWELL_GROUPS: Tuple[Tuple[float, float], ...] = (
    (0.05, 9.0),
    (0.10, 13.0),
    (0.15, 17.0),
    (0.25, 21.0),
)


@dataclass
class CalibrationResult:
    gcode_path: Path
    stats_path: Path
    paper_png: Path
    toolpath_png: Path
    html_path: Path
    simulation: GCodeSimulation
    info: Dict[str, Any]
    layers: LayerBundle = None  # type: ignore[assignment]
    layers_path: Optional[Path] = None


def _fmt(value: float, digits: int) -> str:
    if abs(value) < 10 ** (-(digits + 1)):
        value = 0.0
    return f"{value:.{digits}f}"


class _Writer:
    def __init__(self, machine: MachineProfile):
        self.machine = machine
        self.digits = max(1, int(machine.decimal_places))
        self.lines: List[str] = []

    def fmt(self, value: float) -> str:
        return _fmt(value, self.digits)

    def raw(self, line: str) -> None:
        self.lines.append(line)

    def stroke(
        self,
        points: Sequence[Point],
        *,
        dwell_down: float,
        dwell_up: float,
        closed: bool = False,
        feed_rate: Optional[float] = None,
    ) -> None:
        if len(points) < 2:
            return
        machine = self.machine
        first_x, first_y = machine.map_point(points[0][0], points[0][1])
        self.raw(
            f"G0 X{self.fmt(first_x)} Y{self.fmt(first_y)} F{self.fmt(machine.rapid_rate)}"
        )
        self.raw(f"G1 Z{self.fmt(machine.z_down)} F{self.fmt(machine.z_speed)}")
        if machine.include_dwell and dwell_down > 0:
            self.raw(f"G4 P{self.fmt(dwell_down)}")
        feed = feed_rate if feed_rate is not None else machine.feed_rate
        for x, y in points[1:]:
            mx, my = machine.map_point(x, y)
            self.raw(f"G1 X{self.fmt(mx)} Y{self.fmt(my)} F{self.fmt(feed)}")
        if closed:
            x, y = points[0]
            last = points[-1]
            if abs(x - last[0]) > 1e-9 or abs(y - last[1]) > 1e-9:
                mx, my = machine.map_point(x, y)
                self.raw(f"G1 X{self.fmt(mx)} Y{self.fmt(my)} F{self.fmt(feed)}")
        self.raw(f"G0 Z{self.fmt(machine.z_up)}")
        if machine.include_dwell and dwell_up > 0:
            self.raw(f"G4 P{self.fmt(dwell_up)}")


def _handwriting_polylines(config: PipelineConfig, card_text: str) -> Tuple[List[Polyline], List[str]]:
    """Return the card's handwritten glyph strokes plus any missing characters."""
    engine = HandwritingEngine(config.handwriting, config.fonts)
    try:
        polylines: List[Polyline] = []
        missing: List[str] = []

        layout = engine.layout_text(
            card_text,
            origin=(7.5, 51.0),
            font_size_mm=6.6,
            bbox=(6.0, 42.0, 54.0, 54.0),
            seed=20240601,
        )
        polylines.extend(layout.polylines)
        missing.extend(layout.missing_chars)

        for delay, y in DWELL_GROUPS:
            label = f"P{delay:.2f}"
            label_layout = engine.layout_text(
                label,
                origin=(41.0, y + 1.1),
                font_size_mm=2.9,
                bbox=(39.5, y - 3.0, 54.0, y + 2.0),
                seed=20240602,
            )
            polylines.extend(label_layout.polylines)
            missing.extend(label_layout.missing_chars)
        return polylines, sorted(set(missing))
    finally:
        engine.close()


def build_calibration_card(
    machine: MachineProfile,
    output_dir: str | Path,
    *,
    pipeline_config: Optional[PipelineConfig] = None,
    previewer: Optional[GCodePreviewer] = None,
) -> CalibrationResult:
    """Write ``calibration_card.gcode`` and all preview artefacts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = pipeline_config or PipelineConfig.load()
    writer = _Writer(machine)

    writer.raw("; GRBL Z-axis calibration card - 60 x 60 mm")
    writer.raw("; Frame: 50 x 50 mm, cross hair: 30 x 14 mm at (30,32)")
    writer.raw("; Dwell groups: G4 P0.05 / 0.10 / 0.15 / 0.25 s")
    writer.raw("; Glyphs: 工 机 J5=-90° (validates pen pressure)")
    writer.raw(
        f"; Machine: bed={machine.bed_width_mm}x{machine.bed_height_mm}mm "
        f"z_up={machine.z_up} z_down={machine.z_down} z_speed={machine.z_speed} "
        f"feed={machine.feed_rate}"
    )
    writer.raw(f"; Axes: {machine.axis_status}")
    writer.raw("G21")
    writer.raw("G90")
    writer.raw(f"G0 Z{writer.fmt(machine.z_up)}")

    # Page-space polylines are retained so ``/api/job/remap_axes`` can rebuild
    # this card for another origin / flip without regenerating the glyphs.
    vector_layers: List[Polyline] = []
    text_layers: List[Polyline] = []

    # 50 x 50 reference frame.
    writer.raw("; Layer: frame")
    frame = [
        (FRAME_MIN_MM, FRAME_MIN_MM),
        (FRAME_MAX_MM, FRAME_MIN_MM),
        (FRAME_MAX_MM, FRAME_MAX_MM),
        (FRAME_MIN_MM, FRAME_MAX_MM),
        (FRAME_MIN_MM, FRAME_MIN_MM),
    ]
    writer.stroke(
        frame,
        dwell_down=machine.dwell_down_sec,
        dwell_up=machine.dwell_up_sec,
    )
    vector_layers.append(Polyline(points=frame, closed=True, layer="vector"))

    # Orthogonality cross hair (kept clear of the handwriting band).
    writer.raw("; Layer: crosshair")
    writer.stroke(
        [(15.0, 32.0), (45.0, 32.0)],
        dwell_down=machine.dwell_down_sec,
        dwell_up=machine.dwell_up_sec,
    )
    writer.stroke(
        [(30.0, 24.5), (30.0, 39.5)],
        dwell_down=machine.dwell_down_sec,
        dwell_up=machine.dwell_up_sec,
    )
    vector_layers.append(Polyline(points=[(15.0, 32.0), (45.0, 32.0)], layer="vector"))
    vector_layers.append(Polyline(points=[(30.0, 24.5), (30.0, 39.5)], layer="vector"))

    # Four dwell groups, two strokes each.
    group_info: List[Dict[str, Any]] = []
    for delay, y in DWELL_GROUPS:
        writer.raw(f"; Layer: dwell_{int(round(delay * 1000)):03d}ms")
        for start_x, end_x in ((8.0, 21.0), (24.0, 37.0)):
            writer.stroke(
                [(start_x, y), (end_x, y)],
                dwell_down=delay,
                dwell_up=min(delay, machine.dwell_up_sec if delay >= 0.10 else 0.05),
            )
            vector_layers.append(
                Polyline(points=[(start_x, y), (end_x, y)], layer="vector")
            )
        group_info.append({"dwell_down_sec": delay, "y_mm": y, "strokes": 2})

    # Handwriting validation glyphs and dwell labels.
    writer.raw("; Layer: handwriting")
    polylines, missing = _handwriting_polylines(config, "工 机 J5=-90°")
    for polyline in polylines:
        writer.stroke(
            polyline.points,
            dwell_down=machine.dwell_down_sec,
            dwell_up=machine.dwell_up_sec,
            closed=polyline.closed,
        )
        text_layers.append(
            Polyline(points=list(polyline.points), closed=polyline.closed, layer="text")
        )

    writer.raw(f"G0 Z{writer.fmt(machine.z_up)}")
    if machine.park_at_origin:
        writer.raw("G0 X0.000 Y0.000")
    writer.raw("M2")
    writer.raw("")

    gcode_path = output_dir / "calibration_card.gcode"
    gcode_path.write_text("\n".join(writer.lines), encoding="utf-8", newline="\n")

    layers = LayerBundle(vector=vector_layers, text=text_layers)
    layers_path = save_layers_json(
        layers,
        output_dir / "calibration_card_layers.json",
        extra={
            "width_mm": CARD_SIZE_MM,
            "height_mm": CARD_SIZE_MM,
            "page": 1,
            "label": "calibration_card",
        },
    )

    previewer = previewer or GCodePreviewer(machine)
    sim = previewer.simulate(
        gcode_path, page_width_mm=CARD_SIZE_MM, page_height_mm=CARD_SIZE_MM
    )
    paths = previewer.render_all(
        sim,
        output_dir,
        stem="calibration_card",
        write_overlay=False,
        write_html=True,
    )
    stats_path = output_dir / "calibration_card_stats.json"
    info: Dict[str, Any] = {
        "card_size_mm": CARD_SIZE_MM,
        "frame_mm": FRAME_MAX_MM - FRAME_MIN_MM,
        "frame_origin_mm": [FRAME_MIN_MM, FRAME_MIN_MM],
        "crosshair_center_mm": [30.0, 32.0],
        "dwell_groups": group_info,
        "handwriting_text": "工 机 J5=-90°",
        "axis_status": machine.axis_status,
        "flip_x": bool(machine.flip_x),
        "flip_y": bool(machine.flip_y),
        "swap_xy": bool(machine.swap_xy),
        "missing_chars": missing,
        "metrics": sim.metrics,
        "files": {
            "gcode": str(gcode_path),
            "paper_png": str(paths["paper"]),
            "toolpath_png": str(paths["toolpath"]),
            "html": str(paths["html"]),
            "stats": str(stats_path),
            "layers": str(layers_path),
        },
    }
    stats_path.write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return CalibrationResult(
        gcode_path=gcode_path,
        stats_path=stats_path,
        paper_png=paths["paper"],
        toolpath_png=paths["toolpath"],
        html_path=paths["html"],
        simulation=sim,
        info=info,
        layers=layers,
        layers_path=layers_path,
    )


__all__ = [
    "CARD_SIZE_MM",
    "DWELL_GROUPS",
    "CalibrationResult",
    "build_calibration_card",
]
