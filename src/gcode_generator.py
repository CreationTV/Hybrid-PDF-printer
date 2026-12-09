"""GRBL Z-axis stepper pen-plotter G-code generator.

Every page -> machine coordinate decision is delegated to
:class:`src.models.MachineProfile` so the generator, previewer, sender and the
live axis re-mapping API can never disagree about origin / flips / swap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .models import (
    LayerBundle,
    MachineProfile,
    Point,
    Polyline,
    bbox_of_points,
    bbox_to_dict,
)


@dataclass
class _MappedPolyline:
    layer: str
    points: List[Point]
    closed: bool = False


class GCodeGenerator:
    def __init__(self, machine: MachineProfile):
        self.machine = machine

    # -- formatting --------------------------------------------------------
    def _fmt(self, value: float) -> str:
        digits = max(1, int(self.machine.decimal_places))
        if abs(value) < 10 ** (-(digits + 1)):
            value = 0.0
        return f"{value:.{digits}f}"

    # -- public ------------------------------------------------------------
    def generate(
        self,
        layers: LayerBundle,
        output_path: str | Path,
        source_pdf: str = "",
        page_number: int = 1,
        used_fonts: Optional[Sequence[str]] = None,
        extra_warnings: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        machine = self.machine
        mapped: List[_MappedPolyline] = []
        warnings: List[str] = list(extra_warnings or [])
        out_of_bounds_records: List[Dict[str, Any]] = []
        min_x = min_y = float("inf")
        max_x = max_y = float("-inf")
        ink_points: List[Point] = []

        raw_items: List[Tuple[str, Polyline]] = []
        ink_points: List[Point] = []
        for layer_name, polylines in layers.items():
            for polyline in polylines:
                if len(polyline.points) < 2:
                    continue
                # ``ink_bounds`` lives in *page* millimetres and only covers
                # real pen-down strokes -- never the (0,0) start / park point.
                ink_points.extend((float(x), float(y)) for x, y in polyline.points)
                raw_items.append((layer_name, polyline))

        ink_bbox = bbox_of_points(ink_points)
        content_scale = float(getattr(machine, "content_scale", 1.0) or 1.0)
        if abs(content_scale - 1.0) > 1e-9 and ink_bbox is not None:
            anchor_machine = (
                machine.with_origin_box(ink_bbox)
                if machine.origin_reference == "ink_bounds"
                else machine.with_origin_box(None)
            )
            ax, ay = anchor_machine.origin_offsets()
            scaled_items: List[Tuple[str, Polyline]] = []
            scaled_ink_points: List[Point] = []
            for layer_name, polyline in raw_items:
                pts = [
                    (ax + (float(x) - ax) * content_scale, ay + (float(y) - ay) * content_scale)
                    for x, y in polyline.points
                ]
                scaled_ink_points.extend(pts)
                scaled_items.append(
                    (
                        layer_name,
                        Polyline(
                            points=pts,
                            closed=polyline.closed,
                            layer=polyline.layer,
                            meta=dict(polyline.meta),
                        ),
                    )
                )
            raw_items = scaled_items
            ink_points = scaled_ink_points
            ink_bbox = bbox_of_points(ink_points)

        ink_bounds = bbox_to_dict(ink_bbox)
        eff_machine = (
            machine.with_origin_box(ink_bbox)
            if (machine.origin_reference == "ink_bounds" and ink_bbox is not None)
            else machine.with_origin_box(None)
        )

        for layer_name, polyline in raw_items:
            machine_points = [eff_machine.map_point(x, y) for x, y in polyline.points]
            for x, y in machine_points:
                min_x = min(min_x, x)
                max_x = max(max_x, x)
                min_y = min(min_y, y)
                max_y = max(max_y, y)
                if not eff_machine.is_inside(x, y):
                    if len(out_of_bounds_records) < 50:
                        out_of_bounds_records.append(
                            {
                                "layer": layer_name,
                                "x": round(x, 4),
                                "y": round(y, 4),
                            }
                        )
            mapped.append(
                _MappedPolyline(layer=layer_name, points=machine_points, closed=polyline.closed)
            )

        if not mapped:
            bounds = {"min_x": 0.0, "min_y": 0.0, "max_x": 0.0, "max_y": 0.0}
        else:
            bounds = {
                "min_x": round(min_x, 4),
                "min_y": round(min_y, 4),
                "max_x": round(max_x, 4),
                "max_y": round(max_y, 4),
            }
        out_of_bounds = bool(out_of_bounds_records)
        if out_of_bounds:
            soft = eff_machine.soft_limits()
            message = (
                f"G-code path exceeds the usable paper area "
                f"(machine soft limits [{soft[0]:.3f},{soft[2]:.3f}] x "
                f"[{soft[1]:.3f},{soft[3]:.3f}] mm after inverse mapping); "
                f"machine bounds={bounds}; first offenders={out_of_bounds_records[:5]}"
            )
            warnings.append(message)
            if eff_machine.strict_limits:
                raise ValueError(message)

        layer_stats: Dict[str, Dict[str, Any]] = {
            name: {"polylines": 0, "segments": 0, "pen_down_mm": 0.0}
            for name in LayerBundle.LAYER_NAMES
        }
        total_pen_down = 0.0
        total_segments = 0
        for item in mapped:
            stats = layer_stats.setdefault(
                item.layer, {"polylines": 0, "segments": 0, "pen_down_mm": 0.0}
            )
            stats["polylines"] += 1
            segment_count = max(0, len(item.points) - 1)
            if item.closed and item.points[0] != item.points[-1]:
                segment_count += 1
            stats["segments"] += segment_count
            length = _polyline_length(item.points, item.closed)
            stats["pen_down_mm"] += length
            total_pen_down += length
            total_segments += segment_count

        travel_length = 0.0
        cursor: Point = (0.0, 0.0)
        for item in mapped:
            target = item.points[0]
            travel_length += math.hypot(target[0] - cursor[0], target[1] - cursor[1])
            cursor = item.points[-1]
        if machine.park_at_origin:
            travel_length += math.hypot(cursor[0], cursor[1])

        lift_count = len(mapped)
        z_travel = abs(machine.z_down - machine.z_up)
        z_time = (
            lift_count * 2.0 * z_travel / machine.z_speed * 60.0
            if machine.z_speed > 0
            else 0.0
        )
        feed_time = total_pen_down / machine.feed_rate * 60.0 if machine.feed_rate > 0 else 0.0
        rapid_time = travel_length / machine.rapid_rate * 60.0 if machine.rapid_rate > 0 else 0.0
        dwell_time = 0.0
        if machine.include_dwell:
            dwell_time = lift_count * (max(0.0, machine.dwell_down_sec) + max(0.0, machine.dwell_up_sec))
        estimated_time = feed_time + rapid_time + z_time + dwell_time

        lines: List[str] = []
        if machine.include_header_comments:
            stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            lines.extend(
                [
                    "; Hybrid PDF Plotter - GRBL Z-axis pen plotter",
                    f"; Source PDF: {source_pdf}",
                    f"; Page: {page_number}",
                    f"; Fonts: {', '.join(used_fonts or []) or 'n/a'}",
                    f"; Generated: {stamp}",
                    (
                        f"; Machine: {machine.name} bed={machine.bed_width_mm}x"
                        f"{machine.bed_height_mm}mm z_up={machine.z_up} z_down={machine.z_down} "
                        f"z_speed={machine.z_speed} feed={machine.feed_rate} rapid={machine.rapid_rate}"
                    ),
                    (
                        f"; Dwell: down={machine.dwell_down_sec}s up={machine.dwell_up_sec}s "
                        f"flip_x={machine.flip_x} flip_y={machine.flip_y} "
                        f"swap_xy={machine.swap_xy}"
                    ),
                    f"; Axes: {eff_machine.axis_status}",
                    f"; OriginRef: {eff_machine.origin_reference}",
                    f"; ContentScale: {content_scale:.4f}",
                    *(
                        [
                            f"; OriginBox: {eff_machine.origin_box[0]:.4f},"
                            f"{eff_machine.origin_box[1]:.4f},"
                            f"{eff_machine.origin_box[2]:.4f},"
                            f"{eff_machine.origin_box[3]:.4f}"
                        ]
                        if eff_machine.origin_box is not None
                        else []
                    ),
                ]
            )
        lines.extend(["G21", "G90", f"G0 Z{self._fmt(machine.z_up)}"])

        for layer_name, _ in layers.items():
            layer_items = [item for item in mapped if item.layer == layer_name]
            if not layer_items:
                continue
            lines.append(f"; Layer: {layer_name} ({len(layer_items)} polylines)")
            for item in layer_items:
                first = item.points[0]
                lines.append(
                    f"G0 X{self._fmt(first[0])} Y{self._fmt(first[1])} F{self._fmt(machine.rapid_rate)}"
                )
                lines.append(f"G1 Z{self._fmt(machine.z_down)} F{self._fmt(machine.z_speed)}")
                if machine.include_dwell and machine.dwell_down_sec > 0:
                    lines.append(f"G4 P{self._fmt(machine.dwell_down_sec)}")
                for x, y in item.points[1:]:
                    lines.append(
                        f"G1 X{self._fmt(x)} Y{self._fmt(y)} F{self._fmt(machine.feed_rate)}"
                    )
                if item.closed and item.points[0] != item.points[-1]:
                    x, y = item.points[0]
                    lines.append(
                        f"G1 X{self._fmt(x)} Y{self._fmt(y)} F{self._fmt(machine.feed_rate)}"
                    )
                lines.append(f"G0 Z{self._fmt(machine.z_up)}")
                if machine.include_dwell and machine.dwell_up_sec > 0:
                    lines.append(f"G4 P{self._fmt(machine.dwell_up_sec)}")

        lines.append(f"G0 Z{self._fmt(machine.z_up)}")
        if machine.park_at_origin:
            lines.append("G0 X0.000 Y0.000")
        lines.append("M2")
        lines.append("")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write("\n".join(lines))

        stats: Dict[str, Any] = {
            "layers": layer_stats,
            "total_polylines": len(mapped),
            "total_segments": total_segments,
            "pen_down_length_mm": round(total_pen_down, 4),
            "travel_length_mm": round(travel_length, 4),
            "pen_lift_count": lift_count,
            "estimated_time_sec": round(estimated_time, 3),
            "estimated_time_breakdown": {
                "feed_sec": round(feed_time, 3),
                "rapid_sec": round(rapid_time, 3),
                "z_sec": round(z_time, 3),
                "dwell_sec": round(dwell_time, 3),
            },
            "bounds": bounds,
            "ink_bounds": ink_bounds,
            "out_of_bounds": out_of_bounds,
            "out_of_bounds_details": out_of_bounds_records,
            "warnings": warnings,
            "soft_limits": {
                "min_x": round(eff_machine.soft_limits()[0], 4),
                "min_y": round(eff_machine.soft_limits()[1], 4),
                "max_x": round(eff_machine.soft_limits()[2], 4),
                "max_y": round(eff_machine.soft_limits()[3], 4),
            },
            "axis_status": eff_machine.axis_status,
            "page_origin": eff_machine.page_origin,
            "origin_reference": eff_machine.origin_reference,
            "origin_box": (
                [round(float(v), 4) for v in eff_machine.origin_box]
                if eff_machine.origin_box is not None
                else None
            ),
            "origin_page_xy": [
                round(float(eff_machine.machine_to_page(0.0, 0.0)[0]), 4),
                round(float(eff_machine.machine_to_page(0.0, 0.0)[1]), 4),
            ],
            "content_scale": round(float(content_scale), 4),
            "flip_x": bool(eff_machine.flip_x),
            "flip_y": bool(eff_machine.flip_y),
            "swap_xy": bool(eff_machine.swap_xy),
            "gcode_path": str(output_path),
        }
        return stats


def _polyline_length(points: Sequence[Point], closed: bool) -> float:
    total = 0.0
    for index in range(len(points) - 1):
        total += math.hypot(
            points[index + 1][0] - points[index][0],
            points[index + 1][1] - points[index][1],
        )
    if closed and len(points) > 2 and points[0] != points[-1]:
        total += math.hypot(points[0][0] - points[-1][0], points[0][1] - points[-1][1])
    return total


def validate_bounds(polylines: Iterable[Polyline], machine: MachineProfile) -> Dict[str, Any]:
    """Standalone soft-limit check used by tests."""
    min_x = min_y = float("inf")
    max_x = max_y = float("-inf")
    offenders: List[Dict[str, float]] = []
    for polyline in polylines:
        for x, y in polyline.points:
            mx, my = machine.map_point(x, y)
            min_x, max_x = min(min_x, mx), max(max_x, mx)
            min_y, max_y = min(min_y, my), max(max_y, my)
            if not machine.is_inside(mx, my) and len(offenders) < 20:
                offenders.append({"x": mx, "y": my})
    if min_x == float("inf"):
        return {"out_of_bounds": False, "offenders": []}
    return {
        "out_of_bounds": bool(offenders),
        "bounds": {
            "min_x": min_x,
            "min_y": min_y,
            "max_x": max_x,
            "max_y": max_y,
        },
        "offenders": offenders,
    }
