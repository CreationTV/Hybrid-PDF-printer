"""Path post-processing: overlap dedupe, line merge, simplification, ordering,
and flat SVG export.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .models import LayerBundle, Point, Polyline, bbox_of_points
from .skeleton_utils import polyline_length, rdp

try:
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    cKDTree = None  # type: ignore


# ---------------------------------------------------------------------------
# Segment dedupe
# ---------------------------------------------------------------------------
@dataclass
class _SegmentGroup:
    anchor: Point
    direction: Point
    normal: Point
    offset: float
    t_min: float
    t_max: float
    key: Tuple[int, int]


def _canonical_segment(a: Point, b: Point) -> Optional[Tuple[Point, Point, Point, Point, float, float, float]]:
    if (a[0], a[1]) > (b[0], b[1]):
        a, b = b, a
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    length = math.hypot(dx, dy)
    if length <= 1e-9:
        return None
    ux, uy = dx / length, dy / length
    normal = (-uy, ux)
    offset = a[0] * normal[0] + a[1] * normal[1]
    angle = math.atan2(uy, ux)
    return a, (ux, uy), normal, offset, angle, length, 0.0


def dedupe_segments(
    polylines: Sequence[Polyline], tolerance: float = 0.08
) -> Tuple[List[Polyline], Dict[str, Any]]:
    """Merge coincident / collinear overlapping segments (tolerance mm)."""
    tolerance = max(1e-4, float(tolerance))
    before = 0
    groups: Dict[Tuple[int, int], List[_SegmentGroup]] = {}
    # Diagnostic: keep original segment length for reporting.
    original_length = 0.0
    duplicate_length = 0.0

    for polyline in polylines:
        for a, b in polyline.segments():
            if math.hypot(b[0] - a[0], b[1] - a[1]) <= 1e-9:
                continue
            canonical = _canonical_segment(a, b)
            if canonical is None:
                continue
            before += 1
            start, direction, normal, offset, angle, length, _ = canonical
            original_length += length
            angle_key = int(round(angle / 0.0025))
            offset_key = int(round(offset / tolerance))
            matched: Optional[_SegmentGroup] = None
            for da in (-1, 0, 1):
                for do in (-1, 0, 1):
                    for group in groups.get((angle_key + da, offset_key + do), ()):
                        dot = direction[0] * group.direction[0] + direction[1] * group.direction[1]
                        if abs(dot) < 0.9995:
                            continue
                        if abs((start[0] - group.anchor[0]) * group.normal[0]
                               + (start[1] - group.anchor[1]) * group.normal[1]) > tolerance:
                            continue
                        end = (start[0] + direction[0] * length, start[1] + direction[1] * length)
                        if abs((end[0] - group.anchor[0]) * group.normal[0]
                               + (end[1] - group.anchor[1]) * group.normal[1]) > tolerance:
                            continue
                        t0 = (start[0] - group.anchor[0]) * group.direction[0] + (
                            start[1] - group.anchor[1]
                        ) * group.direction[1]
                        t1 = t0 + length
                        if min(t1, group.t_max) - max(t0, group.t_min) >= -tolerance:
                            matched = group
                            break
                    if matched:
                        break
                if matched:
                    break

            if matched is not None:
                t0 = (start[0] - matched.anchor[0]) * matched.direction[0] + (
                    start[1] - matched.anchor[1]
                ) * matched.direction[1]
                t1 = t0 + length
                new_min = min(matched.t_min, t0, t1)
                new_max = max(matched.t_max, t0, t1)
                removed_length = max(
                    0.0,
                    (matched.t_max - matched.t_min) + length - (new_max - new_min),
                )
                duplicate_length += removed_length
                matched.t_min, matched.t_max = new_min, new_max
            else:
                end = (start[0] + direction[0] * length, start[1] + direction[1] * length)
                group = _SegmentGroup(
                    anchor=start,
                    direction=direction,
                    normal=normal,
                    offset=offset,
                    t_min=0.0,
                    t_max=length,
                    key=(angle_key, offset_key),
                )
                groups.setdefault((angle_key, offset_key), []).append(group)

    merged: List[Polyline] = []
    for (_, _), bucket in groups.items():
        for group in bucket:
            p0 = (
                group.anchor[0] + group.direction[0] * group.t_min,
                group.anchor[1] + group.direction[1] * group.t_min,
            )
            p1 = (
                group.anchor[0] + group.direction[0] * group.t_max,
                group.anchor[1] + group.direction[1] * group.t_max,
            )
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < max(1e-4, tolerance * 0.1):
                continue
            merged.append(
                Polyline(
                    points=[p0, p1],
                    layer="vector",
                    meta={"source": "dedupe"},
                )
            )
    stats = {
        "before_segments": before,
        "after_segments": len(merged),
        "removed_segments": max(0, before - len(merged)),
        "original_length_mm": round(original_length, 4),
        "duplicate_length_mm": round(duplicate_length, 4),
    }
    return merged, stats


# ---------------------------------------------------------------------------
# Linemerge (endpoint clustering + chain walking)
# ---------------------------------------------------------------------------
class _UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def merge_polylines(
    polylines: Sequence[Polyline], tolerance: float = 0.15
) -> List[Polyline]:
    """Join polyline endpoints within ``tolerance`` into longer chains."""
    tolerance = max(1e-4, float(tolerance))
    candidates = [polyline for polyline in polylines if len(polyline.points) >= 2]
    if not candidates:
        return []
    endpoints: List[Point] = []
    for polyline in candidates:
        endpoints.append(polyline.points[0])
        endpoints.append(polyline.points[-1])
    union = _UnionFind(len(endpoints))
    cell = max(tolerance, 1e-3)
    grid: Dict[Tuple[int, int], List[int]] = {}
    for index, (x, y) in enumerate(endpoints):
        key = (int(math.floor(x / cell)), int(math.floor(y / cell)))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for other in grid.get((key[0] + dx, key[1] + dy), ()):
                    ox, oy = endpoints[other]
                    if math.hypot(x - ox, y - oy) <= tolerance:
                        union.union(index, other)
        grid.setdefault(key, []).append(index)

    node_of = [union.find(index) for index in range(len(endpoints))]
    incidence: Dict[int, List[Tuple[int, int]]] = {}
    for polyline_index in range(len(candidates)):
        start_node = node_of[2 * polyline_index]
        end_node = node_of[2 * polyline_index + 1]
        incidence.setdefault(start_node, []).append((polyline_index, 0))
        incidence.setdefault(end_node, []).append((polyline_index, 1))

    used: set = set()
    merged: List[Polyline] = []

    for polyline_index in range(len(candidates)):
        if polyline_index in used:
            continue
        used.add(polyline_index)
        start_node = node_of[2 * polyline_index]
        end_node = node_of[2 * polyline_index + 1]
        chain = list(candidates[polyline_index].points)

        # forward from the current end
        node = end_node
        while True:
            options = [item for item in incidence.get(node, ()) if item[0] not in used]
            if len(options) != 1:
                break
            next_index, _ = options[0]
            used.add(next_index)
            # Orient the next polyline so it STARTS at the current node.
            if node_of[2 * next_index] == node:
                points = list(candidates[next_index].points)
                next_node = node_of[2 * next_index + 1]
            else:
                points = list(reversed(candidates[next_index].points))
                next_node = node_of[2 * next_index]
            if math.hypot(
                chain[-1][0] - points[0][0], chain[-1][1] - points[0][1]
            ) <= tolerance:
                chain.extend(points[1:])
            else:
                chain.extend(points)
            node = next_node

        # backward from the current start
        node = start_node
        prefix: List[Point] = []
        while True:
            options = [item for item in incidence.get(node, ()) if item[0] not in used]
            if len(options) != 1:
                break
            previous_index, _ = options[0]
            used.add(previous_index)
            # Orient so the polyline ENDS at `node`.
            if node_of[2 * previous_index + 1] == node:
                points = list(candidates[previous_index].points)
                next_node = node_of[2 * previous_index]
            else:
                points = list(reversed(candidates[previous_index].points))
                next_node = node_of[2 * previous_index + 1]
            prefix = points[:-1] + prefix
            node = next_node

        combined = prefix + chain
        merged.append(
            Polyline(
                points=combined,
                layer=candidates[polyline_index].layer,
                meta=dict(candidates[polyline_index].meta),
            )
        )
    return merged


# ---------------------------------------------------------------------------
# Simplify
# ---------------------------------------------------------------------------
def simplify_polylines(
    polylines: Sequence[Polyline], tolerance: float = 0.05
) -> List[Polyline]:
    result: List[Polyline] = []
    for polyline in polylines:
        if len(polyline.points) < 3:
            result.append(polyline)
            continue
        points = rdp(polyline.points, tolerance)
        if len(points) < 2:
            continue
        result.append(
            Polyline(
                points=points,
                closed=polyline.closed,
                layer=polyline.layer,
                meta=dict(polyline.meta),
            )
        )
    return result


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------
def order_reading(polylines: Sequence[Polyline], line_bucket_mm: float = 3.0) -> List[Polyline]:
    """Reading order: top-to-bottom spans, left-to-right chars, stroke order."""
    if not polylines:
        return []
    groups: Dict[Any, List[Polyline]] = {}
    order: List[Any] = []
    for index, polyline in enumerate(polylines):
        span_key = polyline.meta.get("span")
        if span_key is None:
            key: Any = ("_raw", index)
        else:
            key = ("span", span_key)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(polyline)

    def group_bbox(key: Any) -> Tuple[float, float, float, float]:
        box = bbox_of_points(
            point for polyline in groups[key] for point in polyline.points
        )
        return box or (0.0, 0.0, 0.0, 0.0)

    boxes = {key: group_bbox(key) for key in order}
    quantized = {
        key: (round((boxes[key][1] + boxes[key][3]) / 2.0 / line_bucket_mm), boxes[key][0])
        for key in order
    }
    ordered_keys = sorted(order, key=lambda key: (quantized[key][0], quantized[key][1]))

    result: List[Polyline] = []
    for key in ordered_keys:
        members = groups[key]
        if key[0] == "span":
            members.sort(
                key=lambda polyline: (
                    int(polyline.meta.get("char_index", 0)),
                    int(polyline.meta.get("stroke", 0)),
                )
            )
        result.extend(members)
    return result


def order_shortest(
    polylines: Sequence[Polyline], start: Point = (0.0, 0.0)
) -> List[Polyline]:
    """Greedy nearest-neighbour ordering with optional polyline reversal."""
    candidates = [polyline for polyline in polylines if len(polyline.points) >= 2]
    if not candidates:
        return []
    count = len(candidates)
    endpoints: List[Point] = []
    for polyline in candidates:
        endpoints.append(polyline.points[0])
        endpoints.append(polyline.points[-1])
    endpoint_array = np.asarray(endpoints, dtype=float)
    tree = cKDTree(endpoint_array) if cKDTree is not None else None
    visited = np.zeros(count, dtype=bool)

    # Start from the endpoint nearest the requested origin.
    if tree is not None:
        _, nearest = tree.query(np.asarray(start, dtype=float), k=1)
    else:
        nearest = int(np.argmin(np.linalg.norm(endpoint_array - np.asarray(start), axis=1)))
    first_index = int(nearest) // 2
    first_end = int(nearest) % 2
    visited[first_index] = True
    if first_end == 1:
        current = list(reversed(candidates[first_index].points))
    else:
        current = list(candidates[first_index].points)
    result: List[Polyline] = [
        Polyline(
            points=current,
            closed=candidates[first_index].closed,
            layer=candidates[first_index].layer,
            meta=dict(candidates[first_index].meta),
        )
    ]
    cursor = current[-1]

    while len(result) < count:
        chosen_index = -1
        chosen_end = 0
        if tree is not None:
            k = min(16, len(endpoint_array))
            distances, indices = tree.query(np.asarray(cursor, dtype=float), k=k)
            distances = np.atleast_1d(distances)
            indices = np.atleast_1d(indices)
            for distance, endpoint_index in zip(distances, indices):
                candidate_index = int(endpoint_index) // 2
                if not visited[candidate_index]:
                    chosen_index = candidate_index
                    chosen_end = int(endpoint_index) % 2
                    break
        if chosen_index < 0:
            best_distance = float("inf")
            for candidate_index, polyline in enumerate(candidates):
                if visited[candidate_index]:
                    continue
                for endpoint_index, point in enumerate((polyline.points[0], polyline.points[-1])):
                    distance = math.hypot(cursor[0] - point[0], cursor[1] - point[1])
                    if distance < best_distance:
                        best_distance = distance
                        chosen_index = candidate_index
                        chosen_end = endpoint_index
        if chosen_index < 0:
            break
        visited[chosen_index] = True
        points = candidates[chosen_index].points
        oriented = list(points) if chosen_end == 0 else list(reversed(points))
        result.append(
            Polyline(
                points=oriented,
                closed=candidates[chosen_index].closed,
                layer=candidates[chosen_index].layer,
                meta=dict(candidates[chosen_index].meta),
            )
        )
        cursor = oriented[-1]
    return result


# ---------------------------------------------------------------------------
# Layer optimisation
# ---------------------------------------------------------------------------
def layer_stats(polylines: Sequence[Polyline]) -> Dict[str, Any]:
    segments = 0
    length = 0.0
    for polyline in polylines:
        segments += polyline.segment_count
        length += polyline.length
    return {
        "polylines": len(polylines),
        "segments": segments,
        "pen_down_mm": round(length, 4),
    }


def optimize_layer(
    name: str,
    polylines: Sequence[Polyline],
    path_config: Any,
    dedupe: bool = False,
    merge: bool = True,
) -> Tuple[List[Polyline], Dict[str, Any]]:
    stats: Dict[str, Any] = {"dedupe": None}
    working = list(polylines)
    if dedupe:
        working, dedupe_stats = dedupe_segments(working, path_config.dedupe_tolerance_mm)
        stats["dedupe"] = dedupe_stats
    if merge:
        working = merge_polylines(working, path_config.linemerge_tolerance_mm)
    before_simplify = sum(polyline.segment_count for polyline in working)
    working = simplify_polylines(working, path_config.simplify_tolerance_mm)
    after_simplify = sum(polyline.segment_count for polyline in working)
    stats["segments_before_simplify"] = before_simplify
    stats["segments_after_simplify"] = after_simplify

    if name == "text" and path_config.text_order == "reading":
        working = order_reading(working)
    else:
        working = order_shortest(working)
    stats.update(layer_stats(working))
    return working, stats


# ---------------------------------------------------------------------------
# SVG export
# ---------------------------------------------------------------------------
def export_svg(
    layers: LayerBundle,
    width_mm: float,
    height_mm: float,
    output_path: Any,
    decimal_places: int = 3,
) -> str:
    """Write a flat, millimetre-unit SVG containing only ``<path>`` elements."""
    import svgwrite

    drawing = svgwrite.Drawing(
        filename=str(output_path),
        size=(f"{width_mm:.3f}mm", f"{height_mm:.3f}mm"),
        viewBox=f"0 0 {width_mm:.3f} {height_mm:.3f}",
    )
    digits = max(1, int(decimal_places))
    for layer_name, polylines in layers.items():
        group = drawing.g(id=f"layer_{layer_name}")
        for polyline in polylines:
            if len(polyline.points) < 2:
                continue
            points = list(polyline.points)
            if polyline.closed and points[0] != points[-1]:
                points.append(points[0])
            commands = [f"M {points[0][0]:.{digits}f} {points[0][1]:.{digits}f}"]
            commands.extend(
                f"L {x:.{digits}f} {y:.{digits}f}" for x, y in points[1:]
            )
            group.add(
                drawing.path(
                    d=" ".join(commands),
                    fill="none",
                    stroke="#000000",
                    stroke_width="0.35",
                    stroke_linecap="round",
                    stroke_linejoin="round",
                )
            )
        drawing.add(group)
    drawing.save()
    return str(output_path)
