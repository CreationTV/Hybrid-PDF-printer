"""Vector drawing extraction/filtering and embedded raster vectorisation.

Coordinates produced here are page millimetres (top-left origin, +Y down).
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .models import (
    BBox,
    ImageConfig,
    NoiseFilterConfig,
    Point,
    Polyline,
    VectorConfig,
    bbox_expand,
    bbox_intersection,
    bbox_of_points,
    bbox_union,
)
from .skeleton_utils import binarize_dark, polyline_length, rdp, trace_skeleton

PT_TO_MM = 25.4 / 72.0


def _luma(color: Optional[Sequence[float]]) -> Optional[float]:
    if color is None:
        return None
    values = list(color)
    if len(values) == 1:
        return float(values[0])
    if len(values) >= 3:
        return 0.299 * float(values[0]) + 0.587 * float(values[1]) + 0.114 * float(values[2])
    return float(values[0])


def _to_mm_point(point: Any) -> Point:
    return (float(point.x) * PT_TO_MM, float(point.y) * PT_TO_MM)


def _to_mm_rect(rect: Any) -> BBox:
    return (
        float(rect.x0) * PT_TO_MM,
        float(rect.y0) * PT_TO_MM,
        float(rect.x1) * PT_TO_MM,
        float(rect.y1) * PT_TO_MM,
    )


# ---------------------------------------------------------------------------
# Clip-rectangle geometry
# ---------------------------------------------------------------------------
def _clip_segment(a: Point, b: Point, clip: BBox) -> Optional[Tuple[Point, Point]]:
    """Liang-Barsky segment clipping against a rectangle."""
    x0, y0, x1, y1 = clip
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    u1, u2 = 0.0, 1.0
    for p, q in (
        (-dx, a[0] - x0),
        (dx, x1 - a[0]),
        (-dy, a[1] - y0),
        (dy, y1 - a[1]),
    ):
        if abs(p) < 1e-12:
            if q < -1e-6:
                return None
        else:
            t = q / p
            if p < 0:
                u1 = max(u1, t)
            else:
                u2 = min(u2, t)
            if u1 > u2:
                return None
    return (
        (a[0] + u1 * dx, a[1] + u1 * dy),
        (a[0] + u2 * dx, a[1] + u2 * dy),
    )


def _clip_polyline_runs(points: Sequence[Point], clip: BBox) -> List[List[Point]]:
    runs: List[List[Point]] = []
    current: List[Point] = []
    for a, b in zip(points, points[1:]):
        segment = _clip_segment(a, b, clip)
        if segment is None:
            if len(current) >= 2:
                runs.append(current)
            current = []
            continue
        c0, c1 = segment
        if current and _close_enough(current[-1], c0, 1e-6):
            current.append(c1)
        else:
            if len(current) >= 2:
                runs.append(current)
            current = [c0, c1]
    if len(current) >= 2:
        runs.append(current)
    return runs


def _clip_polygon(points: Sequence[Point], clip: BBox) -> List[List[Point]]:
    """Sutherland-Hodgman polygon clipping against a rectangle."""
    if len(points) < 3:
        return []

    def clip_edge(polygon: List[Point], axis: int, bound: float, keep_greater: bool) -> List[Point]:
        if not polygon:
            return []
        output: List[Point] = []
        previous = polygon[-1]
        previous_inside = (
            previous[axis] >= bound if keep_greater else previous[axis] <= bound
        )
        for current in polygon:
            current_inside = (
                current[axis] >= bound if keep_greater else current[axis] <= bound
            )
            if current_inside:
                if not previous_inside:
                    output.append(_intersect_axis(previous, current, axis, bound))
                output.append(current)
            elif previous_inside:
                output.append(_intersect_axis(previous, current, axis, bound))
            previous, previous_inside = current, current_inside
        return output

    polygon = list(points)
    if len(polygon) > 1 and polygon[0] == polygon[-1]:
        polygon = polygon[:-1]
    polygon = clip_edge(polygon, 0, clip[0], True)
    polygon = clip_edge(polygon, 0, clip[2], False)
    polygon = clip_edge(polygon, 1, clip[1], True)
    polygon = clip_edge(polygon, 1, clip[3], False)
    if len(polygon) < 3:
        return []
    if polygon[0] != polygon[-1]:
        polygon.append(polygon[0])
    return [polygon]


def _intersect_axis(a: Point, b: Point, axis: int, bound: float) -> Point:
    other = 1 - axis
    denominator = b[axis] - a[axis]
    if abs(denominator) < 1e-12:
        return (a[0], a[1])
    t = (bound - a[axis]) / denominator
    result = [a[0], a[1]]
    result[axis] = bound
    result[other] = a[other] + t * (b[other] - a[other])
    return (result[0], result[1])


def flatten_cubic(
    p0: Point,
    p1: Point,
    p2: Point,
    p3: Point,
    tolerance: float,
    depth: int = 0,
) -> List[Point]:
    """Adaptively flatten a cubic Bezier to ``tolerance`` mm."""
    if depth >= 18:
        return [p3]
    d1 = _point_line_distance(p1, p0, p3)
    d2 = _point_line_distance(p2, p0, p3)
    if d1 <= tolerance and d2 <= tolerance:
        return [p3]
    p01 = ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
    p12 = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
    p23 = ((p2[0] + p3[0]) / 2, (p2[1] + p3[1]) / 2)
    p012 = ((p01[0] + p12[0]) / 2, (p01[1] + p12[1]) / 2)
    p123 = ((p12[0] + p23[0]) / 2, (p12[1] + p23[1]) / 2)
    mid = ((p012[0] + p123[0]) / 2, (p012[1] + p123[1]) / 2)
    return flatten_cubic(p0, p01, p012, mid, tolerance, depth + 1) + flatten_cubic(
        mid, p123, p23, p3, tolerance, depth + 1
    )


def _point_line_distance(point: Point, start: Point, end: Point) -> float:
    px, py = point
    ax, ay = start
    bx, by = end
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    if length < 1e-12:
        return math.hypot(px - ax, py - ay)
    return abs(dx * (ay - py) - dy * (ax - px)) / length


# ---------------------------------------------------------------------------
# Drawing path container
# ---------------------------------------------------------------------------
@dataclass
class DrawingPath:
    index: int
    primitives: List[Tuple[Any, ...]]
    rect_mm: BBox
    kind: str = "s"                    # s / f / fs
    stroke_color: Optional[Tuple[float, ...]] = None
    fill_color: Optional[Tuple[float, ...]] = None
    width: float = 0.0
    dashes: str = "[] 0"
    close_path: bool = False
    seqno: int = 0
    layer_name: str = ""
    clip_mm: Optional[BBox] = None

    @property
    def stroke_luma(self) -> Optional[float]:
        return _luma(self.stroke_color)

    @property
    def fill_luma(self) -> Optional[float]:
        return _luma(self.fill_color)

    @property
    def has_stroke(self) -> bool:
        return self.kind in ("s", "fs") and self.stroke_color is not None

    @property
    def has_fill(self) -> bool:
        return self.kind in ("f", "fs") and self.fill_color is not None


def extract_drawings(page: Any) -> List[DrawingPath]:
    """Convert ``page.get_drawings()`` output into mm-space primitives.

    ``extended=True`` exposes MuPDF clip records (``type='clip'`` with a
    ``scissor`` rectangle).  We keep the clip stack and intersect every path's
    bbox / geometry with the active scissor rectangle, so clipped graphics are
    not over-drawn.
    """
    result: List[DrawingPath] = []
    clip_stack: Dict[int, BBox] = {}
    try:
        raw_paths = page.get_drawings(extended=True)
    except Exception:
        try:
            raw_paths = page.get_drawings()
        except Exception:
            return result
    for index, raw in enumerate(raw_paths):
        raw_type = str(raw.get("type", "s") or "s")
        level = int(raw.get("level") or 0)
        if raw_type == "clip":
            scissor = raw.get("scissor")
            if scissor is not None:
                clip_stack[level] = _to_mm_rect(scissor)
            for depth in [key for key in clip_stack if key > level]:
                del clip_stack[depth]
            continue

        clip: Optional[BBox] = None
        if level > 0:
            clip = clip_stack.get(level - 1)
            if clip is None and clip_stack:
                candidates = [key for key in clip_stack if key < level]
                if candidates:
                    clip = clip_stack[max(candidates)]

        primitives: List[Tuple[Any, ...]] = []
        for item in raw.get("items", []):
            kind = item[0]
            try:
                if kind == "l":
                    primitives.append(("l", _to_mm_point(item[1]), _to_mm_point(item[2])))
                elif kind == "re":
                    primitives.append(("re", _to_mm_rect(item[1])))
                elif kind == "qu":
                    quad = item[1]
                    points = [
                        _to_mm_point(quad.ul),
                        _to_mm_point(quad.ur),
                        _to_mm_point(quad.lr),
                        _to_mm_point(quad.ll),
                    ]
                    primitives.append(("qu", points))
                elif kind == "c":
                    primitives.append(
                        (
                            "c",
                            _to_mm_point(item[1]),
                            _to_mm_point(item[2]),
                            _to_mm_point(item[3]),
                            _to_mm_point(item[4]),
                        )
                    )
            except Exception:
                continue
        if not primitives:
            continue
        rect = _to_mm_rect(raw["rect"])
        if clip is not None:
            clipped = bbox_intersection(rect, bbox_expand(clip, 1e-4))
            # A purely horizontal (dy == 0) or purely vertical (dx == 0) vector
            # line has zero area along one axis; only drop the path when BOTH
            # dimensions collapse to a point.
            if clipped is None or (
                clipped[2] - clipped[0] <= 1e-6 and clipped[3] - clipped[1] <= 1e-6
            ):
                continue
            rect = clipped
        result.append(
            DrawingPath(
                index=index,
                primitives=primitives,
                rect_mm=rect,
                kind=raw_type,
                stroke_color=tuple(raw["color"]) if raw.get("color") is not None else None,
                fill_color=tuple(raw["fill"]) if raw.get("fill") is not None else None,
                width=float(raw.get("width") or 0.0),
                dashes=str(raw.get("dashes") or "[] 0"),
                close_path=bool(raw.get("closePath", False)),
                seqno=int(raw.get("seqno") or index),
                layer_name=str(raw.get("layer") or ""),
                clip_mm=clip,
            )
        )
    return result


# ---------------------------------------------------------------------------
# Geometry conversion
# ---------------------------------------------------------------------------
def _primitive_subpaths(
    path: DrawingPath, flatness: float, close: bool
) -> List[List[Point]]:
    subpaths: List[List[Point]] = []
    current: List[Point] = []

    def finish() -> None:
        nonlocal current
        if len(current) >= 2:
            if close and current[0] != current[-1]:
                current.append(current[0])
            subpaths.append(current)
        current = []

    for primitive in path.primitives:
        kind = primitive[0]
        if kind == "l":
            p1, p2 = primitive[1], primitive[2]
            if not current:
                current = [p1, p2]
            elif _close_enough(current[-1], p1, 1e-6):
                current.append(p2)
            else:
                finish()
                current = [p1, p2]
        elif kind == "re":
            x0, y0, x1, y1 = primitive[1]
            finish()
            subpaths.append([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
            current = []
        elif kind == "qu":
            points = list(primitive[1])
            finish()
            if points and points[0] != points[-1]:
                points.append(points[0])
            subpaths.append(points)
            current = []
        elif kind == "c":
            p0, p1, p2, p3 = primitive[1], primitive[2], primitive[3], primitive[4]
            curves = flatten_cubic(p0, p1, p2, p3, max(0.01, flatness))
            if not current:
                current = [p0]
            elif not _close_enough(current[-1], p0, 1e-6):
                finish()
                current = [p0]
            current.extend(curves)
    finish()
    if path.clip_mm is not None:
        clipped: List[List[Point]] = []
        for subpath in subpaths:
            if close:
                clipped.extend(_clip_polygon(subpath, path.clip_mm))
            else:
                clipped.extend(_clip_polyline_runs(subpath, path.clip_mm))
        return [subpath for subpath in clipped if len(subpath) >= 2]
    return [subpath for subpath in subpaths if len(subpath) >= 2]


def _close_enough(a: Point, b: Point, tolerance: float) -> bool:
    return math.hypot(a[0] - b[0], a[1] - b[1]) <= tolerance


def polygon_area(points: Sequence[Point]) -> float:
    if len(points) < 3:
        return 0.0
    total = 0.0
    for index in range(len(points)):
        x0, y0 = points[index]
        x1, y1 = points[(index + 1) % len(points)]
        total += x0 * y1 - x1 * y0
    return abs(total) / 2.0


def hatch_polygon(
    polygon: Sequence[Point], spacing: float, max_lines: int = 400
) -> List[List[Point]]:
    """Horizontal scanline hatching clipped to a simple polygon."""
    if len(polygon) < 3 or spacing <= 1e-6:
        return []
    points = list(polygon)
    if points[0] != points[-1]:
        points.append(points[0])
    box = bbox_of_points(points)
    if box is None:
        return []
    x0, y0, x1, y1 = box
    lines: List[List[Point]] = []
    y = y0 + spacing / 2.0
    guard = 0
    while y < y1 and guard < max_lines:
        guard += 1
        intersections: List[float] = []
        for index in range(len(points) - 1):
            ax, ay = points[index]
            bx, by = points[index + 1]
            if (ay <= y < by) or (by <= y < ay):
                t = (y - ay) / (by - ay)
                intersections.append(ax + t * (bx - ax))
        intersections.sort()
        for index in range(0, len(intersections) - 1, 2):
            left = intersections[index]
            right = intersections[index + 1]
            if right - left > max(0.05, spacing * 0.25):
                lines.append([(left, y), (right, y)])
        y += spacing
    return lines


# ---------------------------------------------------------------------------
# Vector engine
# ---------------------------------------------------------------------------
class VectorRasterEngine:
    def __init__(self, vector_config: VectorConfig, noise_config: NoiseFilterConfig,
                 image_config: ImageConfig):
        self.vector_config = vector_config
        self.noise_config = noise_config
        self.image_config = image_config

    # -- filtering ---------------------------------------------------------
    def is_dashed(self, path: DrawingPath) -> bool:
        if not self.noise_config.remove_dashed_boxes:
            return False
        dashes = path.dashes or ""
        match = re.search(r"\[([^\]]*)\]", dashes)
        if match:
            numbers = re.findall(r"-?\d+(?:\.\d+)?", match.group(1))
            if any(abs(float(value)) > 1e-6 for value in numbers):
                return True
        # Heuristic: a rectangle traced as many tiny disconnected segments
        # (some PDF producers expand dashes instead of using a dash pattern).
        if len(path.primitives) >= self.noise_config.dashed_min_segment_count:
            if all(item[0] == "l" for item in path.primitives):
                lengths = [
                    math.hypot(item[2][0] - item[1][0], item[2][1] - item[1][1])
                    for item in path.primitives
                ]
                if lengths and max(lengths) <= self.noise_config.dashed_max_segment_length_mm:
                    box = path.rect_mm
                    if (box[2] - box[0]) * (box[3] - box[1]) > 40.0:
                        return True
        return False

    def is_header_footer(self, path: DrawingPath, page_height: float) -> bool:
        if not self.noise_config.remove_header_footer:
            return False
        margin = float(self.noise_config.header_footer_margin_mm)
        box = path.rect_mm
        if box[3] <= margin:
            return True
        if box[1] >= page_height - margin:
            return True
        return False

    def is_light(self, path: DrawingPath) -> bool:
        """Remove pale fills and pale strokes; keep a dark stroke on a fill."""
        noise = self.noise_config
        stroke_luma = path.stroke_luma
        fill_luma = path.fill_luma
        stroke_light = (
            path.has_stroke
            and stroke_luma is not None
            and stroke_luma > noise.light_stroke_luma_threshold
        )
        fill_light = (
            path.has_fill
            and fill_luma is not None
            and fill_luma > noise.light_fill_luma_threshold
        )
        if path.kind == "f":
            return bool(fill_light or fill_luma is None)
        if stroke_light and (not path.has_fill or fill_light):
            return True
        return False

    # -- conversion --------------------------------------------------------
    def convert_path(self, path: DrawingPath) -> List[Polyline]:
        cfg = self.vector_config
        polylines: List[Polyline] = []
        fill_luma = path.fill_luma
        small_dark_fill = (
            path.has_fill
            and fill_luma is not None
            and fill_luma <= self.noise_config.light_fill_luma_threshold
        )
        subpaths = _primitive_subpaths(
            path, cfg.curve_flatness_mm, close=path.close_path or path.kind in ("f", "fs")
        )
        if not subpaths:
            return polylines

        hatch_done = False
        if small_dark_fill and cfg.hatch_fills:
            for subpath in subpaths:
                area = polygon_area(subpath)
                if cfg.min_hatch_area_mm2 <= area <= cfg.max_hatch_area_mm2:
                    outline = Polyline(
                        points=list(subpath),
                        closed=True,
                        layer="vector",
                        meta={"source": "fill_outline", "seqno": path.seqno, "area_mm2": area},
                    )
                    if outline.length >= self.noise_config.min_polyline_length_mm:
                        polylines.append(outline)
                    for line in hatch_polygon(
                        subpath, cfg.hatch_spacing_mm, cfg.max_hatch_lines
                    ):
                        polyline = Polyline(
                            points=line,
                            layer="vector",
                            meta={
                                "source": "fill_hatch",
                                "seqno": path.seqno,
                                "area_mm2": area,
                            },
                        )
                        if polyline.length >= self.noise_config.min_polyline_length_mm:
                            polylines.append(polyline)
                    hatch_done = True
                elif area > cfg.max_hatch_area_mm2 and path.has_stroke:
                    outline = Polyline(
                        points=list(subpath),
                        closed=True,
                        layer="vector",
                        meta={"source": "fill_outline", "seqno": path.seqno},
                    )
                    polylines.append(outline)

        if not hatch_done or path.has_stroke:
            for subpath in subpaths:
                polyline = Polyline(
                    points=list(subpath),
                    closed=path.close_path or path.kind in ("f", "fs"),
                    layer="vector",
                    meta={"source": "path", "seqno": path.seqno},
                )
                if polyline.length >= self.noise_config.min_polyline_length_mm:
                    polylines.append(polyline)
        return polylines

    def build_layer(
        self,
        drawings: List[DrawingPath],
        page_width: float,
        page_height: float,
        exclude_indices: Optional[set] = None,
    ) -> Tuple[List[Polyline], Dict[str, int]]:
        exclude = exclude_indices or set()
        stats = {
            "drawing_count": len(drawings),
            "kept_paths": 0,
            "removed_dashed": 0,
            "removed_light": 0,
            "removed_header_footer": 0,
            "removed_formula": 0,
            "hatched_shapes": 0,
            "hatch_lines": 0,
            "polylines": 0,
        }
        polylines: List[Polyline] = []
        for path in drawings:
            if path.index in exclude:
                stats["removed_formula"] += 1
                continue
            if self.is_header_footer(path, page_height):
                stats["removed_header_footer"] += 1
                continue
            if self.is_dashed(path):
                stats["removed_dashed"] += 1
                continue
            if self.is_light(path):
                stats["removed_light"] += 1
                continue
            converted = self.convert_path(path)
            if converted:
                stats["kept_paths"] += 1
                for polyline in converted:
                    if polyline.meta.get("source") == "fill_hatch":
                        stats["hatch_lines"] += 1
                    elif polyline.meta.get("source") == "fill_outline":
                        stats["hatched_shapes"] += 1
                polylines.extend(converted)
        stats["polylines"] = len(polylines)
        return polylines, stats

    # -- embedded images ---------------------------------------------------
    def build_image_layer(self, page: Any, doc: Any) -> Tuple[List[Polyline], Dict[str, Any]]:
        stats: Dict[str, Any] = {
            "image_count": 0,
            "lineart_images": 0,
            "photo_images": 0,
            "polylines": 0,
            "details": [],
        }
        polylines: List[Polyline] = []
        try:
            infos = page.get_image_info(xrefs=True)
        except Exception:
            return polylines, stats
        seen_xrefs: set = set()
        for info in infos:
            xref = int(info.get("xref") or 0)
            if xref <= 0 or xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            box = (
                float(info["bbox"][0]) * PT_TO_MM,
                float(info["bbox"][1]) * PT_TO_MM,
                float(info["bbox"][2]) * PT_TO_MM,
                float(info["bbox"][3]) * PT_TO_MM,
            )
            if box[2] - box[0] <= 0.1 or box[3] - box[1] <= 0.1:
                continue
            try:
                raw = doc.extract_image(xref)
                from PIL import Image as PILImage

                image = PILImage.open(io.BytesIO(raw["image"])).convert("RGB")
            except Exception:
                continue
            array = np.asarray(image).astype(np.float32) / 255.0
            luma = 0.299 * array[..., 0] + 0.587 * array[..., 1] + 0.114 * array[..., 2]
            is_lineart, features = self._classify_image(luma, array)
            stats["image_count"] += 1
            if is_lineart:
                stats["lineart_images"] += 1
                extracted = self._vectorize_lineart(luma, box)
            else:
                stats["photo_images"] += 1
                extracted = self._vectorize_photo(luma, box)
            img_idx = len(stats["details"])
            for polyline in extracted:
                if len(polylines) >= self.image_config.max_image_polylines:
                    break
                polyline.meta["image_index"] = img_idx
                polyline.meta["xref"] = xref
                polylines.append(polyline)
            stats["details"].append(
                {
                    "index": img_idx,
                    "xref": xref,
                    "bbox_mm": [round(value, 3) for value in box],
                    "width_px": int(array.shape[1]),
                    "height_px": int(array.shape[0]),
                    "mode": "lineart" if is_lineart else "photo",
                    "polylines": len(extracted),
                    **features,
                }
            )
        stats["polylines"] = len(polylines)
        return polylines, stats

    def _classify_image(
        self, luma: np.ndarray, rgb: np.ndarray
    ) -> Tuple[bool, Dict[str, float]]:
        cfg = self.image_config
        white_fraction = float(np.mean(luma > cfg.lineart_white_threshold))
        dark_fraction = float(np.mean(luma < 0.35))
        colorfulness = float(
            np.mean(
                np.max(rgb, axis=2) - np.min(rgb, axis=2)
            )
        )
        features = {
            "white_fraction": round(white_fraction, 4),
            "dark_fraction": round(dark_fraction, 4),
            "colorfulness": round(colorfulness, 4),
        }
        is_lineart = (
            colorfulness <= cfg.lineart_max_colorfulness
            and (white_fraction + dark_fraction) >= cfg.lineart_bimodal_ratio
        )
        return is_lineart, features

    def _vectorize_lineart(self, luma: np.ndarray, box: BBox) -> List[Polyline]:
        cfg = self.image_config
        height, width = luma.shape
        # Adaptive threshold: corrects uneven scanner/paper illumination.
        binary = None
        try:
            import cv2

            gray = np.clip(luma * 255.0, 0, 255).astype(np.uint8)
            block = max(15, (min(width, height) // 12) | 1)
            adaptive = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                block,
                10,
            )
            binary = adaptive > 127
        except Exception:
            binary = binarize_dark(luma, cfg.lineart_dark_threshold, 2)
        if binary is None or not binary.any():
            return []
        try:
            from skimage.morphology import remove_small_objects, skeletonize

            binary = remove_small_objects(binary, min_size=4)
            skeleton = skeletonize(binary)
        except Exception:
            return []
        box_w = box[2] - box[0]
        box_h = box[3] - box[1]

        def to_world(px: float, py: float) -> Point:
            return (
                box[0] + (px + 0.5) / max(1.0, width) * box_w,
                box[1] + (py + 0.5) / max(1.0, height) * box_h,
            )

        traced = trace_skeleton(
            skeleton,
            to_world,
            min_length_mm=cfg.min_polyline_length_mm,
            simplify_tolerance_mm=0.05,
        )
        return [
            Polyline(points=stroke, layer="image", meta={"source": "image_lineart"})
            for stroke in traced
        ]

    def _vectorize_photo(self, luma: np.ndarray, box: BBox) -> List[Polyline]:
        """Multi-angle cross-hatching driven by local darkness."""
        cfg = self.image_config
        height, width = luma.shape
        box_w = box[2] - box[0]
        box_h = box[3] - box[1]
        if box_w <= 0 or box_h <= 0:
            return []
        centre_x = (box[0] + box[2]) / 2.0
        centre_y = (box[1] + box[3]) / 2.0
        diagonal = math.hypot(box_w, box_h)
        step = max(0.2, cfg.photo_sample_step_mm)
        spacing = max(0.3, cfg.photo_hatch_spacing_mm)
        polylines: List[Polyline] = []
        for angle_deg in cfg.photo_hatch_angles:
            angle = math.radians(float(angle_deg))
            direction = (math.cos(angle), math.sin(angle))
            normal = (-direction[1], direction[0])
            offset = -diagonal / 2.0
            while offset <= diagonal / 2.0:
                samples: List[Tuple[float, bool]] = []
                t = -diagonal / 2.0
                while t <= diagonal / 2.0:
                    x = centre_x + normal[0] * offset + direction[0] * t
                    y = centre_y + normal[1] * offset + direction[1] * t
                    if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
                        col = min(width - 1, max(0, int((x - box[0]) / box_w * width)))
                        row = min(height - 1, max(0, int((y - box[1]) / box_h * height)))
                        samples.append((t, bool(luma[row, col] < cfg.photo_dark_threshold)))
                    t += step
                run_start: Optional[float] = None
                run_end: Optional[float] = None
                for t_value, dark in samples:
                    if dark:
                        if run_start is None:
                            run_start = t_value
                        run_end = t_value
                    else:
                        if run_start is not None and run_end is not None:
                            _append_hatch_run(
                                polylines, centre_x, centre_y, normal, direction,
                                offset, run_start, run_end, float(angle_deg),
                                cfg.min_polyline_length_mm,
                            )
                        run_start = run_end = None
                if run_start is not None and run_end is not None:
                    _append_hatch_run(
                        polylines, centre_x, centre_y, normal, direction,
                        offset, run_start, run_end, float(angle_deg),
                        cfg.min_polyline_length_mm,
                    )
                offset += spacing
        return polylines


def _append_hatch_run(
    polylines: List[Polyline],
    centre_x: float,
    centre_y: float,
    normal: Point,
    direction: Point,
    offset: float,
    run_start: float,
    run_end: float,
    angle_deg: float,
    min_length: float,
) -> None:
    if run_end - run_start < max(min_length, 0.2):
        return
    x0 = centre_x + normal[0] * offset + direction[0] * run_start
    y0 = centre_y + normal[1] * offset + direction[1] * run_start
    x1 = centre_x + normal[0] * offset + direction[0] * run_end
    y1 = centre_y + normal[1] * offset + direction[1] * run_end
    polyline = Polyline(
        points=[(x0, y0), (x1, y1)],
        layer="image",
        meta={"source": "image_hatch", "angle": angle_deg},
    )
    if polyline.length >= min_length:
        polylines.append(polyline)
