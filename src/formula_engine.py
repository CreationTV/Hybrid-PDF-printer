"""Complex-formula detection and in-place monoline skeletonisation.

Short inline expressions (``J5 = -90°``, ``+%``, ``X, Y, Z``) stay on the
handwriting path.  Genuinely complex formulas are detected from math font
names / math glyphs / superscript-subscript structure, clustered into a bbox,
and re-traced from a high-resolution local render of the *original* page so
the glyph shapes and their positions are preserved exactly.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .models import (
    BBox,
    FormulaConfig,
    Point,
    Polyline,
    bbox_contains,
    bbox_distance,
    bbox_expand,
    bbox_intersection,
    bbox_of_points,
    bbox_union,
)
from .skeleton_utils import skeletonize_and_trace
from .vector_raster_engine import DrawingPath, PT_TO_MM

_CJK_PATTERN = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef]")


def _has_cjk(text: str) -> bool:
    return bool(_CJK_PATTERN.search(text))


@dataclass
class TextSpan:
    """A text span in page-millimetre coordinates."""

    index: int
    text: str
    bbox_mm: BBox
    origin_mm: Point
    font: str = ""
    size_pt: float = 0.0
    size_mm: float = 0.0
    color: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    flags: int = 0

    @property
    def is_blank(self) -> bool:
        return not self.text.strip()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "text": self.text,
            "bbox_mm": [round(value, 3) for value in self.bbox_mm],
            "font": self.font,
            "size_mm": round(self.size_mm, 3),
        }


@dataclass
class FormulaRegion:
    bbox_mm: BBox
    span_indices: List[int] = field(default_factory=list)
    drawing_indices: List[int] = field(default_factory=list)
    polylines: int = 0
    text: str = ""


@dataclass
class FormulaResult:
    polylines: List[Polyline] = field(default_factory=list)
    consumed_span_indices: Set[int] = field(default_factory=set)
    consumed_drawing_indices: Set[int] = field(default_factory=set)
    regions: List[FormulaRegion] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)


def _color_tuple(raw: Any) -> Tuple[float, float, float]:
    try:
        value = int(raw)
    except Exception:
        return (0.0, 0.0, 0.0)
    return (
        ((value >> 16) & 0xFF) / 255.0,
        ((value >> 8) & 0xFF) / 255.0,
        (value & 0xFF) / 255.0,
    )


def extract_text_spans(page: Any) -> List[TextSpan]:
    """Extract text spans from a PyMuPDF page into page-mm coordinates."""
    spans: List[TextSpan] = []
    try:
        data = page.get_text("dict", sort=True)
    except Exception:
        return spans
    index = 0
    for block in data.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = (
                    str(span.get("text", ""))
                    .replace("\xa0", " ")
                    .replace("\u200b", "")
                    .replace("\r", "")
                )
                if not text.strip():
                    continue
                bbox = tuple(float(value) * PT_TO_MM for value in span.get("bbox", (0, 0, 0, 0)))
                origin = span.get("origin") or (bbox[0], bbox[3])
                origin_mm = (float(origin[0]) * PT_TO_MM, float(origin[1]) * PT_TO_MM)
                size_pt = float(span.get("size", 0.0))
                spans.append(
                    TextSpan(
                        index=index,
                        text=text,
                        bbox_mm=(bbox[0], bbox[1], bbox[2], bbox[3]),
                        origin_mm=origin_mm,
                        font=str(span.get("font", "")),
                        size_pt=size_pt,
                        size_mm=size_pt * PT_TO_MM,
                        color=_color_tuple(span.get("color", 0)),
                        flags=int(span.get("flags", 0)),
                    )
                )
                index += 1
    return spans


class FormulaEngine:
    def __init__(self, config: FormulaConfig):
        self.config = config

    # -- classification ----------------------------------------------------
    def is_math_span(self, span: TextSpan) -> bool:
        if not self.config.enabled:
            return False
        text = span.text
        if any(ch in self.config.math_symbols for ch in text):
            return True
        font_lower = span.font.lower().replace(" ", "")
        for keyword in self.config.math_font_keywords:
            key = keyword.lower().replace(" ", "")
            if key and key in font_lower:
                return True
        # Structural hint: explicit exponents / subscripts with a math-ish body.
        if re.search(r"[A-Za-z0-9]\s*[\^_]\s*[-+0-9A-Za-z]", text):
            return True
        # PyMuPDF text flag bit 0 marks superscript runs.
        if span.flags & 1:
            return True
        return False

    def _should_merge(self, a: BBox, b: BBox) -> bool:
        gap = float(self.config.merge_gap_mm)
        if bbox_distance(a, b) <= gap:
            return True
        overlap_y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        min_height = max(1e-6, min(a[3] - a[1], b[3] - b[1]))
        if overlap_y >= 0.30 * min_height:
            horizontal_gap = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
            if horizontal_gap <= float(self.config.same_line_merge_gap_mm):
                return True
        return False

    def _merge_overlapping(
        self, clusters: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Merge clusters whose (already grown) boxes overlap or touch."""
        merged = True
        while merged:
            merged = False
            for first in range(len(clusters)):
                for second in range(first + 1, len(clusters)):
                    a = clusters[first]["bbox"]
                    b = clusters[second]["bbox"]
                    overlaps = not (
                        a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]
                    )
                    if (
                        overlaps
                        or bbox_distance(a, b) <= self.config.merge_gap_mm
                        or self._should_merge(a, b)
                    ):
                        clusters[first]["indices"] |= clusters[second]["indices"]
                        clusters[first]["drawings"] = (
                            set(clusters[first].get("drawings", set()))
                            | set(clusters[second].get("drawings", set()))
                        )
                        clusters[first]["bbox"] = bbox_union(a, b)
                        del clusters[second]
                        merged = True
                        break
                if merged:
                    break
        return clusters

    def _cluster(
        self, spans: List[TextSpan], drawings: List[DrawingPath]
    ) -> List[Dict[str, Any]]:
        if not spans:
            return []
        sizes = sorted(span.size_mm for span in spans if span.size_mm > 0)
        median_size = sizes[len(sizes) // 2] if sizes else 3.0
        seeds = [span.index for span in spans if self.is_math_span(span)]
        if not seeds:
            return []
        by_index = {span.index: span for span in spans}
        clusters: List[Dict[str, Any]] = [
            {"indices": {index}, "bbox": by_index[index].bbox_mm} for index in seeds
        ]

        merged = True
        while merged:
            merged = False
            for first in range(len(clusters)):
                for second in range(first + 1, len(clusters)):
                    if self._should_merge(clusters[first]["bbox"], clusters[second]["bbox"]):
                        clusters[first]["indices"] |= clusters[second]["indices"]
                        clusters[first]["bbox"] = bbox_union(
                            clusters[first]["bbox"], clusters[second]["bbox"]
                        )
                        del clusters[second]
                        merged = True
                        break
                if merged:
                    break

        # Grow each cluster over nearby non-CJK spans (matrix entries, limits,
        # sub/superscripts).  CJK body text is never swallowed.
        for cluster in clusters:
            for _ in range(4):
                box = bbox_expand(cluster["bbox"], self.config.include_ascii_radius_mm)
                changed = False
                for span in spans:
                    if span.index in cluster["indices"]:
                        continue
                    if _has_cjk(span.text):
                        continue
                    if span.size_mm > max(median_size * 2.2, 1.0):
                        continue
                    if bbox_contains(box, ((span.bbox_mm[0] + span.bbox_mm[2]) / 2,
                                           (span.bbox_mm[1] + span.bbox_mm[3]) / 2)):
                        cluster["indices"].add(span.index)
                        cluster["bbox"] = bbox_union(cluster["bbox"], span.bbox_mm)
                        changed = True
                if not changed:
                    break

        # Attach vector structural elements (fraction bars, radical overbars,
        # matrix brackets) that sit close to the text cluster.
        for cluster in clusters:
            for path in drawings:
                if not self._is_structural(path):
                    continue
                if bbox_distance(cluster["bbox"], path.rect_mm) <= 12.0:
                    cluster.setdefault("drawings", set()).add(path.index)
                    cluster["bbox"] = bbox_union(cluster["bbox"], path.rect_mm)

        # Clusters that grew into each other belong to the same formula block.
        clusters = self._merge_overlapping(clusters)

        # Re-attach structure and re-grow after merging, so bracket-attached
        # matrix cells are pulled into the final single region.
        for cluster in clusters:
            for path in drawings:
                if not self._is_structural(path):
                    continue
                if bbox_distance(cluster["bbox"], path.rect_mm) <= 12.0:
                    cluster.setdefault("drawings", set()).add(path.index)
                    cluster["bbox"] = bbox_union(cluster["bbox"], path.rect_mm)
            for _ in range(2):
                box = bbox_expand(cluster["bbox"], self.config.include_ascii_radius_mm)
                changed = False
                for span in spans:
                    if span.index in cluster["indices"] or _has_cjk(span.text):
                        continue
                    if span.size_mm > max(median_size * 2.2, 1.0):
                        continue
                    if bbox_contains(box, ((span.bbox_mm[0] + span.bbox_mm[2]) / 2,
                                           (span.bbox_mm[1] + span.bbox_mm[3]) / 2)):
                        cluster["indices"].add(span.index)
                        cluster["bbox"] = bbox_union(cluster["bbox"], span.bbox_mm)
                        changed = True
                if not changed:
                    break
        clusters = self._merge_overlapping(clusters)

        result = []
        for cluster in clusters:
            region_box = bbox_expand(cluster["bbox"], self.config.cluster_pad_mm)
            if (region_box[2] - region_box[0]) * (region_box[3] - region_box[1]) < self.config.min_region_area_mm2:
                continue
            cluster["bbox"] = region_box
            result.append(cluster)
        return result

    def _is_structural(self, path: DrawingPath) -> bool:
        if path.dashes and "[" in path.dashes:
            numbers = re.findall(r"-?\d+(?:\.\d+)?", path.dashes)
            if any(abs(float(value)) > 1e-6 for value in numbers if value):
                return False
        if path.stroke_luma is None:
            return False
        if path.stroke_luma > 0.55:
            return False
        x0, y0, x1, y1 = path.rect_mm
        width = x1 - x0
        height = y1 - y0
        # tall matrix / bracket strokes
        if width <= 4.0 and 6.0 <= height <= 60.0:
            return True
        # fraction bars and radical overbars
        if height <= 1.2 and 3.0 <= width <= 140.0:
            return True
        return False

    # -- main --------------------------------------------------------------
    def analyze(
        self,
        page: Any,
        spans: List[TextSpan],
        drawings: List[DrawingPath],
    ) -> FormulaResult:
        result = FormulaResult()
        if not self.config.enabled:
            result.stats = {"enabled": False, "regions": 0, "polylines": 0}
            return result
        clusters = self._cluster(spans, drawings)
        if not clusters:
            result.stats = {
                "enabled": True,
                "regions": 0,
                "polylines": 0,
                "consumed_spans": 0,
                "consumed_drawings": 0,
            }
            return result

        by_index = {span.index: span for span in spans}
        for region_number, cluster in enumerate(clusters):
            region = FormulaRegion(
                bbox_mm=cluster["bbox"],
                span_indices=sorted(cluster["indices"]),
                text=" ".join(by_index[index].text for index in sorted(cluster["indices"])),
            )
            region.drawing_indices = sorted(cluster.get("drawings", set()))
            # Consume every dark vector path that lies inside the formula box:
            # otherwise the fraction bar / brackets would be drawn twice.
            pad = self.config.consume_vector_pad_mm
            expanded = bbox_expand(region.bbox_mm, pad)
            for path in drawings:
                if path.has_stroke and path.stroke_luma is not None and path.stroke_luma > 0.6:
                    continue
                if path.index in result.consumed_drawing_indices:
                    continue
                intersection = bbox_intersection(expanded, path.rect_mm)
                if intersection is None:
                    continue
                path_area = max(1e-9, (path.rect_mm[2] - path.rect_mm[0]) * (path.rect_mm[3] - path.rect_mm[1]))
                inter_area = (intersection[2] - intersection[0]) * (intersection[3] - intersection[1])
                if inter_area / path_area >= 0.55 or (
                    path.rect_mm[0] >= expanded[0]
                    and path.rect_mm[1] >= expanded[1]
                    and path.rect_mm[2] <= expanded[2]
                    and path.rect_mm[3] <= expanded[3]
                ):
                    region.drawing_indices.append(path.index)
                    result.consumed_drawing_indices.add(path.index)
            region.drawing_indices = sorted(set(region.drawing_indices))

            polylines = self._render_region(page, region.bbox_mm, region_number)
            region.polylines = len(polylines)
            result.polylines.extend(polylines)
            result.regions.append(region)
            result.consumed_span_indices.update(region.span_indices)

        result.stats = {
            "enabled": True,
            "regions": len(result.regions),
            "polylines": len(result.polylines),
            "consumed_spans": len(result.consumed_span_indices),
            "consumed_drawings": len(result.consumed_drawing_indices),
            "render_dpi": self.config.render_dpi,
            "regions_detail": [
                {
                    "bbox_mm": [round(value, 3) for value in region.bbox_mm],
                    "spans": len(region.span_indices),
                    "drawings": len(region.drawing_indices),
                    "polylines": region.polylines,
                    "text": region.text[:120],
                }
                for region in result.regions
            ],
        }
        return result

    def _render_region(self, page: Any, bbox: BBox, region_number: int) -> List[Polyline]:
        try:
            import fitz
        except Exception:  # pragma: no cover
            return []
        x0, y0, x1, y1 = bbox
        if x1 - x0 <= 0.2 or y1 - y0 <= 0.2:
            return []
        clip = fitz.Rect(
            x0 / PT_TO_MM,
            y0 / PT_TO_MM,
            x1 / PT_TO_MM,
            y1 / PT_TO_MM,
        )
        try:
            pixmap = page.get_pixmap(
                clip=clip,
                dpi=int(self.config.render_dpi),
                colorspace=fitz.csGRAY,
                alpha=False,
            )
            samples = np.frombuffer(pixmap.samples, dtype=np.uint8)
            image = samples.reshape(pixmap.height, pixmap.width)
        except Exception:
            return []
        if image.size == 0:
            return []
        width_mm = x1 - x0
        height_mm = y1 - y0

        def to_world(px: float, py: float) -> Point:
            return (
                x0 + (px + 0.5) / max(1, pixmap.width) * width_mm,
                y0 + (py + 0.5) / max(1, pixmap.height) * height_mm,
            )

        strokes = skeletonize_and_trace(
            image,
            to_world,
            dark_threshold=self.config.binary_threshold,
            min_component_px=2,
            min_length_mm=self.config.min_polyline_length_mm,
            simplify_tolerance_mm=self.config.simplify_tolerance_mm,
        )
        return [
            Polyline(
                points=stroke,
                layer="formula",
                meta={"source": "formula_skeleton", "region": region_number},
            )
            for stroke in strokes
        ]
