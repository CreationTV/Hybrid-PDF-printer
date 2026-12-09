"""Milestone 2 acceptance tests: handwriting layout, vector filtering,
formula skeletonisation, dedupe and the full 3-page end-to-end conversion.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import List

import fitz
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.formula_engine import FormulaEngine, TextSpan, extract_text_spans
from src.gcode_generator import GCodeGenerator
from src.handwrite_engine import HandwritingEngine
from src.models import (
    LayerBundle,
    Polyline,
    load_machine_profile,
    load_pipeline_config,
)
from src.path_optimizer import dedupe_segments, merge_polylines
from src.pdf_pipeline import convert_pdf
from src.skeleton_utils import trace_skeleton
from src.vector_raster_engine import (
    PT_TO_MM,
    VectorRasterEngine,
    extract_drawings,
)

DEMO_PDF = PROJECT_ROOT / "samples" / "demo_mixed_report.pdf"
CONFIG = load_pipeline_config()
MACHINE = load_machine_profile()


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------
def _ensure_demo_pdf() -> None:
    if DEMO_PDF.is_file():
        return
    script = PROJECT_ROOT / "scripts" / "generate_demo_pdf.py"
    spec = importlib.util.spec_from_file_location("generate_demo_pdf", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main()


@pytest.fixture(scope="session")
def handwriting() -> HandwritingEngine:
    engine = HandwritingEngine(CONFIG.handwriting, CONFIG.fonts)
    yield engine
    engine.close()


@pytest.fixture(scope="session")
def demo_output(tmp_path_factory):
    _ensure_demo_pdf()
    output_dir = tmp_path_factory.mktemp("m2_demo_output")
    results = convert_pdf(DEMO_PDF, output_dir, CONFIG, MACHINE)
    return results, output_dir


# ---------------------------------------------------------------------------
# Handwriting engine
# ---------------------------------------------------------------------------
def test_mixed_fonts_upright_and_baseline_aligned(handwriting: HandwritingEngine):
    """Primary UPM-500 and fallback UPM-1000 glyphs mix without inversion."""
    text = "工业J5=-90°µAg"
    result = handwriting.layout_text(
        text,
        origin=(20.0, 50.0),
        font_size_mm=5.0,
        bbox=(18.0, 43.0, 80.0, 52.0),
    )
    assert result.polylines, "no handwriting polylines produced"
    assert result.unresolved_chars == []
    assert result.missing_chars == ["µ"], "fallback-only char must be recorded"
    sources = {metric.source for metric in result.glyph_metrics}
    assert CONFIG.fonts.primary_path.name in sources
    assert CONFIG.fonts.fallback_path.name in sources

    baselines = [metric.baseline_mm for metric in result.glyph_metrics]
    assert max(baselines) - min(baselines) <= 0.5, "baseline jitter exceeded ±0.25mm"
    assert abs(sorted(baselines)[len(baselines) // 2] - 50.0) <= 0.25

    em = 5.0
    by_char = {metric.char: metric for metric in result.glyph_metrics}
    # Ascenders point UP (negative page-Y from baseline), descenders DOWN.
    assert by_char["A"].bbox_mm[1] < by_char["A"].baseline_mm - 0.35 * em
    assert by_char["J"].bbox_mm[1] < by_char["J"].baseline_mm - 0.35 * em
    assert by_char["g"].bbox_mm[3] > by_char["g"].baseline_mm + 0.08 * em
    assert by_char["µ"].bbox_mm[3] > by_char["µ"].baseline_mm + 0.08 * em
    # CJK body sits above the baseline.
    assert by_char["工"].bbox_mm[1] < by_char["工"].baseline_mm - 0.4 * em
    assert by_char["工"].bbox_mm[3] <= by_char["工"].baseline_mm + 0.05 * em

    for metric in result.glyph_metrics:
        assert metric.bbox_mm is not None
        assert metric.bbox_mm[2] - metric.bbox_mm[0] > 0
        if metric.char in "-=°":
            # Punctuation is legitimately short; only check it is drawable.
            continue
        assert 0.30 * em <= metric.bbox_mm[3] - metric.bbox_mm[1] <= 1.10 * em

    for polyline in result.polylines:
        for x, y in polyline.points:
            assert math.isfinite(x) and math.isfinite(y)
            assert 18.0 - 1e-6 <= x <= 80.0 + 1e-6
            assert 43.0 - 1e-6 <= y <= 52.0 + 1e-6


def test_text_auto_shrinks_inside_span(handwriting: HandwritingEngine):
    long_text = "工业机器人关节坐标系的定义与示教操作流程"
    target = (20.0, 64.0, 50.0, 72.0)
    result = handwriting.layout_text(
        long_text,
        origin=(20.0, 70.0),
        font_size_mm=6.0,
        bbox=target,
    )
    assert result.scale < 0.99, "long text should be scaled down"
    assert result.bbox is not None
    assert result.bbox[2] - result.bbox[0] <= (target[2] - target[0]) + 1e-6
    assert result.bbox[3] - result.bbox[1] <= (target[3] - target[1]) + 1e-6
    assert result.bbox[0] >= target[0] - 1e-6 and result.bbox[2] <= target[2] + 1e-6
    assert result.bbox[1] >= target[1] - 1e-6 and result.bbox[3] <= target[3] + 1e-6

    short = handwriting.layout_text(
        "J5", origin=(20.0, 90.0), font_size_mm=4.0, bbox=(20.0, 84.0, 60.0, 92.0)
    )
    assert short.scale == pytest.approx(1.0)


def test_default_char_spacing_fills_pdf_span_without_overflow(
    handwriting: HandwritingEngine,
):
    """Default CJK spacing opens a 9 pt body line up to, but never past, its
    original PDF span width.

    The compact run (factor 1.0, no CJK floor) reproduces the old ~88 % fill;
    the default run must move noticeably closer to the span width while every
    stroke stays inside the original span bbox.
    """
    _ensure_demo_pdf()
    doc = fitz.open(str(DEMO_PDF))
    try:
        spans = extract_text_spans(doc[0])
    finally:
        doc.close()
    span = next(item for item in spans if item.text.startswith("实验目的："))
    span_w = span.bbox_mm[2] - span.bbox_mm[0]
    assert span_w > 100.0  # the long 9 pt body line, not a tiny label

    compact_config = replace(
        CONFIG.handwriting,
        char_spacing_factor=1.0,
        cjk_min_advance_ratio=0.0,
    )
    compact_engine = HandwritingEngine(compact_config, CONFIG.fonts)
    try:
        compact = compact_engine.layout_span(span)
    finally:
        compact_engine.close()
    default = handwriting.layout_span(span)

    assert default.width_mm > compact.width_mm, "default spacing must open the line"
    assert abs(span_w - default.width_mm) < abs(span_w - compact.width_mm)
    assert default.width_mm <= span_w + 1e-6, "must never exceed the PDF span"
    assert default.width_mm / span_w >= 0.97, "line should now fill its span"
    assert default.bbox is not None
    assert default.bbox[0] >= span.bbox_mm[0] - 1e-6
    assert default.bbox[2] <= span.bbox_mm[2] + 1e-6
    # Glyph size is preserved: the taller-than-line constraint still governs it.
    assert default.scale == pytest.approx(compact.scale, abs=1e-9)


def test_third_level_raster_fallback_for_glyph_missing_from_both_tfonts(
    handwriting: HandwritingEngine,
):
    """∂ is absent from both .tfont files; msyh raster fallback must draw it."""
    assert not handwriting.provider.primary.has_glyph("∂")
    assert not handwriting.provider.fallback.has_glyph("∂")
    result = handwriting.layout_text(
        "∂", origin=(20.0, 40.0), font_size_mm=6.0, bbox=(20.0, 34.0, 30.0, 42.0)
    )
    assert result.polylines, "raster fallback produced no strokes"
    assert result.system_fallback_chars == ["∂"]
    assert result.missing_chars == ["∂"]
    assert result.unresolved_chars == []
    assert any(
        metric.source.endswith("(raster fallback)") for metric in result.glyph_metrics
    )
    # The second call must come from the cache and remain stable.
    again = handwriting.layout_text(
        "∂", origin=(20.0, 40.0), font_size_mm=6.0, bbox=(20.0, 34.0, 30.0, 42.0)
    )
    assert len(again.polylines) == len(result.polylines)


# ---------------------------------------------------------------------------
# Dedupe
# ---------------------------------------------------------------------------
def test_table_overlapping_borders_are_deduplicated():
    columns = [0.0, 10.0, 20.0, 30.0]
    rows = [0.0, 14.0, 28.0]
    polylines: List[Polyline] = []
    for row in range(len(rows) - 1):
        for column in range(len(columns) - 1):
            x0, x1 = columns[column], columns[column + 1]
            y0, y1 = rows[row], rows[row + 1]
            polylines.append(
                Polyline(
                    points=[(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)],
                    closed=True,
                )
            )
    before = sum(polyline.segment_count for polyline in polylines)
    merged, stats = dedupe_segments(polylines, tolerance=0.08)
    after = sum(polyline.segment_count for polyline in merged)
    assert before == 24
    assert after < before
    assert stats["before_segments"] == before
    assert stats["after_segments"] == after
    assert stats["removed_segments"] == before - after >= 10
    # A clean 3x2 grid has 4 vertical + 3 horizontal unique lines.
    assert after <= 7
    # Linemerge must chain the grid without inserting diagonal jumps between
    # disconnected segment ends (regression for a broken orientation branch).
    chains = merge_polylines(merged, tolerance=0.15)
    # Outer boundary becomes one closed loop; the two internal verticals and
    # the internal horizontal remain separate strokes.
    assert len(chains) == 4
    for chain in chains:
        for (ax, ay), (bx, by) in zip(chain.points, chain.points[1:]):
            assert abs(bx - ax) <= 1e-6 or abs(by - ay) <= 1e-6


# ---------------------------------------------------------------------------
# Vector filtering
# ---------------------------------------------------------------------------
def test_dashed_box_light_fill_and_light_stroke_removed(tmp_path: Path):
    pdf_path = tmp_path / "filters.pdf"
    doc = fitz.open()
    page = doc.new_page(width=210 / 25.4 * 72, height=297 / 25.4 * 72)
    mm = 72.0 / 25.4
    # dashed dark rectangle
    page.draw_rect(
        fitz.Rect(20 * mm, 20 * mm, 80 * mm, 50 * mm),
        color=(0.2, 0.2, 0.2),
        width=0.5,
        dashes="[3 3] 0",
    )
    # light filled panel
    page.draw_rect(
        fitz.Rect(20 * mm, 60 * mm, 80 * mm, 90 * mm),
        color=None,
        fill=(0.93, 0.93, 0.93),
    )
    # very light decorative frame
    page.draw_rect(
        fitz.Rect(10 * mm, 10 * mm, 100 * mm, 100 * mm),
        color=(0.88, 0.88, 0.88),
        width=0.8,
    )
    # real content
    page.draw_line((20 * mm, 120 * mm), (80 * mm, 120 * mm), color=(0, 0, 0), width=0.5)
    page.draw_rect(
        fitz.Rect(20 * mm, 130 * mm, 50 * mm, 150 * mm),
        color=(0.1, 0.1, 0.1),
        width=0.6,
    )
    doc.save(str(pdf_path))
    doc.close()

    doc = fitz.open(str(pdf_path))
    page = doc[0]
    drawings = extract_drawings(page)
    engine = VectorRasterEngine(CONFIG.vector, CONFIG.noise_filter, CONFIG.images)
    polylines, stats = engine.build_layer(drawings, 210.0, 297.0)
    doc.close()

    assert stats["removed_dashed"] >= 1
    assert stats["removed_light"] >= 2
    assert stats["removed_header_footer"] == 0
    assert stats["kept_paths"] >= 2
    assert polylines

    def overlaps(box, polyline) -> bool:
        pbox = polyline.bbox()
        if pbox is None:
            return False
        return not (
            pbox[2] < box[0] or box[2] < pbox[0] or pbox[3] < box[1] or box[3] < pbox[1]
        )

    assert not any(overlaps((20, 20, 80, 50), polyline) for polyline in polylines), (
        "dashed box was not filtered"
    )
    assert not any(overlaps((20, 60, 80, 90), polyline) for polyline in polylines), (
        "light fill was not filtered"
    )
    assert not any(overlaps((10, 10, 100, 100), polyline) for polyline in polylines), (
        "light decorative frame was not filtered"
    )


def test_vector_clip_scissor_is_respected(tmp_path: Path):
    """A path clipped by a PDF W/n scissor must be cropped, not drawn in full."""
    pdf_path = tmp_path / "clipped.pdf"
    doc = fitz.open()
    page = doc.new_page(width=200, height=200)
    page.draw_line((0, 0), (1, 1))
    xref = page.get_contents()[0]
    doc.update_stream(
        xref,
        b"q 10 10 100 100 re W n 0 0 m 500 500 l S Q\n"
        b"q 10 10 100 100 re W n 200 200 m 300 300 l S Q",
    )
    doc.save(str(pdf_path))
    doc.close()

    doc = fitz.open(str(pdf_path))
    page = doc[0]
    drawings = extract_drawings(page)
    doc.close()
    # The fully clipped second line is dropped; only the visible path remains.
    assert len(drawings) == 1
    assert drawings[0].clip_mm is not None
    clip = drawings[0].clip_mm

    engine = VectorRasterEngine(CONFIG.vector, CONFIG.noise_filter, CONFIG.images)
    polylines, _ = engine.build_layer(drawings, 200 * PT_TO_MM, 200 * PT_TO_MM)
    assert polylines
    for polyline in polylines:
        for x, y in polyline.points:
            assert clip[0] - 1e-6 <= x <= clip[2] + 1e-6
            assert clip[1] - 1e-6 <= y <= clip[3] + 1e-6


# ---------------------------------------------------------------------------
# Formula classification and skeleton tracing
# ---------------------------------------------------------------------------
def test_formula_classification_keeps_short_inline_text():
    engine = FormulaEngine(CONFIG.formula)
    short = TextSpan(
        index=0,
        text="J5 = -90°",
        bbox_mm=(10, 10, 30, 15),
        origin_mm=(10, 14),
        font="MicrosoftYaHei",
        size_pt=9,
        size_mm=3.17,
    )
    assert engine.is_math_span(short) is False
    for inline in ("+%", "-%", "X, Y, Z"):
        span = replace(short, text=inline)
        assert engine.is_math_span(span) is False

    complex_span = replace(short, text="∫", font="Cambria Math")
    assert engine.is_math_span(complex_span) is True
    math_font_span = replace(short, text="matrix", font="CMMI10")
    assert engine.is_math_span(math_font_span) is True
    assert engine.is_math_span(replace(short, text="∂v")) is True
    # PyMuPDF superscript flag (bit 0) is a structural math hint.
    assert engine.is_math_span(replace(short, text="2", flags=1)) is True
    assert engine.is_math_span(replace(short, text="2", flags=0)) is False


def test_jitter_is_reproducible_with_fixed_seed(handwriting: HandwritingEngine):
    kwargs = dict(origin=(20.0, 60.0), font_size_mm=5.0, seed=1234,
                  bbox=(18.0, 53.0, 90.0, 63.0))
    first = handwriting.layout_text("工业ABC", **kwargs)
    second = handwriting.layout_text("工业ABC", **kwargs)
    assert len(first.polylines) == len(second.polylines)
    for left, right in zip(first.polylines, second.polylines):
        assert left.points == right.points
    other_seed = handwriting.layout_text("工业ABC", **{**kwargs, "seed": 4321})
    assert any(
        left.points != right.points
        for left, right in zip(first.polylines, other_seed.polylines)
    )


def test_skeleton_tracer_keeps_all_branches():
    skeleton = np.zeros((21, 21), dtype=bool)
    skeleton[10, 2:19] = True
    skeleton[2:19, 10] = True
    paths = trace_skeleton(skeleton, lambda x, y: (float(x), float(y)))
    endpoints = set()
    for path in paths:
        endpoints.add(path[0])
        endpoints.add(path[-1])
    assert len(paths) >= 4
    assert (2.0, 10.0) in endpoints
    assert (18.0, 10.0) in endpoints
    assert (10.0, 2.0) in endpoints
    assert (10.0, 18.0) in endpoints


# ---------------------------------------------------------------------------
# G-code soft limits
# ---------------------------------------------------------------------------
def test_gcode_soft_limit_warning_and_strict_mode(tmp_path: Path):
    layers = LayerBundle(
        vector=[
            Polyline(points=[(10.0, 10.0), (250.0, 10.0)]),
        ]
    )
    generator = GCodeGenerator(MACHINE)
    stats = generator.generate(layers, tmp_path / "oob.gcode")
    assert stats["out_of_bounds"] is True
    assert stats["bounds"]["max_x"] > MACHINE.bed_width_mm
    assert stats["warnings"]

    strict = replace(MACHINE, strict_limits=True)
    strict_generator = GCodeGenerator(strict)
    with pytest.raises(ValueError):
        strict_generator.generate(layers, tmp_path / "oob_strict.gcode")

    # With a bottom-left work origin the machine (0,0) sits at the page's
    # bottom-left corner.  Relative GRBL work coordinates are allowed to be
    # negative; the paper itself stays fully inside the usable area.
    bottom_left = replace(MACHINE, page_origin="bottom_left")
    assert bottom_left.map_point(0.0, 0.0) == (0.0, -MACHINE.bed_height_mm)
    assert bottom_left.map_point(MACHINE.bed_width_mm, MACHINE.bed_height_mm) == (
        MACHINE.bed_width_mm,
        0.0,
    )
    assert bottom_left.machine_to_page(0.0, 0.0) == (0.0, MACHINE.bed_height_mm)
    assert bottom_left.is_inside(*bottom_left.map_point(10.0, 10.0)) is True


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------
def test_demo_pdf_three_page_conversion(demo_output):
    results, output_dir = demo_output
    assert len(results) == 3
    assert [result.page_number for result in results] == [1, 2, 3]
    assert DEMO_PDF.stat().st_size > 10_000

    for result in results:
        name = f"page_{result.page_number:02d}"
        svg_path = output_dir / f"{name}.svg"
        gcode_path = output_dir / f"{name}.gcode"
        stats_path = output_dir / f"{name}_stats.json"
        for path in (svg_path, gcode_path, stats_path):
            assert path.is_file(), f"missing {path}"
            assert path.stat().st_size > 0, f"empty {path}"
        assert result.svg_path == svg_path
        assert result.gcode_path == gcode_path
        assert result.stats_path == stats_path

        gcode = gcode_path.read_text(encoding="utf-8")
        for token in ("G21", "G90", "G0 Z0", "G1 Z2", "G0 X0.000 Y0.000"):
            assert token in gcode, f"{token} missing from {gcode_path.name}"
        assert "nan" not in gcode.lower()
        assert gcode.count("G1 Z") >= 1
        assert gcode.count("G0 X") >= 1

        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        assert stats["total_polylines"] > 0
        assert stats["pen_down_length_mm"] > 0
        assert stats["estimated_time_sec"] > 0
        assert stats["out_of_bounds"] is False
        bounds = stats["bounds"]
        assert 0.0 <= bounds["min_x"] <= bounds["max_x"] <= 210.0 + 1e-6
        assert 0.0 <= bounds["min_y"] <= bounds["max_y"] <= 297.0 + 1e-6
        for layer in ("vector", "text", "formula", "image"):
            assert layer in stats["layers"]
            assert "polylines" in stats["layers"][layer]
            assert "pen_down_mm" in stats["layers"][layer]
        assert stats["missing_chars"] == []
        assert stats["unresolved_chars"] == []

        # SVG structure: four layer groups, only <path> children.
        import xml.etree.ElementTree as ET

        root = ET.parse(svg_path).getroot()
        assert root.attrib["viewBox"] == "0 0 210.000 297.000"
        groups = {
            element.attrib.get("id"): element
            for element in root.iter()
            if element.tag.endswith("g") and element.attrib.get("id", "").startswith("layer_")
        }
        assert set(groups) == {
            "layer_vector",
            "layer_text",
            "layer_formula",
            "layer_image",
        }
        for group in groups.values():
            for child in group:
                assert child.tag.endswith("path")
                assert child.attrib["d"].startswith("M ")

    page1, page2, page3 = results

    # Page 1: dashed boxes, light frame and footer must be gone.
    vector1 = page1.stats["filter_stats"]["vector"]
    assert vector1["removed_dashed"] >= 2
    assert vector1["removed_light"] >= 1
    assert vector1["removed_header_footer"] >= 1
    assert page1.stats["filter_stats"]["images"]["image_count"] == 0
    assert page1.layers.formula == []
    text_page1 = " ".join(
        polyline.meta.get("char", "") for polyline in page1.layers.text
    )
    assert "J" in text_page1 and "5" in text_page1  # J5 = -90° went to handwriting

    # Page 2: the table's duplicated borders must be deduplicated.
    dedupe2 = page2.stats["dedupe"]
    assert dedupe2["before_segments"] > dedupe2["after_segments"]
    assert dedupe2["removed_segments"] >= 10
    assert page2.layers.formula == []
    assert page2.stats["filter_stats"]["vector"]["hatched_shapes"] >= 7
    assert page2.stats["filter_stats"]["vector"]["hatch_lines"] > 0

    # Page 3: formula + embedded images both produce real monoline paths.
    assert page3.stats["formula_regions"] >= 1
    assert len(page3.layers.formula) > 0
    assert sum(polyline.length for polyline in page3.layers.formula) > 90.0
    assert len(page3.layers.image) > 0
    assert sum(polyline.length for polyline in page3.layers.image) > 200.0
    images = page3.stats["filter_stats"]["images"]
    assert images["image_count"] == 2
    assert images["lineart_images"] >= 1
    assert images["photo_images"] >= 1
    formula_consumed = page3.stats["filter_stats"]["formula"]["consumed_drawings"]
    assert formula_consumed >= 1, "fraction/radical/bracket vectors must not be redrawn"
    assert page3.stats["filter_stats"]["vector"]["removed_formula"] == formula_consumed
