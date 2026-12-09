"""Milestone 3 acceptance tests.

Covers the real G-code reverse parser (including deliberately broken G-code),
all preview artefacts for the 3-page demo, the calibration card and the local
FastAPI web workbench.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gcode_previewer import GCodePreviewer, simulate_gcode
from src.models import MachineProfile, load_machine_profile

DEMO_PDF = PROJECT_ROOT / "samples" / "demo_mixed_report.pdf"
DEMO_OUT = PROJECT_ROOT / "output" / "demo_m3"
CALIB_OUT = PROJECT_ROOT / "output" / "calibration"
MACHINE = load_machine_profile()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _run_cli(args: list[str], timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "cli.py", *args],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


@pytest.fixture(scope="session")
def demo_artifacts() -> Path:
    """Run the exact acceptance command: cli.py convert ... --out output/demo_m3."""
    assert DEMO_PDF.is_file(), "demo PDF is missing"
    proc = _run_cli(
        ["convert", "samples/demo_mixed_report.pdf", "--out", str(DEMO_OUT)]
    )
    assert proc.returncode == 0, f"convert failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return DEMO_OUT


@pytest.fixture(scope="session")
def calibration_artifacts() -> Path:
    proc = _run_cli(["calibrate", "--out", str(CALIB_OUT)])
    assert proc.returncode == 0, f"calibrate failed:\n{proc.stdout}\n{proc.stderr}"
    return CALIB_OUT


# ---------------------------------------------------------------------------
# 1) G-code state machine vs generator stats
# ---------------------------------------------------------------------------
def test_state_machine_matches_generator_stats(demo_artifacts: Path):
    gcode_path = demo_artifacts / "page_01.gcode"
    stats_path = demo_artifacts / "page_01_stats.json"
    assert gcode_path.is_file() and stats_path.is_file()

    sim = simulate_gcode(gcode_path, MACHINE)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    metrics = sim.metrics

    assert metrics["motion_segments"] > 5000
    assert metrics["pen_down_segments"] > 5000
    assert metrics["travel_segments"] > 0
    assert metrics["pen_lift_count"] == stats["pen_lift_count"]

    for parsed_key, generator_key in (
        ("pen_down_mm", "pen_down_length_mm"),
        ("travel_mm", "travel_length_mm"),
        ("estimated_time_sec", "estimated_time_sec"),
    ):
        expected = float(stats[generator_key])
        actual = float(metrics[parsed_key])
        assert expected > 0
        assert abs(actual - expected) / expected < 0.01, (
            f"{parsed_key} mismatch: parsed={actual} generator={expected}"
        )

    assert metrics["bounds_z"] == {"min_z": 0.0, "max_z": 2.0}
    assert metrics["out_of_bounds_segments"] == 0
    assert metrics["z_down_threshold"] == pytest.approx(1.0)
    assert metrics["pen_down_rule"].startswith("z >")
    assert sim.page_width_mm == pytest.approx(210.0)
    assert sim.page_height_mm == pytest.approx(297.0)

    # Every segment carries the full diagnostic record required by M3.
    segments = sim.segments
    assert {segment.layer_hint for segment in segments} >= {"vector", "text"}
    sample = segments[0]
    assert sample.line_no > 0
    assert sample.raw_cmd.startswith("G")
    assert isinstance(sample.pen_down, bool)
    assert sample.duration_sec >= 0
    assert len(sample.start_xy) == 2 and len(sample.end_xy) == 2
    assert all(math.isfinite(value) for value in (*sample.start_xy, *sample.end_xy))


# ---------------------------------------------------------------------------
# 2) Deliberately missing pen lift must be reported as pen-down ink
# ---------------------------------------------------------------------------
def test_missing_pen_lift_is_rendered_as_pen_down(tmp_path: Path):
    gcode = tmp_path / "missing_lift.gcode"
    gcode.write_text(
        "\n".join(
            [
                "G21",
                "G90",
                "G0 Z0.000",
                "G0 X10.000 Y10.000 F3000.000",
                "G1 Z2.000 F3000.000",
                "G1 X30.000 Y10.000 F1500.000",
                "; BUG: pen lift omitted here on purpose",
                "G0 X30.000 Y20.000 F3000.000",
                "G1 X10.000 Y20.000 F1500.000",
                "G0 Z0.000",
                "M2",
                "",
            ]
        ),
        encoding="utf-8",
    )
    sim = simulate_gcode(gcode, MACHINE)
    assert sim.metrics["pen_lift_count"] == 1
    pen_segments = [segment for segment in sim.segments if segment.pen_down]
    # 1st ink stroke + the G0 reposition inside the stroke + 2nd ink stroke.
    assert len(pen_segments) == 3
    assert [segment.line_no for segment in pen_segments] == [6, 8, 9]
    assert all(segment.pen_down for segment in pen_segments)
    assert sim.metrics["pen_down_segments"] == 3
    assert sim.metrics["travel_segments"] == 1  # only the initial G0 X10 Y10
    # The dragged G0 line is real ink, so it also contributes to pen_down_mm.
    assert sim.metrics["pen_down_mm"] == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# 3) Deliberately out-of-travel G-code
# ---------------------------------------------------------------------------
def test_out_of_bounds_gcode_is_flagged(tmp_path: Path):
    gcode = tmp_path / "oob.gcode"
    gcode.write_text(
        "\n".join(
            [
                "G21",
                "G90",
                "G0 Z0.000",
                "G0 X10.000 Y10.000 F3000.000",
                "G1 Z2.000 F3000.000",
                "G1 X250.000 Y10.000 F1500.000",   # X beyond 210 mm bed
                "G1 X250.000 Y350.000 F1500.000",  # X and Y beyond bed
                "G0 Z0.000",
                "M2",
                "",
            ]
        ),
        encoding="utf-8",
    )
    sim = simulate_gcode(gcode, MACHINE)
    assert sim.metrics["out_of_bounds_segments"] >= 2
    assert sim.metrics["out_of_bounds"] is True
    assert any(segment.out_of_bounds for segment in sim.segments)
    assert sim.metrics["bounds_xy"]["max_x"] > MACHINE.bed_width_mm
    assert sim.metrics["bounds_xy"]["max_y"] > MACHINE.bed_height_mm


# ---------------------------------------------------------------------------
# 4) Both Z directions
# ---------------------------------------------------------------------------
def test_inverted_z_axis_direction_is_supported(tmp_path: Path):
    machine = MachineProfile.from_dict(
        {
            "travel": {"bed_width_mm": 210, "bed_height_mm": 297},
            "z_axis": {"z_up": 5.0, "z_down": 1.0, "z_speed": 1000},
            "motion": {"feed_rate": 1000, "rapid_rate": 2000},
        }
    )
    gcode = tmp_path / "inverted_z.gcode"
    gcode.write_text(
        "\n".join(
            [
                "G21",
                "G90",
                "G0 Z5.000",
                "G0 X10 Y10 F2000",
                "G1 Z1.000 F1000",
                "G1 X20 Y10 F1000",
                "G0 Z5.000",
                "M2",
                "",
            ]
        ),
        encoding="utf-8",
    )
    sim = simulate_gcode(gcode, machine)
    assert sim.metrics["z_down_threshold"] == pytest.approx(3.0)
    assert sim.metrics["pen_down_side"] == "low"
    assert sim.metrics["pen_down_rule"].startswith("z <")
    assert sim.metrics["pen_down_segments"] == 1
    assert sim.metrics["pen_down_mm"] == pytest.approx(10.0)


# ---------------------------------------------------------------------------
# 5) All M3 artefacts
# ---------------------------------------------------------------------------
def _non_empty(path: Path) -> None:
    assert path.is_file(), f"missing {path}"
    assert path.stat().st_size > 0, f"empty {path}"


def test_three_page_preview_artefacts(demo_artifacts: Path):
    for number in (1, 2, 3):
        stem = f"page_{number:02d}"
        for suffix in (
            ".svg",
            ".gcode",
            "_stats.json",
            "_preview_paper.png",
            "_preview_overlay.png",
            "_preview_toolpath.png",
            "_preview.html",
        ):
            _non_empty(demo_artifacts / f"{stem}{suffix}")

        paper = demo_artifacts / f"{stem}_preview_paper.png"
        with Image.open(paper) as image:
            assert image.format == "PNG"
            assert image.size == (1654, 2339), f"unexpected paper size {image.size}"
        with Image.open(demo_artifacts / f"{stem}_preview_overlay.png") as image:
            assert image.size == (1654, 2339)
        with Image.open(demo_artifacts / f"{stem}_preview_toolpath.png") as image:
            assert image.width > 1500 and image.height > 2300

        replay = (demo_artifacts / f"{stem}_preview.html").read_text(encoding="utf-8")
        assert "DecompressionStream" in replay
        assert "http://" not in replay
        assert "https://" not in replay
        assert len(replay) > 100_000

        # The final G-code really drives the metrics stored in the sidecar.
        sim = simulate_gcode(demo_artifacts / f"{stem}.gcode", MACHINE)
        sidecar = json.loads(
            (demo_artifacts / f"{stem}_sim_stats.json").read_text(encoding="utf-8")
        )
        assert sidecar["metrics"]["pen_down_mm"] == pytest.approx(
            sim.metrics["pen_down_mm"]
        )
        assert sidecar["metrics"]["pen_lift_count"] == sim.metrics["pen_lift_count"]

    index_path = demo_artifacts / "index.html"
    _non_empty(index_path)
    index = index_path.read_text(encoding="utf-8")
    for number in (1, 2, 3):
        assert f"page_{number:02d}_preview.html" in index
        assert f"page_{number:02d}_preview_paper.png" in index
    assert "动态书写回放" in index


def test_calibration_card_artefacts(calibration_artifacts: Path):
    gcode_path = calibration_artifacts / "calibration_card.gcode"
    _non_empty(gcode_path)
    gcode = gcode_path.read_text(encoding="utf-8")
    for dwell in ("G4 P0.050", "G4 P0.100", "G4 P0.150", "G4 P0.250"):
        assert dwell in gcode, f"{dwell} missing from calibration card"
    assert "G21" in gcode and "G90" in gcode

    _non_empty(calibration_artifacts / "calibration_card_preview_paper.png")
    _non_empty(calibration_artifacts / "calibration_card_preview_toolpath.png")
    _non_empty(calibration_artifacts / "calibration_card_preview.html")
    _non_empty(calibration_artifacts / "calibration_card_stats.json")

    with Image.open(calibration_artifacts / "calibration_card_preview_paper.png") as image:
        assert image.size == (472, 472)
    stats = json.loads(
        (calibration_artifacts / "calibration_card_stats.json").read_text(encoding="utf-8")
    )
    assert stats["frame_mm"] == pytest.approx(50.0)
    assert len(stats["dwell_groups"]) == 4
    assert stats["missing_chars"] == []
    assert stats["metrics"]["out_of_bounds_segments"] == 0
    assert stats["metrics"]["pen_lift_count"] > 10

    # The 60 mm card can be re-parsed as a true 60 x 60 preview.
    previewer = GCodePreviewer(MACHINE)
    sim = previewer.simulate(gcode_path, page_width_mm=60, page_height_mm=60)
    assert sim.page_width_mm == pytest.approx(60.0)
    assert sim.metrics["bounds_xy"]["max_x"] <= 60.0 + 1e-6
    assert sim.metrics["bounds_xy"]["max_y"] <= 60.0 + 1e-6


def test_cli_preview_subcommand(tmp_path: Path, demo_artifacts: Path):
    proc = _run_cli(
        [
            "preview",
            str(demo_artifacts / "page_02.gcode"),
            "--pdf",
            str(DEMO_PDF),
            "--page",
            "2",
            "--out",
            str(tmp_path),
        ]
    )
    assert proc.returncode == 0, proc.stderr
    for suffix in (
        "_preview_paper.png",
        "_preview_overlay.png",
        "_preview_toolpath.png",
        "_preview.html",
    ):
        _non_empty(tmp_path / f"page_02{suffix}")


def test_cli_fonts_subcommand():
    proc = _run_cli(["fonts", "--top", "5"])
    assert proc.returncode == 0, proc.stderr
    assert "374" in proc.stdout
    assert "如果梦万国库" in proc.stdout


# ---------------------------------------------------------------------------
# 6) Web workbench
# ---------------------------------------------------------------------------
def test_web_index_fonts_and_convert():
    from fastapi.testclient import TestClient

    from src.web_app import app

    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "中文工作台" in response.text
        assert "<!DOCTYPE html>" in response.text
        assert "http://" not in response.text
        assert "https://" not in response.text

        response = client.get("/api/fonts")
        assert response.status_code == 200
        payload = response.json()
        assert payload["total"] == 374
        assert len(payload["fonts"]) == 374
        assert payload["default"].endswith(".tfont")
        first = payload["fonts"][0]
        assert first["rank"] == 1
        assert first["glyph_count"] > 10_000
        assert first["ascii_coverage"] == first["ascii_total"]
        assert payload["fonts"][0]["file"] == payload["default"]

        response = client.post(
            "/api/convert",
            data={
                "sample": "true",
                "pages": "1",
                "font": payload["default"],
                "remove_dashed": "true",
                "remove_light": "true",
                "remove_footer": "true",
                "remove_placeholders": "false",
                "jitter": "0.35",
                "z_up": "0.0",
                "z_down": "2.0",
                "z_speed": "3000",
                "feed_rate": "1500",
                "dwell_down_sec": "0.15",
            },
        )
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["ok"] is True
        assert len(result["pages"]) == 1
        page = result["pages"][0]
        assert page["page"] == 1
        assert page["stats"]["pen_down_mm"] > 1000
        assert page["stats"]["pen_lift_count"] > 0
        assert page["files"]["gcode"].startswith("/outputs/")
        assert page["files"]["html"].endswith("_preview.html")

        # Static mount serves the generated PNG and the standalone replay.
        image_response = client.get(page["files"]["paper"])
        assert image_response.status_code == 200
        assert image_response.headers["content-type"].startswith("image/png")
        html_response = client.get(page["files"]["html"])
        assert html_response.status_code == 200
        assert "DecompressionStream" in html_response.text

        index_response = client.get(result["index_url"])
        assert index_response.status_code == 200
        assert "第 1 页" in index_response.text


def test_web_calibrate_endpoint():
    from fastapi.testclient import TestClient

    from src.web_app import app

    with TestClient(app) as client:
        response = client.post(
            "/api/calibrate",
            data={
                "z_up": "0.0",
                "z_down": "2.0",
                "z_speed": "3000",
                "feed_rate": "1500",
                "dwell_down_sec": "0.15",
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["ok"] is True
        assert payload["metrics"]["pen_down_mm"] > 0
        gcode_response = client.get(payload["files"]["gcode"])
        assert gcode_response.status_code == 200
        assert "G4 P0.250" in gcode_response.text
