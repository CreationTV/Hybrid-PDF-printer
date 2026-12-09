"""Milestone 5 acceptance tests: X/Y flips and the manual text / overlay editor.

Covered:
* ``flip_x`` / ``flip_y`` / ``swap_xy`` round-trip through the real ``.gcode``
  and the reverse-parsing previewer (error < 0.02 mm, no soft-limit overflow);
* USB ``GrblSender.trace_border`` uses the same flipped machine profile as the
  G-code and stays pen-up;
* ``GET/POST /api/machine_profile`` persistence (temporary profile file);
* manual text pipeline wrapping / pagination / previews / progress;
* ``POST /api/text_convert_async`` -> status polling -> ``/api/device/send``;
* ``cli.py text`` visual demo output;
* PDF ``manual_overlays`` fill-in on the stripped placeholder.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.web_app as web_app
from src.calibration_card import build_calibration_card
from src.gcode_generator import GCodeGenerator
from src.gcode_previewer import simulate_gcode
from src.grbl_sender import MOCK_PORT, GrblSender
from src.models import LayerBundle, MachineProfile, Polyline, load_machine_profile, load_pipeline_config
from src.pdf_pipeline import convert_pdf
from src.text_editor_pipeline import convert_text

DEMO_PDF = PROJECT_ROOT / "samples" / "demo_mixed_report.pdf"
PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
G0_RE = re.compile(r"^G0 X(-?\d+(?:\.\d+)?) Y(-?\d+(?:\.\d+)?)")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _page_points() -> List[Tuple[float, float]]:
    return [(10.0, 20.0), (55.5, 33.25), (120.0, 180.0), (199.0, 280.0)]


def _generate_line(machine: MachineProfile, tmp_path: Path) -> Tuple[Path, Dict[str, Any]]:
    path = tmp_path / f"flip_{int(machine.flip_x)}{int(machine.flip_y)}{int(machine.swap_xy)}.gcode"
    stats = GCodeGenerator(machine).generate(
        LayerBundle(text=[Polyline(_page_points())]), path
    )
    return path, stats


def _pen_segments(path: Path, machine: MachineProfile):
    sim = simulate_gcode(path, machine)
    return sim, [segment for segment in sim.segments if segment.pen_down]


# ---------------------------------------------------------------------------
# 1) X/Y flip + swap round-trip
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "flip_x,flip_y,swap_xy",
    [
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (False, False, True),
        (True, True, True),
    ],
)
def test_flip_swap_gcode_coordinates_and_roundtrip(
    tmp_path: Path, flip_x: bool, flip_y: bool, swap_xy: bool
):
    machine = MachineProfile(flip_x=flip_x, flip_y=flip_y, swap_xy=swap_xy)
    gcode_path, stats = _generate_line(machine, tmp_path)

    # The very first G0 must already target the transformed first point.
    first_g0 = next(
        line
        for line in gcode_path.read_text(encoding="utf-8").splitlines()
        if line.startswith("G0 X")
    )
    match = G0_RE.match(first_g0)
    assert match is not None, first_g0
    actual_first = (float(match.group(1)), float(match.group(2)))
    expected_first = machine.page_to_machine(*_page_points()[0])
    assert actual_first == pytest.approx(expected_first, abs=1e-3)

    # ``flip_x`` / ``flip_y`` only invert the motor direction signs on the
    # page-to-machine mapping; they never translate the work origin.
    x0, y0 = _page_points()[0]
    if swap_xy:
        expected_x = -y0 if flip_y else y0
        expected_y = -x0 if flip_x else x0
        assert actual_first == pytest.approx((expected_x, expected_y), abs=1e-3)
    elif flip_x and not flip_y:
        assert actual_first[0] == pytest.approx(-x0, abs=1e-3)
        assert actual_first[1] == pytest.approx(y0, abs=1e-3)
    elif flip_y and not flip_x:
        assert actual_first[1] == pytest.approx(-y0, abs=1e-3)
        assert actual_first[0] == pytest.approx(x0, abs=1e-3)

    # No soft-limit overflow anywhere.
    assert stats["out_of_bounds"] is False
    x_min, y_min, x_max, y_max = machine.limits()
    assert stats["bounds"]["min_x"] >= x_min - 1e-6
    assert stats["bounds"]["min_y"] >= y_min - 1e-6
    assert stats["bounds"]["max_x"] <= x_max + 1e-6
    assert stats["bounds"]["max_y"] <= y_max + 1e-6

    # Reverse parsing restores every page point to < 0.02 mm.
    _sim, segments = _pen_segments(gcode_path, machine)
    points = _page_points()
    assert len(segments) == len(points) - 1
    for index, segment in enumerate(segments):
        start = segment.start_xy
        end = segment.end_xy
        assert math.hypot(start[0] - points[index][0], start[1] - points[index][1]) < 0.02
        assert math.hypot(end[0] - points[index + 1][0], end[1] - points[index + 1][1]) < 0.02


def test_calibration_card_honours_flip_and_swap(tmp_path: Path):
    machine = MachineProfile(flip_x=True, flip_y=True, swap_xy=True, bed_width_mm=210, bed_height_mm=297)
    result = build_calibration_card(machine, tmp_path)
    metrics = result.simulation.metrics
    assert metrics["out_of_bounds"] is False
    assert metrics["axis_status"] == "ORIGIN=TOP_LEFT | FLIP: X=ON Y=ON | SWAP=ON"
    assert result.info["axis_status"] == metrics["axis_status"]
    # Every pen stroke must round-trip inside the 60x60 card.
    for segment in result.simulation.pen_segments():
        assert -0.02 <= segment.start_xy[0] <= 60.02
        assert -0.02 <= segment.start_xy[1] <= 60.02


# ---------------------------------------------------------------------------
# 2) Border tracing shares the flipped machine profile
# ---------------------------------------------------------------------------
def test_trace_border_matches_flipped_gcode_and_stays_pen_up(tmp_path: Path):
    machine = MachineProfile(flip_x=True, flip_y=True)
    page_rect = (20.0, 30.0, 180.0, 260.0)
    polyline = Polyline(
        [
            (page_rect[0], page_rect[1]),
            (page_rect[2], page_rect[1]),
            (page_rect[2], page_rect[3]),
            (page_rect[0], page_rect[3]),
            (page_rect[0], page_rect[1]),
        ]
    )
    gcode_path = tmp_path / "flip_border.gcode"
    stats = GCodeGenerator(machine).generate(
        LayerBundle(vector=[polyline]), gcode_path
    )
    assert stats["out_of_bounds"] is False

    sim = simulate_gcode(gcode_path, machine)
    machine_points: List[Tuple[float, float]] = []
    for segment in sim.pen_segments():
        machine_points.extend([segment.start_machine, segment.end_machine])
    expected = {
        "min_x": min(point[0] for point in machine_points),
        "min_y": min(point[1] for point in machine_points),
        "max_x": max(point[0] for point in machine_points),
        "max_y": max(point[1] for point in machine_points),
    }
    assert expected == pytest.approx(
        {
            "min_x": -page_rect[2],
            "min_y": -page_rect[3],
            "max_x": -page_rect[0],
            "max_y": -page_rect[1],
        },
        abs=1e-3,
    )

    sender = GrblSender(machine)
    sender.connect(MOCK_PORT, mock_delay_sec=0.0)
    try:
        state = sender.trace_border(*page_rect)
        lines = sender.mock.received_lines
        assert not any(command.startswith("G1") for command in lines)
        assert [command for command in lines if "Z" in command] == ["G0 Z0.000"]
        corners = [
            (float(m.group(1)), float(m.group(2)))
            for m in (G0_RE.match(command) for command in lines)
            if m is not None
        ]
        assert corners == [
            (expected["min_x"], expected["min_y"]),
            (expected["max_x"], expected["min_y"]),
            (expected["max_x"], expected["max_y"]),
            (expected["min_x"], expected["max_y"]),
            (expected["min_x"], expected["min_y"]),
        ]
        assert state["trace_bounds"] == pytest.approx(expected, abs=1e-3)
    finally:
        sender.disconnect()


# ---------------------------------------------------------------------------
# 3) Machine profile persistence API (temporary file)
# ---------------------------------------------------------------------------
def test_machine_profile_api_persists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    profile_path = tmp_path / "machine_profile.yaml"
    shutil.copy(PROJECT_ROOT / "config" / "machine_profile.yaml", profile_path)
    monkeypatch.setattr(web_app, "MACHINE_PROFILE_PATH", profile_path)
    client = TestClient(web_app.app)

    initial = client.get("/api/machine_profile")
    assert initial.status_code == 200
    assert initial.json()["profile"]["flip_x"] is False

    response = client.post(
        "/api/machine_profile",
        json={
            "z_up": -0.5,
            "z_down": 2.5,
            "z_speed": 2800,
            "feed_rate": 1400,
            "flip_x": True,
            "flip_y": True,
            "swap_xy": True,
        },
    )
    assert response.status_code == 200, response.text
    profile = response.json()["profile"]
    assert profile["flip_x"] is True
    assert profile["flip_y"] is True
    assert profile["swap_xy"] is True
    assert profile["axis_status"] == "ORIGIN=TOP_LEFT | FLIP: X=ON Y=ON | SWAP=ON"

    reloaded = MachineProfile.load(profile_path)
    assert reloaded.flip_x and reloaded.flip_y and reloaded.swap_xy
    assert reloaded.z_down == pytest.approx(2.5)
    assert reloaded.feed_rate == pytest.approx(1400)

    again = client.get("/api/machine_profile").json()["profile"]
    assert again["flip_x"] is True
    assert again["z_up"] == pytest.approx(-0.5)


# ---------------------------------------------------------------------------
# 4) Manual text pipeline: wrapping, pagination, previews, progress
# ---------------------------------------------------------------------------
def _long_text() -> str:
    paragraph = (
        "实验数据记录：J1=15°，J2=-30°，J3=45°；"
        "Hello World, robotics lab report 2024!\n"
    )
    return (
        "工业机器人实验报告\n\n"
        + paragraph * 18
        + "第二段：机械臂末端执行器在笛卡尔坐标系中的运动轨迹验证。\n"
        + "符号测试：± × ÷ ≤ ≥ ≠ ∞ ∑ ∫ √ → ← ↑ ↓\n\n"
        + "备注：Robotics Lab, A4 手写体排版与自动分页测试。\n"
    ) * 2


def test_manual_text_pipeline_multipage_previews_and_progress(tmp_path: Path):
    events: List[Dict[str, Any]] = []
    results = convert_text(
        _long_text(),
        tmp_path,
        load_pipeline_config(),
        load_machine_profile(),
        font_size_mm=8.0,
        line_spacing=1.8,
        margin_left_mm=20,
        margin_right_mm=20,
        margin_top_mm=20,
        margin_bottom_mm=20,
        jitter_strength=0.35,
        render_previews=True,
        progress_callback=events.append,
    )
    assert len(results) >= 2

    percents = [event["percent"] for event in events]
    assert percents[0] == pytest.approx(0.0)
    assert percents[-1] == pytest.approx(100.0)
    assert all(after >= before for before, after in zip(percents, percents[1:]))
    assert {"layout", "render", "preview", "done"} <= {event["stage"] for event in events}

    for result in results:
        stem = f"page_{result.page_number:02d}"
        for suffix in (
            ".svg",
            ".gcode",
            "_stats.json",
            "_preview_paper.png",
            "_preview_toolpath.png",
            "_preview.html",
        ):
            path = tmp_path / f"{stem}{suffix}"
            assert path.is_file() and path.stat().st_size > 0, path
        assert result.stats["out_of_bounds"] is False
        assert result.stats["total_polylines"] > 0
        svg = (tmp_path / f"{stem}.svg").read_text(encoding="utf-8")
        assert svg.lstrip().startswith("<?xml") or "<svg" in svg
        gcode = (tmp_path / f"{stem}.gcode").read_text(encoding="utf-8")
        assert "G21" in gcode and "M2" in gcode
    assert (tmp_path / "index.html").is_file()


def test_web_text_async_then_device_send(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Keep the async text job output inside tmp_path to avoid polluting output/web.
    monkeypatch.setattr(web_app, "WEB_OUTPUT", tmp_path)
    client = TestClient(web_app.app)
    sender = web_app._sender
    if sender.connected:
        sender.disconnect()

    start = client.post(
        "/api/text_convert_async",
        data={
            "text": "M5 手动文字直发测试\n第二段：J1=15°，J2=-30°，OK!\n",
            "font_size_mm": "5.5",
            "line_spacing": "1.6",
            "flip_x": "true",
            "flip_y": "false",
            "z_up": "0",
            "z_down": "2",
            "z_speed": "3000",
            "feed_rate": "1500",
        },
    )
    assert start.status_code == 200, start.text
    payload = start.json()
    task_id = payload["task_id"]
    job_id = payload["job_id"]

    status: Dict[str, Any] = {}
    deadline = time.time() + 90
    while time.time() < deadline:
        status = client.get(f"/api/convert_status/{task_id}").json()
        if status["status"] in {"done", "error"}:
            break
        time.sleep(0.2)
    assert status.get("status") == "done", status
    assert status["percent"] == pytest.approx(100.0)
    assert status["result"]["pages"]

    connect = client.post(
        "/api/device/connect",
        json={
            "port": MOCK_PORT,
            "z_up": 0,
            "z_down": 2,
            "z_speed": 3000,
            "feed_rate": 1500,
            "flip_x": True,
            "flip_y": False,
            "mock_delay_sec": 0.0,
        },
    )
    assert connect.status_code == 200, connect.text
    try:
        send = client.post(
            "/api/device/send",
            json={"job_id": job_id, "pages": [status["result"]["pages"][0]["page"]]},
        )
        assert send.status_code == 200, send.text
        assert send.json()["status"] == "RUNNING"

        deadline = time.time() + 90
        final: Dict[str, Any] = {}
        while time.time() < deadline:
            final = client.get("/api/device/status").json()
            if final["status"] in {"IDLE", "ERROR", "STOPPED"}:
                break
            time.sleep(0.25)
        assert final.get("status") == "IDLE", final
        assert final["progress_pct"] == pytest.approx(100.0)
        assert final["overall_lines_done"] == final["overall_total_lines"]
    finally:
        client.post("/api/device/disconnect")


def test_cli_text_generates_demo_output():
    output_dir = PROJECT_ROOT / "output" / "demo_m5_text"
    shutil.rmtree(output_dir, ignore_errors=True)
    paragraph = (
        "工业机器人关节结构与示教操作实验报告\n\n"
        "一、实验目的：掌握六自由度工业机器人关节坐标系的定义，熟悉示教器 "
        "DEADMAN 使能开关、COORD 坐标系切换与 SHIFT 组合键的操作流程。\n\n"
        "二、实测数据：J1=15°, J2=-30°, J3=45°, J4=0°, J5=-90°, J6=180°。\n\n"
        "三、结论：Hello World · 手写体自动换行与多页分页演示，Robotics Lab 2024。\n\n"
    )
    text = paragraph * 4
    command = [
        str(PYTHON),
        str(PROJECT_ROOT / "cli.py"),
        "text",
        "--text",
        text,
        "--out",
        str(output_dir),
        "--font-size",
        "6.5",
        "--line-spacing",
        "1.7",
        "--flip-x",
        "--flip-y",
    ]
    proc = subprocess.run(
        command, cwd=str(PROJECT_ROOT), capture_output=True, text=True, encoding="utf-8"
    )
    assert proc.returncode == 0, proc.stderr
    assert (output_dir / "page_01.gcode").is_file()
    assert (output_dir / "page_01.svg").is_file()
    assert (output_dir / "page_01_preview_paper.png").is_file()
    assert (output_dir / "page_01_preview_toolpath.png").is_file()
    assert (output_dir / "page_01_preview.html").is_file()
    assert (output_dir / "page_02.gcode").is_file(), proc.stdout
    assert (output_dir / "page_02_preview_paper.png").is_file()
    assert (output_dir / "index.html").is_file()
    gcode = (output_dir / "page_01.gcode").read_text(encoding="utf-8")
    assert "FLIP: X=ON Y=ON" in gcode


# ---------------------------------------------------------------------------
# 5) PDF fill-in overlays replace stripped placeholders
# ---------------------------------------------------------------------------
def test_pdf_manual_overlays_add_handwriting(tmp_path: Path):
    config = load_pipeline_config()
    config.noise_filter.remove_placeholders = True
    machine = load_machine_profile()

    baseline = convert_pdf(
        DEMO_PDF, tmp_path / "baseline", config, machine, pages=[1]
    )[0]
    result = convert_pdf(
        DEMO_PDF,
        tmp_path / "overlay",
        config,
        machine,
        pages=[1],
        manual_overlays=[
            {
                "page": 1,
                "x_mm": 25.0,
                "y_mm": 205.0,
                "text": "J1=15°, J2=-30°, J3=45°, J4=0°",
                "font_size_mm": 4.0,
                "max_width_mm": 120.0,
            },
            {
                "page": 1,
                "x_mm": 25.0,
                "y_mm": 237.0,
                "text": "异常：J5 回零偏移 0.2 mm，已重新校准。",
                "font_size_mm": 4.0,
                "max_width_mm": 120.0,
            },
        ],
    )[0]

    assert baseline.stats["manual_overlay_count"] == 0
    assert result.stats["manual_overlay_count"] == 2
    assert len(result.stats["manual_overlays"]) == 2
    assert result.stats["layer_polylines"]["text"] > baseline.stats["layer_polylines"]["text"]
    assert result.stats["pen_down_length_mm"] > baseline.stats["pen_down_length_mm"]
    assert result.stats["out_of_bounds"] is False
    assert all(info["polylines"] > 0 for info in result.stats["manual_overlays"])
    assert result.gcode_path.is_file()

    # Visual acceptance output: output/demo_m5_pdf_overlay with previews.
    demo_dir = PROJECT_ROOT / "output" / "demo_m5_pdf_overlay"
    shutil.rmtree(demo_dir, ignore_errors=True)
    demo = convert_pdf(
        DEMO_PDF,
        demo_dir,
        config,
        machine,
        pages=[1],
        manual_overlays=[
            {
                "page": 1,
                "x_mm": 25.0,
                "y_mm": 205.0,
                "text": "J1=15°, J2=-30°, J3=45°, J4=0°",
                "font_size_mm": 4.0,
                "max_width_mm": 120.0,
            },
            {
                "page": 1,
                "x_mm": 25.0,
                "y_mm": 237.0,
                "text": "异常：J5 回零偏移 0.2 mm，已重新校准。",
                "font_size_mm": 4.0,
                "max_width_mm": 120.0,
            },
        ],
    )[0]
    from src.gcode_previewer import GCodePreviewer, build_preview_index

    previewer = GCodePreviewer(machine)
    sim, paths = previewer.preview_file(
        demo.gcode_path,
        demo_dir,
        pdf_path=DEMO_PDF,
        pdf_page=1,
        stem="page_01",
        write_overlay=True,
        write_html=True,
        write_stats=True,
    )
    assert paths["paper"].is_file()
    assert paths["overlay"].is_file()
    assert paths["toolpath"].is_file()
    assert paths["html"].is_file()
    index_path = build_preview_index(
        demo_dir,
        [{"page": 1, "stats": sim.metrics}],
        source_pdf=str(DEMO_PDF),
        title="M5 PDF 补字填空 · 写前预览总览",
    )
    assert index_path.is_file()
