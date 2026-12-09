"""Milestone 8 tests: PDF per-element selection/font-size editing and ink_bounds origin."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src import web_app
from src.gcode_generator import GCodeGenerator
from src.gcode_previewer import simulate_gcode
from src.grbl_sender import GrblSender, MOCK_PORT
from src.models import (
    LayerBundle,
    MachineProfile,
    PipelineConfig,
    Polyline,
    load_machine_profile,
)
from src.pdf_pipeline import convert_pdf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PDF = PROJECT_ROOT / "samples" / "demo_mixed_report.pdf"


def _sample_layers() -> LayerBundle:
    layers = LayerBundle()
    # Ink spans [25, 40] -> [120, 95] mm inside a 210x297 sheet.
    layers.text.append(
        Polyline(
            points=[(25.0, 40.0), (120.0, 40.0), (120.0, 95.0), (25.0, 95.0), (25.0, 40.0)],
            layer="text",
        )
    )
    return layers


# ---------------------------------------------------------------------------
# 1) ink_bounds origin math + G-code generation + reverse simulation roundtrip
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "corner,expected_origin",
    [
        ("top_left", (25.0, 40.0)),
        ("top_right", (120.0, 40.0)),
        ("bottom_left", (25.0, 95.0)),
        ("bottom_right", (120.0, 95.0)),
    ],
)
@pytest.mark.parametrize(
    "flip_x,flip_y,swap_xy",
    [
        (False, False, False),
        (True, False, True),
        (True, True, False),
    ],
)
def test_ink_bounds_origin_roundtrip_all_corners_and_axes(
    tmp_path: Path,
    corner: str,
    expected_origin: tuple[float, float],
    flip_x: bool,
    flip_y: bool,
    swap_xy: bool,
):
    machine = MachineProfile(
        bed_width_mm=210.0,
        bed_height_mm=297.0,
        page_origin=corner,
        origin_reference="ink_bounds",
        flip_x=flip_x,
        flip_y=flip_y,
        swap_xy=swap_xy,
    )
    gcode_path = tmp_path / f"ink_{corner}_{int(flip_x)}{int(flip_y)}{int(swap_xy)}.gcode"
    stats = GCodeGenerator(machine).generate(_sample_layers(), gcode_path)

    text = gcode_path.read_text(encoding="utf-8")
    assert "; OriginRef: ink_bounds" in text
    assert "; OriginBox: 25.0000,40.0000,120.0000,95.0000" in text
    assert stats["origin_reference"] == "ink_bounds"
    assert stats["origin_page_xy"] == pytest.approx(list(expected_origin), abs=1e-3)
    assert stats["out_of_bounds"] is False

    # The chosen ink corner itself must map to machine (0, 0).
    eff = machine.with_origin_box((25.0, 40.0, 120.0, 95.0))
    assert eff.page_to_machine(*expected_origin) == pytest.approx((0.0, 0.0), abs=1e-6)

    # Reverse simulation without explicitly passing origin_box must auto-read it
    # from the G-code header and recover the exact page coordinates and origin.
    sim = simulate_gcode(gcode_path, machine)
    assert sim.metrics["origin_reference"] == "ink_bounds"
    assert sim.metrics["origin_page_xy"] == pytest.approx(list(expected_origin), abs=1e-3)
    assert sim.metrics["out_of_bounds_segments"] == 0
    assert sim.metrics["ink_bounds"]["min_x"] == pytest.approx(25.0, abs=0.05)
    assert sim.metrics["ink_bounds"]["min_y"] == pytest.approx(40.0, abs=0.05)
    assert sim.metrics["ink_bounds"]["max_x"] == pytest.approx(120.0, abs=0.05)
    assert sim.metrics["ink_bounds"]["max_y"] == pytest.approx(95.0, abs=0.05)


# ---------------------------------------------------------------------------
# 2) trace_border under ink_bounds origin starts at machine (0, 0)
# ---------------------------------------------------------------------------
def test_trace_border_with_ink_bounds_origin():
    machine = MachineProfile(
        bed_width_mm=210.0,
        bed_height_mm=297.0,
        page_origin="top_left",
        origin_reference="ink_bounds",
    )
    sender = GrblSender(machine_profile=machine)
    sender.connect(MOCK_PORT, machine_profile=machine, mock_delay_sec=0.0)
    try:
        sender.trace_border(25.0, 40.0, 120.0, 95.0, page_space=True)
        xy_moves = []
        assert sender.mock is not None
        for cmd in sender.mock.received_lines:
            if cmd.startswith(("G0 ", "G1 ")) and "X" in cmd and "Y" in cmd:
                mx = re.search(r"X(-?\d+(?:\.\d+)?)", cmd)
                my = re.search(r"Y(-?\d+(?:\.\d+)?)", cmd)
                if mx and my:
                    xy_moves.append((float(mx.group(1)), float(my.group(1))))
        assert xy_moves[0] == pytest.approx((0.0, 0.0), abs=1e-3)
        rounded = [(round(x, 3), round(y, 3)) for x, y in xy_moves]
        assert (95.0, 0.0) in rounded
        assert (95.0, 55.0) in rounded
        assert (0.0, 55.0) in rounded
        assert xy_moves[-1] == pytest.approx((0.0, 0.0), abs=1e-3)
    finally:
        sender.disconnect()


# ---------------------------------------------------------------------------
# 3) PDF per-element export, disable toggle, and individual font-size editing
# ---------------------------------------------------------------------------
def test_pdf_elements_export_toggle_and_font_size_edit(tmp_path: Path):
    config = PipelineConfig.load(PROJECT_ROOT / "config" / "pipeline_config.yaml")
    machine = MachineProfile(bed_width_mm=210.0, bed_height_mm=297.0)

    base_dir = tmp_path / "base"
    results = convert_pdf(
        SAMPLE_PDF,
        base_dir,
        pipeline_config=config,
        machine_profile=machine,
        pages=[1, 3],
    )
    assert len(results) == 2

    p1_elements_path = Path(results[0].stats["elements_path"])
    assert p1_elements_path.is_file()
    p1_doc = json.loads(p1_elements_path.read_text(encoding="utf-8"))
    p1_elems = p1_doc["elements"]
    text_elems = [e for e in p1_elems if e["kind"] == "text"]
    assert len(text_elems) >= 2
    assert any(e["id"] == "vector_all" for e in p1_elems)

    p3_doc = json.loads(Path(results[1].stats["elements_path"]).read_text(encoding="utf-8"))
    p3_kinds = {e["kind"] for e in p3_doc["elements"]}
    assert "formula" in p3_kinds or "image" in p3_kinds

    # Enlarge the first text element to 2.2x its original size, disable the second text element
    # and disable vector_all.
    t0 = text_elems[0]
    t1 = text_elems[1]
    orig_h = float(t0["bbox_mm"][3]) - float(t0["bbox_mm"][1])
    new_size = round(float(t0["original_font_size_mm"]) * 2.2, 2)

    edited_dir = tmp_path / "edited"
    edited_results = convert_pdf(
        SAMPLE_PDF,
        edited_dir,
        pipeline_config=config,
        machine_profile=machine,
        pages=[1],
        element_overrides={
            1: {
                t0["id"]: {"font_size_mm": new_size},
                t1["id"]: {"enabled": False},
                "vector_all": {"enabled": False},
            }
        },
    )
    ed_doc = json.loads(
        Path(edited_results[0].stats["elements_path"]).read_text(encoding="utf-8")
    )
    by_id = {e["id"]: e for e in ed_doc["elements"]}
    assert by_id[t0["id"]]["font_size_mm"] == pytest.approx(new_size, abs=0.01)
    assert by_id[t0["id"]]["modified"] is True
    new_h = float(by_id[t0["id"]]["bbox_mm"][3]) - float(by_id[t0["id"]]["bbox_mm"][1])
    # Enlarged text must NOT be squeezed back to the original PDF span box height.
    assert new_h > orig_h * 1.4

    assert by_id[t1["id"]]["enabled"] is False
    assert by_id[t1["id"]]["polylines"] == 0
    assert by_id["vector_all"]["enabled"] is False
    assert edited_results[0].stats["layer_polylines"]["vector"] == 0


# ---------------------------------------------------------------------------
# 4) Web API end-to-end: elements GET/POST + ink_bounds remap + live_trace + UI
# ---------------------------------------------------------------------------
def test_web_elements_and_ink_bounds_origin_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    profile_path = tmp_path / "machine_profile.yaml"
    shutil.copy(PROJECT_ROOT / "config" / "machine_profile.yaml", profile_path)
    monkeypatch.setattr(web_app, "MACHINE_PROFILE_PATH", profile_path)

    client = TestClient(web_app.app)
    sender = web_app._sender
    old_machine = sender.machine.to_dict()
    try:
        # 1) HTML exposes the new UI controls
        home = client.get("/")
        assert home.status_code == 200
        for marker in (
            "originReference",
            "ink_bounds",
            "elemPanel",
            "elemPickToggle",
            "elemApply",
            "/api/job/update_elements",
        ):
            assert marker in home.text, f"missing UI marker: {marker}"

        # 2) Convert sample PDF page 1
        conv = client.post(
            "/api/convert",
            data={
                "sample": "true",
                "pages": "1",
                "page_origin": "top_left",
                "origin_reference": "page",
                "flip_x": "false",
                "flip_y": "false",
                "swap_xy": "false",
            },
        )
        assert conv.status_code == 200, conv.text
        conv_json = conv.json()
        job_id = conv_json["job"]
        assert conv_json["pages"][0]["stats"]["origin_reference"] == "page"
        assert conv_json["pages"][0]["stats"]["origin_page_xy"] == pytest.approx([0.0, 0.0], abs=0.05)

        # 3) Fetch page elements
        el_resp = client.get(f"/api/job/{job_id}/elements", params={"page": 1})
        assert el_resp.status_code == 200, el_resp.text
        el_data = el_resp.json()
        assert el_data["kind"] == "pdf"
        text_elems = [e for e in el_data["elements"] if e["kind"] == "text"]
        assert len(text_elems) >= 2
        t0, t1 = text_elems[0], text_elems[1]
        t0_orig_h = float(t0["bbox_mm"][3]) - float(t0["bbox_mm"][1])
        target_size = max(7.5, round(float(t0["original_font_size_mm"]) * 2.0, 2))

        # 4) Edit element font size & toggle disable via POST /api/job/update_elements
        upd = client.post(
            "/api/job/update_elements",
            json={
                "job_id": job_id,
                "page": 1,
                "overrides": {
                    t0["id"]: {"font_size_mm": target_size},
                    t1["id"]: {"enabled": False},
                },
                "page_origin": "top_left",
                "origin_reference": "page",
                "flip_x": False,
                "flip_y": False,
                "swap_xy": False,
            },
        )
        assert upd.status_code == 200, upd.text
        upd_json = upd.json()
        by_id = {e["id"]: e for e in upd_json["elements"]}
        assert by_id[t0["id"]]["font_size_mm"] == pytest.approx(target_size, abs=0.01)
        assert (float(by_id[t0["id"]]["bbox_mm"][3]) - float(by_id[t0["id"]]["bbox_mm"][1])) > t0_orig_h * 1.3
        assert by_id[t1["id"]]["enabled"] is False
        assert "?v=" in upd_json["page_data"]["files"]["paper"]

        # 5) Remap axes to ink_bounds + top_left and verify ORIGIN jumps to ink corner
        remap = client.post(
            "/api/job/remap_axes",
            json={
                "job_id": job_id,
                "page_origin": "top_left",
                "origin_reference": "ink_bounds",
                "flip_x": False,
                "flip_y": False,
                "swap_xy": False,
            },
        )
        assert remap.status_code == 200, remap.text
        rm_json = remap.json()
        page_stats = rm_json["pages"][0]["stats"]
        ink = page_stats["ink_bounds"]
        assert page_stats["origin_reference"] == "ink_bounds"
        assert page_stats["origin_page_xy"] == pytest.approx([ink["min_x"], ink["min_y"]], abs=0.1)
        assert "INK:TOP_LEFT" in rm_json["axis_status"]

        # 6) Live trace reports ink_bounds origin_page_xy accurately
        sender.set_axes(
            flip_x=False,
            flip_y=False,
            swap_xy=False,
            page_origin="top_left",
            origin_reference="ink_bounds",
        )
        trace = client.get("/api/device/live_trace", params={"job_id": job_id, "page": 1})
        assert trace.status_code == 200, trace.text
        tr_json = trace.json()
        assert tr_json["origin_reference"] == "ink_bounds"
        assert tr_json["origin_page_xy"] == pytest.approx([ink["min_x"], ink["min_y"]], abs=0.1)

        # 7) Machine profile persistence saves origin_reference="ink_bounds"
        save = client.post(
            "/api/machine_profile",
            json={
                "z_up": 0.0,
                "z_down": 2.0,
                "z_speed": 5000.0,
                "feed_rate": 3000.0,
                "rapid_rate": 6000.0,
                "flip_x": False,
                "flip_y": False,
                "swap_xy": False,
                "page_origin": "top_left",
                "origin_reference": "ink_bounds",
            },
        )
        assert save.status_code == 200, save.text
        reloaded = load_machine_profile(profile_path)
        assert reloaded.origin_reference == "ink_bounds"
    finally:
        if sender.connected:
            client.post("/api/device/disconnect")
        sender.sync_machine_profile(MachineProfile.from_dict(old_machine))
