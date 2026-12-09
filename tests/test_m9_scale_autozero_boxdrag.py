"""Milestone 9 tests:
1) Whole-page proportional scaling (content_scale) across G-code, remap, and profile.
2) Auto-zero XYZ (G92 X0 Y0 Z0) when sending a preview page.
3) Direct rectangle-box proportional scaling & positioning (scale, dx_mm, dy_mm)
   across text and vector elements, and removal of the old scrolling element list UI.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src import web_app
from src.gcode_generator import GCodeGenerator
from src.gcode_previewer import simulate_gcode
from src.grbl_sender import MOCK_PORT
from src.models import (
    LayerBundle,
    MachineProfile,
    Polyline,
    load_machine_profile,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _wait_idle(client: TestClient, timeout: float = 20.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = client.get("/api/device/status").json()
        if state.get("status") in {"IDLE", "ERROR", "STOPPED"}:
            return state
        time.sleep(0.05)
    raise AssertionError("sender did not finish in time")


def _rect_layers() -> LayerBundle:
    layers = LayerBundle()
    # 100 x 60 mm box at [20, 30] -> [120, 90]
    layers.text.append(
        Polyline(
            points=[(20.0, 30.0), (120.0, 30.0), (120.0, 90.0), (20.0, 90.0), (20.0, 30.0)],
            layer="text",
        )
    )
    return layers


# ---------------------------------------------------------------------------
# 1) Whole-page proportional scaling under both page and ink_bounds origins
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("origin_ref", ["page", "ink_bounds"])
@pytest.mark.parametrize("scale", [0.5, 1.25])
def test_whole_page_proportional_scaling(tmp_path: Path, origin_ref: str, scale: float):
    machine = MachineProfile(
        bed_width_mm=210.0,
        bed_height_mm=297.0,
        page_origin="top_left",
        origin_reference=origin_ref,
        content_scale=scale,
    )
    gcode_path = tmp_path / f"scaled_{origin_ref}_{scale}.gcode"
    stats = GCodeGenerator(machine).generate(_rect_layers(), gcode_path)

    text = gcode_path.read_text(encoding="utf-8")
    assert f"; ContentScale: {scale:.4f}" in text
    assert stats["content_scale"] == pytest.approx(scale, abs=1e-4)

    sim = simulate_gcode(gcode_path, machine)
    ink = sim.metrics["ink_bounds"]
    # Width and height must scale strictly proportionally (100 * scale, 60 * scale).
    assert ink["width_mm"] == pytest.approx(100.0 * scale, abs=0.1)
    assert ink["height_mm"] == pytest.approx(60.0 * scale, abs=0.1)
    if origin_ref == "ink_bounds":
        # Top-left ink corner (20, 30) stays pinned when anchored to ink_bounds.
        assert ink["min_x"] == pytest.approx(20.0, abs=0.1)
        assert ink["min_y"] == pytest.approx(30.0, abs=0.1)
    else:
        # Page top-left (0, 0) stays pinned, so margins scale proportionally too.
        assert ink["min_x"] == pytest.approx(20.0 * scale, abs=0.1)
        assert ink["min_y"] == pytest.approx(30.0 * scale, abs=0.1)


# ---------------------------------------------------------------------------
# 2) Sending a preview page auto-zeros XYZ (G92 X0 Y0 Z0) before motion
# ---------------------------------------------------------------------------
def test_send_preview_page_auto_zeros_xyz():
    client = TestClient(web_app.app)
    sender = web_app._sender
    old_machine = sender.machine.to_dict()
    try:
        if sender.connected:
            client.post("/api/device/disconnect")
        conn = client.post(
            "/api/device/connect",
            json={"port": MOCK_PORT, "baudrate": 115200, "mock_delay_sec": 0.0},
        )
        assert conn.status_code == 200, conn.text

        # Move away from (0, 0, 0) via jog so we can prove auto-zero resets it.
        jog = client.post(
            "/api/device/jog", json={"dx": 15.0, "dy": 20.0, "dz": 3.0, "feed": 3000}
        )
        assert jog.status_code == 200
        assert sender.position["x"] == pytest.approx(15.0, abs=1e-3)
        assert sender.position["y"] == pytest.approx(20.0, abs=1e-3)
        assert sender.position["z"] == pytest.approx(3.0, abs=1e-3)

        assert sender.mock is not None
        lines_before = len(sender.mock.received_lines)

        sample_gcode = "\n".join(
            [
                "G21",
                "G90",
                "G0 Z0.000",
                "G0 X10.000 Y10.000 F6000",
                "G1 Z2.000 F5000",
                "G1 X30.000 Y10.000 F3000",
                "G0 Z0.000",
                "G0 X0.000 Y0.000 F6000",
            ]
        )
        # Default auto_zero_xyz=True on /api/device/send
        send = client.post(
            "/api/device/send",
            json={"label": "auto_zero_test", "gcode_text": sample_gcode},
        )
        assert send.status_code == 200, send.text
        assert send.json()["auto_zero_xyz"] is True
        finished = _wait_idle(client)
        assert finished["status"] == "IDLE"

        new_lines = sender.mock.received_lines[lines_before:]
        g92_indices = [
            i for i, ln in enumerate(new_lines) if ln.startswith("G92 ") and "X0" in ln and "Y0" in ln and "Z0" in ln
        ]
        assert g92_indices, f"expected G92 X0 Y0 Z0 before motion, got {new_lines[:5]}"
        idx_g92 = g92_indices[0]
        idx_first_move = next(
            i for i, ln in enumerate(new_lines) if ln.startswith("G0 X10")
        )
        assert idx_g92 < idx_first_move

        # Explicit auto_zero_xyz=False must NOT emit G92 X0 Y0 Z0.
        lines_before2 = len(sender.mock.received_lines)
        send2 = client.post(
            "/api/device/send",
            json={
                "label": "no_auto_zero_test",
                "gcode_text": sample_gcode,
                "auto_zero_xyz": False,
            },
        )
        assert send2.status_code == 200, send2.text
        assert send2.json()["auto_zero_xyz"] is False
        finished2 = _wait_idle(client)
        assert finished2["status"] == "IDLE"
        assert not any(
            ln.startswith("G92 ") for ln in sender.mock.received_lines[lines_before2:]
        )
    finally:
        if sender.connected:
            client.post("/api/device/disconnect")
        sender.sync_machine_profile(MachineProfile.from_dict(old_machine))


# ---------------------------------------------------------------------------
# 3) Direct rectangle-box drag/scale across text + vector + lossless page scale + UI
# ---------------------------------------------------------------------------
def test_box_drag_scale_move_and_lossless_whole_page_remap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    profile_path = tmp_path / "machine_profile.yaml"
    shutil.copy(PROJECT_ROOT / "config" / "machine_profile.yaml", profile_path)
    monkeypatch.setattr(web_app, "MACHINE_PROFILE_PATH", profile_path)

    client = TestClient(web_app.app)
    sender = web_app._sender
    old_machine = sender.machine.to_dict()
    try:
        # UI uses direct box-drag controls and whole-page scale bar, NOT the old elemList.
        home = client.get("/")
        assert home.status_code == 200
        for marker in (
            "contentScalePct",
            "contentScaleRange",
            "devAutoZero",
            "elemPickToggle",
            "elemAutoApply",
            "elemPointerDown",
            "data-ehandle",
            "data-ghandle",
            "elemSelectTexts",
            "elemSelectAll",
            "elemBatchScalePct",
            "elemBatchScaleApply",
            "elemBatchGroupAnchor",
            "elem-marquee",
            "batchScaleSelected",
        ):
            assert marker in home.text, f"missing UI marker: {marker}"
        assert 'id="elemList"' not in home.text

        # Convert sample PDF page 1 at 100% scale.
        conv = client.post(
            "/api/convert",
            data={
                "sample": "true",
                "pages": "1",
                "page_origin": "top_left",
                "origin_reference": "page",
                "content_scale": "1.0",
            },
        )
        assert conv.status_code == 200, conv.text
        conv_data = conv.json()
        job_id = conv_data["job"]
        orig_ink = conv_data["pages"][0]["stats"]["ink_bounds"]

        # Fetch page elements and test box-drag scale + move on BOTH text and vector_all.
        els = client.get(f"/api/job/{job_id}/elements", params={"page": 1}).json()["elements"]
        text_el = next(e for e in els if e["kind"] == "text")
        vec_el = next(e for e in els if e["id"] == "vector_all")

        t_ob = text_el["original_bbox_mm"]
        t_ow = t_ob[2] - t_ob[0]
        t_oh = t_ob[3] - t_ob[1]

        v_ob = vec_el["original_bbox_mm"]
        v_ow = v_ob[2] - v_ob[0]
        v_oh = v_ob[3] - v_ob[1]

        upd = client.post(
            "/api/job/update_elements",
            json={
                "job_id": job_id,
                "page": 1,
                "overrides": {
                    text_el["id"]: {"scale": 1.4, "dx_mm": 12.5, "dy_mm": 6.0},
                    "vector_all": {"scale": 0.75, "dx_mm": 8.0, "dy_mm": 4.0},
                },
            },
        )
        assert upd.status_code == 200, upd.text
        by_id = {e["id"]: e for e in upd.json()["elements"]}

        t_new = by_id[text_el["id"]]
        assert t_new["scale"] == pytest.approx(1.4, abs=1e-3)
        assert t_new["dx_mm"] == pytest.approx(12.5, abs=1e-2)
        assert t_new["dy_mm"] == pytest.approx(6.0, abs=1e-2)
        assert t_new["bbox_mm"][0] == pytest.approx(t_ob[0] + 12.5, abs=0.05)
        assert t_new["bbox_mm"][1] == pytest.approx(t_ob[1] + 6.0, abs=0.05)
        assert (t_new["bbox_mm"][2] - t_new["bbox_mm"][0]) == pytest.approx(t_ow * 1.4, abs=0.05)
        assert (t_new["bbox_mm"][3] - t_new["bbox_mm"][1]) == pytest.approx(t_oh * 1.4, abs=0.05)

        v_new = by_id["vector_all"]
        assert v_new["scale"] == pytest.approx(0.75, abs=1e-3)
        assert v_new["bbox_mm"][0] == pytest.approx(v_ob[0] + 8.0, abs=0.05)
        assert v_new["bbox_mm"][1] == pytest.approx(v_ob[1] + 4.0, abs=0.05)
        assert (v_new["bbox_mm"][2] - v_new["bbox_mm"][0]) == pytest.approx(v_ow * 0.75, abs=0.05)
        assert (v_new["bbox_mm"][3] - v_new["bbox_mm"][1]) == pytest.approx(v_oh * 0.75, abs=0.05)

        # Whole-page proportional remap: 100% -> 60% -> 100% must be lossless.
        base_after_edit = upd.json()["page_data"]["stats"]["ink_bounds"]
        rm60 = client.post(
            "/api/job/remap_axes",
            json={"job_id": job_id, "content_scale": 0.6, "origin_reference": "page"},
        )
        assert rm60.status_code == 200, rm60.text
        ink60 = rm60.json()["pages"][0]["stats"]["ink_bounds"]
        assert ink60["width_mm"] == pytest.approx(base_after_edit["width_mm"] * 0.6, abs=0.2)
        assert ink60["height_mm"] == pytest.approx(base_after_edit["height_mm"] * 0.6, abs=0.2)

        rm100 = client.post(
            "/api/job/remap_axes",
            json={"job_id": job_id, "content_scale": 1.0, "origin_reference": "page"},
        )
        assert rm100.status_code == 200, rm100.text
        ink100 = rm100.json()["pages"][0]["stats"]["ink_bounds"]
        assert ink100["width_mm"] == pytest.approx(base_after_edit["width_mm"], abs=0.1)
        assert ink100["height_mm"] == pytest.approx(base_after_edit["height_mm"], abs=0.1)

        # Persist content_scale in machine_profile.yaml.
        save = client.post(
            "/api/machine_profile",
            json={
                "z_up": 0.0,
                "z_down": 2.0,
                "z_speed": 5000.0,
                "feed_rate": 3000.0,
                "rapid_rate": 6000.0,
                "content_scale": 0.85,
            },
        )
        assert save.status_code == 200, save.text
        assert load_machine_profile(profile_path).content_scale == pytest.approx(0.85, abs=1e-4)
        assert orig_ink["width_mm"] > 0

        # Batch-scale multiple text elements simultaneously with group-anchor spacing
        # (matching the frontend's batchScaleSelected / group-resize math).
        text_els = [e for e in els if e["kind"] == "text"][:3]
        assert len(text_els) >= 2
        ax = min(e["original_bbox_mm"][0] for e in text_els)
        ay = min(e["original_bbox_mm"][1] for e in text_els)
        batch_scale = 1.3
        batch_overrides = {}
        for e in text_els:
            ob = e["original_bbox_mm"]
            batch_overrides[e["id"]] = {
                "scale": batch_scale,
                "dx_mm": round((ax + (ob[0] - ax) * batch_scale) - ob[0], 3),
                "dy_mm": round((ay + (ob[1] - ay) * batch_scale) - ob[1], 3),
            }
        batch_resp = client.post(
            "/api/job/update_elements",
            json={"job_id": job_id, "page": 1, "overrides": batch_overrides},
        )
        assert batch_resp.status_code == 200, batch_resp.text
        batch_by_id = {e["id"]: e for e in batch_resp.json()["elements"]}
        for e in text_els:
            updated = batch_by_id[e["id"]]
            assert updated["scale"] == pytest.approx(batch_scale, abs=1e-3)
            ob = e["original_bbox_mm"]
            assert (updated["bbox_mm"][2] - updated["bbox_mm"][0]) == pytest.approx(
                (ob[2] - ob[0]) * batch_scale, abs=0.08
            )
            assert (updated["bbox_mm"][3] - updated["bbox_mm"][1]) == pytest.approx(
                (ob[3] - ob[1]) * batch_scale, abs=0.08
            )
    finally:
        if sender.connected:
            client.post("/api/device/disconnect")
        sender.sync_machine_profile(MachineProfile.from_dict(old_machine))


# ---------------------------------------------------------------------------
# 4) Regression: purely horizontal/vertical thin lines inside PDF clip groups
# ---------------------------------------------------------------------------
def test_clipped_horizontal_and_vertical_thin_lines_are_preserved(tmp_path: Path):
    import fitz
    from src.models import ImageConfig, NoiseFilterConfig, VectorConfig
    from src.vector_raster_engine import VectorRasterEngine, extract_drawings

    pdf_path = tmp_path / "clipped_lines.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    shape = page.new_shape()
    # Emit a PDF clip scissor around the diagram, then draw horizontal & vertical hairlines.
    page.insert_text((72, 72), "Clip Test", fontsize=12)
    # Build raw PDF content with a clip rect (q ... W n ... Q) + H/V 0.75pt black lines.
    stream = (
        b"q 50 50 400 400 re W n "
        b"0 0 0 RG 0.75 w "
        b"100 300 m 300 300 l S "
        b"200 150 m 200 350 l S "
        b"Q\n"
    )
    doc.update_stream(page.get_contents()[0], stream)
    doc.save(pdf_path)
    doc.close()

    doc2 = fitz.open(pdf_path)
    try:
        drawings = extract_drawings(doc2[0])
        engine = VectorRasterEngine(VectorConfig(), NoiseFilterConfig(), ImageConfig())
        polylines, stats = engine.build_layer(
            drawings, doc2[0].rect.width * 25.4 / 72.0, doc2[0].rect.height * 25.4 / 72.0
        )
        assert stats["kept_paths"] == 2
        assert len(polylines) == 2
        lengths = sorted(round(pl.length, 1) for pl in polylines)
        # 200 pt == 70.6 mm
        assert lengths == pytest.approx([70.6, 70.6], abs=0.5)
    finally:
        doc2.close()
