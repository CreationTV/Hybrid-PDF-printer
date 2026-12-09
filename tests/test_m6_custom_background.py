"""Milestone 6 acceptance tests: custom background import and alignment.

The custom background is a *screen-only* alignment reference.  These tests
cover upload (raster + PDF), persistent transforms, deletion, safe static file
serving, the front-end wiring, and — most importantly — prove that enabling a
background cannot change the generated G-code by a single instruction.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import src.web_app as web_app

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_PDF = PROJECT_ROOT / "samples" / "demo_mixed_report.pdf"


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
@pytest.fixture()
def web_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Tuple[TestClient, Path]:
    """Fully isolate the background directory and its in-process state."""

    output = tmp_path / "web_output"
    output.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(web_app, "WEB_OUTPUT", output)
    monkeypatch.setattr(web_app, "_BACKGROUND_STATE", web_app._default_background_state())
    monkeypatch.setattr(web_app, "_BACKGROUND_LOADED_PATH", None)
    with TestClient(web_app.app) as client:
        yield client, output


def _png_bytes(width: int = 800, height: int = 400) -> bytes:
    image = Image.new("RGB", (width, height), (247, 243, 226))
    # A couple of dark marks make the PNG a realistic reference form.
    for x in range(30, width - 30, 37):
        for y in range(20, 45):
            image.putpixel((x, y), (25, 40, 70))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _upload_png(client: TestClient) -> Dict[str, Any]:
    response = client.post(
        "/api/background/upload",
        files={"file": ("作业本横版.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["ok"] is True
    return payload["background"]


def _sync_convert(client: TestClient) -> Dict[str, Any]:
    response = client.post(
        "/api/convert",
        data={"sample": "true", "pages": "1"},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _wait_text_task(client: TestClient, task_id: str) -> Dict[str, Any]:
    deadline = time.time() + 180
    status: Dict[str, Any] = {}
    while time.time() < deadline:
        response = client.get(f"/api/convert_status/{task_id}")
        assert response.status_code == 200, response.text
        status = response.json()
        if status.get("status") in {"done", "error"}:
            break
        time.sleep(0.15)
    assert status.get("status") == "done", status
    return status["result"]


def _async_text(client: TestClient) -> Dict[str, Any]:
    response = client.post(
        "/api/text_convert_async",
        data={
            "text": "M6 自定义背景不变量测试\n第二行：Hello Plotter 2025。",
            "font_size_mm": "6.0",
            "line_spacing": "1.6",
            "paper_width_mm": "210",
            "paper_height_mm": "297",
            "jitter": "0.35",
        },
    )
    assert response.status_code == 200, response.text
    return _wait_text_task(client, response.json()["task_id"])


def _gcode_text(output: Path, result: Dict[str, Any], page: int = 1) -> str:
    path = output / result["job"] / f"page_{page:02d}.gcode"
    assert path.is_file(), path
    return path.read_text(encoding="utf-8")


def _motion_only(gcode: str) -> list[str]:
    """G-code commands without comments / timestamps (the actual toolpath)."""

    return [
        line.rstrip()
        for line in gcode.splitlines()
        if line.strip() and not line.lstrip().startswith(";")
    ]


# ---------------------------------------------------------------------------
# 1) Initial GET structure
# ---------------------------------------------------------------------------
def test_background_get_initial_structure(web_client: Tuple[TestClient, Path]):
    client, _output = web_client
    response = client.get("/api/background")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["has_background"] is False
    assert payload["enabled"] is False
    assert payload["stored_name"] == ""
    assert payload["filename"] == ""
    assert payload["url"] == ""
    assert payload["natural_width_px"] == 0
    assert payload["natural_height_px"] == 0
    assert payload["opacity"] == pytest.approx(0.55)
    assert payload["offset_x_mm"] == pytest.approx(0.0)
    assert payload["offset_y_mm"] == pytest.approx(0.0)
    assert payload["scale"] == pytest.approx(1.0)
    assert payload["fit_mode"] in {"contain", "width", "cover", "custom"}


# ---------------------------------------------------------------------------
# 2) Raster upload, dimensions, default placement, static serving
# ---------------------------------------------------------------------------
def test_background_upload_png_records_size_and_serves_file(
    web_client: Tuple[TestClient, Path]
):
    client, output = web_client
    background = _upload_png(client)

    assert background["has_background"] is True
    assert background["enabled"] is True
    assert background["filename"] == "作业本横版.png"
    assert background["natural_width_px"] == 800
    assert background["natural_height_px"] == 400
    assert background["opacity"] == pytest.approx(0.55)
    assert background["offset_x_mm"] == pytest.approx(0.0)
    assert background["offset_y_mm"] == pytest.approx(0.0)
    assert background["scale"] == pytest.approx(1.0)
    assert background["fit_mode"] == "width"
    assert background["url"] == f"/files/_backgrounds/{background['stored_name']}"
    assert Path(background["stored_name"]).name == background["stored_name"]

    stored = output / "_backgrounds" / background["stored_name"]
    assert stored.is_file() and stored.stat().st_size > 0
    state_path = output / "_backgrounds" / "state.json"
    assert state_path.is_file()
    persisted = json.loads(state_path.read_text(encoding="utf-8"))
    assert persisted["stored_name"] == background["stored_name"]
    assert persisted["natural_width_px"] == 800
    assert persisted["natural_height_px"] == 400

    served = client.get(background["url"])
    assert served.status_code == 200
    assert served.headers["content-type"].startswith("image/png")
    with Image.open(io.BytesIO(served.content)) as image:
        assert image.size == (800, 400)

    again = client.get("/api/background").json()
    assert again["has_background"] is True
    assert again["stored_name"] == background["stored_name"]

    # Path traversal attempts must never expose state.json or parent files.
    for probe in (
        "/files/_backgrounds/%2e%2e%2fstate.json",
        "/files/_backgrounds/..%5Cstate.json",
        "/files/_backgrounds/.hidden",
        "/files/_backgrounds/state.json",
        "/outputs/_backgrounds/state.json",
        f"/outputs/_backgrounds/{background['stored_name']}",
    ):
        traversal = client.get(probe)
        assert traversal.status_code == 404, (probe, traversal.status_code)


# ---------------------------------------------------------------------------
# 3) PDF page 1 -> 150 DPI PNG
# ---------------------------------------------------------------------------
def test_background_upload_pdf_renders_first_page_at_150_dpi(
    web_client: Tuple[TestClient, Path]
):
    client, output = web_client
    pdf_bytes = DEMO_PDF.read_bytes()
    response = client.post(
        "/api/background/upload",
        files={"file": ("实验报告空白表单.pdf", pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 200, response.text
    background = response.json()["background"]
    assert background["has_background"] is True
    assert background["filename"] == "实验报告空白表单.pdf"
    assert background["stored_name"].endswith(".png")

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        page = doc.load_page(0)
        expected = page.get_pixmap(
            matrix=fitz.Matrix(150 / 72.0, 150 / 72.0),
            alpha=False,
            colorspace=fitz.csRGB,
        )
        expected_size = (expected.width, expected.height)
    assert (background["natural_width_px"], background["natural_height_px"]) == expected_size
    assert expected_size == (1241, 1754)

    stored = output / "_backgrounds" / background["stored_name"]
    with Image.open(stored) as image:
        assert image.format == "PNG"
        assert image.size == expected_size
        assert image.width >= 1000 and image.height >= 1000

    served = client.get(background["url"])
    assert served.status_code == 200
    with Image.open(io.BytesIO(served.content)) as image:
        assert image.size == expected_size
        assert image.format == "PNG"


# ---------------------------------------------------------------------------
# 4) Transform round-trip, arbitrary offsets, scale range, persistence
# ---------------------------------------------------------------------------
def test_background_transform_roundtrip_and_restart_persistence(
    web_client: Tuple[TestClient, Path]
):
    client, output = web_client
    _upload_png(client)

    first = client.post(
        "/api/background/transform",
        json={
            "enabled": True,
            "opacity": 0.33,
            "offset_x_mm": -12.5,
            "offset_y_mm": 8.25,
            "scale": 2.5,
            "fit_mode": "custom",
        },
    )
    assert first.status_code == 200, first.text
    payload = first.json()
    assert payload["opacity"] == pytest.approx(0.33)
    assert payload["offset_x_mm"] == pytest.approx(-12.5)
    assert payload["offset_y_mm"] == pytest.approx(8.25)
    assert payload["scale"] == pytest.approx(2.5)
    assert payload["fit_mode"] == "custom"

    second = client.post(
        "/api/background/transform",
        json={
            "opacity": 0.72,
            "offset_x_mm": 123.45,
            "offset_y_mm": -67.89,
            "scale": 0.4,
            "fit_mode": "contain",
        },
    )
    assert second.status_code == 200, second.text
    latest = second.json()
    assert latest["offset_x_mm"] == pytest.approx(123.45)
    assert latest["offset_y_mm"] == pytest.approx(-67.89)
    assert latest["scale"] == pytest.approx(0.4)
    assert latest["opacity"] == pytest.approx(0.72)
    assert latest["fit_mode"] == "contain"

    fetched = client.get("/api/background").json()
    for key in ("enabled", "opacity", "offset_x_mm", "offset_y_mm", "scale", "fit_mode"):
        assert fetched[key] == pytest.approx(latest[key]) if isinstance(latest[key], float) else fetched[key] == latest[key]

    state = json.loads(
        (output / "_backgrounds" / "state.json").read_text(encoding="utf-8")
    )
    assert state["offset_x_mm"] == pytest.approx(123.45)
    assert state["offset_y_mm"] == pytest.approx(-67.89)
    assert state["scale"] == pytest.approx(0.4)
    assert state["opacity"] == pytest.approx(0.72)

    # Simulate a process restart: drop the in-memory cache and read from disk.
    web_app._BACKGROUND_LOADED_PATH = None
    web_app._BACKGROUND_STATE = web_app._default_background_state()
    restored = client.get("/api/background").json()
    assert restored["has_background"] is True
    assert restored["stored_name"] == latest["stored_name"]
    assert restored["offset_x_mm"] == pytest.approx(123.45)
    assert restored["offset_y_mm"] == pytest.approx(-67.89)
    assert restored["scale"] == pytest.approx(0.4)
    assert restored["opacity"] == pytest.approx(0.72)

    # No arbitrary upper bound on scale; only finite positive values.
    unbounded = client.post(
        "/api/background/transform", json={"scale": 12345.678}
    )
    assert unbounded.status_code == 200, unbounded.text
    assert unbounded.json()["scale"] == pytest.approx(12345.678)

    assert client.post("/api/background/transform", json={"scale": 0}).status_code == 400
    assert client.post("/api/background/transform", json={"scale": -2.5}).status_code == 400
    assert (
        client.post(
            "/api/background/transform", json={"opacity": 1.01}
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/background/transform", json={"offset_x_mm": "not-a-number"}
        ).status_code
        == 400
    )
    accepted_stretch = client.post(
        "/api/background/transform",
        json={"fit_mode": "stretch", "scale_x": 2.35, "scale_y": 0.48},
    )
    assert accepted_stretch.status_code == 200, accepted_stretch.text
    assert accepted_stretch.json()["fit_mode"] == "stretch"
    assert accepted_stretch.json()["scale_x"] == pytest.approx(2.35)
    assert accepted_stretch.json()["scale_y"] == pytest.approx(0.48)

    assert (
        client.post(
            "/api/background/transform", json={"fit_mode": "diagonal"}
        ).status_code
        == 400
    )


# ---------------------------------------------------------------------------
# 4b) Independent X/Y stretch: non-uniform, extreme, restart persistence
# ---------------------------------------------------------------------------
def test_background_independent_xy_stretch_roundtrip_and_restart(
    web_client: Tuple[TestClient, Path]
):
    client, output = web_client
    _upload_png(client)

    for scale_x, scale_y in ((2.35, 0.48), (8.5, 0.15)):
        response = client.post(
            "/api/background/transform",
            json={
                "scale_x": scale_x,
                "scale_y": scale_y,
                "offset_x_mm": 17.25,
                "offset_y_mm": -9.5,
                "fit_mode": "stretch",
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["scale_x"] == pytest.approx(scale_x)
        assert payload["scale_y"] == pytest.approx(scale_y)
        # Legacy mirror always tracks scale_x.
        assert payload["scale"] == pytest.approx(scale_x)
        assert payload["offset_x_mm"] == pytest.approx(17.25)
        assert payload["offset_y_mm"] == pytest.approx(-9.5)
        assert payload["fit_mode"] == "stretch"

        fetched = client.get("/api/background").json()
        assert fetched["scale_x"] == pytest.approx(scale_x)
        assert fetched["scale_y"] == pytest.approx(scale_y)
        assert fetched["scale"] == pytest.approx(scale_x)

        state = json.loads(
            (output / "_backgrounds" / "state.json").read_text(encoding="utf-8")
        )
        assert state["scale_x"] == pytest.approx(scale_x)
        assert state["scale_y"] == pytest.approx(scale_y)
        assert state["scale"] == pytest.approx(scale_x)
        assert state["fit_mode"] == "stretch"
        assert state["offset_x_mm"] == pytest.approx(17.25)
        assert state["offset_y_mm"] == pytest.approx(-9.5)

        # Simulate a process restart: drop the in-memory cache, reload disk.
        web_app._BACKGROUND_LOADED_PATH = None
        web_app._BACKGROUND_STATE = web_app._default_background_state()
        restored = client.get("/api/background").json()
        assert restored["has_background"] is True
        assert restored["scale_x"] == pytest.approx(scale_x)
        assert restored["scale_y"] == pytest.approx(scale_y)
        assert restored["scale"] == pytest.approx(scale_x)
        assert restored["offset_x_mm"] == pytest.approx(17.25)
        assert restored["offset_y_mm"] == pytest.approx(-9.5)
        assert restored["fit_mode"] == "stretch"


# ---------------------------------------------------------------------------
# 4c) Legacy ``scale`` compatibility and one-axis-only updates
# ---------------------------------------------------------------------------
def test_background_legacy_scale_syncs_both_independent_axes(
    web_client: Tuple[TestClient, Path]
):
    client, output = web_client
    _upload_png(client)

    legacy = client.post("/api/background/transform", json={"scale": 1.6})
    assert legacy.status_code == 200, legacy.text
    payload = legacy.json()
    assert payload["scale"] == pytest.approx(1.6)
    assert payload["scale_x"] == pytest.approx(1.6)
    assert payload["scale_y"] == pytest.approx(1.6)

    state = json.loads(
        (output / "_backgrounds" / "state.json").read_text(encoding="utf-8")
    )
    assert state["scale"] == pytest.approx(1.6)
    assert state["scale_x"] == pytest.approx(1.6)
    assert state["scale_y"] == pytest.approx(1.6)

    # A one-axis request only changes that axis; scale mirrors scale_x.
    independent = client.post(
        "/api/background/transform", json={"scale_x": 2.0, "scale_y": 0.25}
    )
    assert independent.status_code == 200, independent.text

    x_only = client.post(
        "/api/background/transform", json={"scale_x": 3.75}
    )
    assert x_only.status_code == 200, x_only.text
    payload = x_only.json()
    assert payload["scale_x"] == pytest.approx(3.75)
    assert payload["scale_y"] == pytest.approx(0.25)
    assert payload["scale"] == pytest.approx(3.75)

    y_only = client.post(
        "/api/background/transform", json={"scale_y": 0.6}
    )
    assert y_only.status_code == 200, y_only.text
    payload = y_only.json()
    assert payload["scale_x"] == pytest.approx(3.75)
    assert payload["scale_y"] == pytest.approx(0.6)
    assert payload["scale"] == pytest.approx(3.75)


# ---------------------------------------------------------------------------
# 4d) Old state.json without scale_x / scale_y falls back to legacy scale
# ---------------------------------------------------------------------------
def test_background_restart_falls_back_to_legacy_scale(
    web_client: Tuple[TestClient, Path]
):
    client, output = web_client
    _upload_png(client)
    state_path = output / "_backgrounds" / "state.json"
    legacy = json.loads(state_path.read_text(encoding="utf-8"))
    legacy.pop("scale_x", None)
    legacy.pop("scale_y", None)
    legacy["scale"] = 2.75
    legacy["fit_mode"] = "custom"
    state_path.write_text(json.dumps(legacy), encoding="utf-8")

    web_app._BACKGROUND_LOADED_PATH = None
    web_app._BACKGROUND_STATE = web_app._default_background_state()
    restored = client.get("/api/background").json()
    assert restored["has_background"] is True
    assert restored["scale"] == pytest.approx(2.75)
    assert restored["scale_x"] == pytest.approx(2.75)
    assert restored["scale_y"] == pytest.approx(2.75)
    assert restored["fit_mode"] == "custom"


# ---------------------------------------------------------------------------
# 4e) Invalid independent axis scales are rejected with HTTP 400
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "payload",
    [
        {"scale_x": 0},
        {"scale_x": -1.5},
        {"scale_y": 0},
        {"scale_y": -0.25},
        {"scale_x": "nan"},
        {"scale_y": "inf"},
        {"scale_x": "not-a-number"},
    ],
)
def test_background_invalid_axis_scale_returns_400(
    web_client: Tuple[TestClient, Path], payload: Dict[str, Any]
):
    client, _output = web_client
    _upload_png(client)
    before = client.get("/api/background").json()
    response = client.post("/api/background/transform", json=payload)
    assert response.status_code == 400, (payload, response.status_code, response.text)
    after = client.get("/api/background").json()
    assert after["scale_x"] == pytest.approx(before["scale_x"])
    assert after["scale_y"] == pytest.approx(before["scale_y"])


# ---------------------------------------------------------------------------
# 5) Invalid / empty uploads
# ---------------------------------------------------------------------------
def test_background_invalid_and_empty_uploads_return_400(
    web_client: Tuple[TestClient, Path]
):
    client, output = web_client
    cases = [
        ({"file": ("notes.txt", b"hello", "text/plain")}, "text"),
        ({"file": ("broken.png", b"not an image", "image/png")}, "broken raster"),
        ({"file": ("empty.png", b"", "image/png")}, "empty"),
        ({"file": ("broken.pdf", b"%PDF-1.4 not really a pdf", "application/pdf")}, "pdf"),
        ({"file": ("image.gif", _png_bytes(), "image/gif")}, "extension"),
    ]
    for files, label in cases:
        response = client.post("/api/background/upload", files=files)
        assert response.status_code == 400, (label, response.status_code, response.text)

    missing = client.post("/api/background/upload")
    assert missing.status_code == 400, missing.text

    assert client.get("/api/background").json()["has_background"] is False
    assert not list((output / "_backgrounds").glob("*.png"))


# ---------------------------------------------------------------------------
# 6) Core invariant: background NEVER affects G-code instructions
# ---------------------------------------------------------------------------
def test_background_never_changes_generated_gcode(
    web_client: Tuple[TestClient, Path]
):
    client, output = web_client

    baseline_pdf = _sync_convert(client)
    baseline_pdf_gcode = _gcode_text(output, baseline_pdf)
    assert "; Generated:" in baseline_pdf_gcode  # header is present

    _upload_png(client)
    enabled = client.post(
        "/api/background/transform",
        json={
            "enabled": True,
            "opacity": 0.55,
            "offset_x_mm": -35.5,
            "offset_y_mm": 42.25,
            "scale": 2.5,
            "fit_mode": "custom",
        },
    )
    assert enabled.status_code == 200, enabled.text
    assert enabled.json()["enabled"] is True

    background_pdf = _sync_convert(client)
    background_pdf_gcode = _gcode_text(output, background_pdf)
    assert _motion_only(background_pdf_gcode) == _motion_only(baseline_pdf_gcode)
    assert background_pdf_gcode.count("G1 Z") == baseline_pdf_gcode.count("G1 Z")
    assert "background" not in background_pdf_gcode.lower()

    # Same invariant through the async manual-text endpoint.
    disabled = client.post(
        "/api/background/transform", json={"enabled": False}
    )
    assert disabled.status_code == 200, disabled.text
    baseline_text = _async_text(client)
    baseline_text_gcode = _gcode_text(output, baseline_text)

    enabled = client.post("/api/background/transform", json={"enabled": True})
    assert enabled.status_code == 200, enabled.text
    background_text = _async_text(client)
    background_text_gcode = _gcode_text(output, background_text)

    assert _motion_only(background_text_gcode) == _motion_only(baseline_text_gcode)
    assert background_text_gcode.count("G1 Z") == baseline_text_gcode.count("G1 Z")
    assert background_text_gcode.count("G0 X") == baseline_text_gcode.count("G0 X")


# ---------------------------------------------------------------------------
# 7) DELETE clears state and stored file
# ---------------------------------------------------------------------------
def test_background_delete_clears_state_and_file(
    web_client: Tuple[TestClient, Path]
):
    client, output = web_client
    background = _upload_png(client)
    stored = output / "_backgrounds" / background["stored_name"]
    url = background["url"]
    assert stored.is_file()

    response = client.delete("/api/background")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["ok"] is True
    assert payload["deleted"] is True
    assert payload["background"]["has_background"] is False

    current = client.get("/api/background").json()
    assert current["has_background"] is False
    assert current["stored_name"] == ""
    assert current["url"] == ""
    assert current["enabled"] is False
    assert not stored.exists()
    assert client.get(url).status_code == 404

    state = json.loads(
        (output / "_backgrounds" / "state.json").read_text(encoding="utf-8")
    )
    assert state["stored_name"] == ""
    assert state["enabled"] is False
    assert not list((output / "_backgrounds").glob("*.tmp"))


# ---------------------------------------------------------------------------
# 8) Front-end controls and interaction wiring
# ---------------------------------------------------------------------------
def test_web_index_contains_background_controls_and_interaction(
    web_client: Tuple[TestClient, Path]
):
    client, _output = web_client
    response = client.get("/")
    assert response.status_code == 200
    html = response.text

    required = (
        "自定义背景（套打参考，不写入 G-code）",
        "导入背景图 / PDF",
        "拖动背景模式",
        "点图取坐标补字",
        "mix-blend-mode: multiply",
        "requestAnimationFrame",
        "pointermove",
        "grab",
        "grabbing",
        "/api/background/upload",
        "/api/background/transform",
        "bgOffsetX",
        "bgOffsetY",
        "bgScalePct",
        "bgOpacityPct",
        "适应纸宽",
        "居中铺满",
        "重置位置",
        "has_background",
        "paper-stage",
        "overflow: hidden",
    )
    for token in required:
        assert token in html, token

    assert "http://" not in html
    assert "https://" not in html


# ---------------------------------------------------------------------------
# 9) X/Y independent stretch controls + 8-handle selection box wiring
# ---------------------------------------------------------------------------
def test_web_index_contains_independent_xy_stretch_and_eight_handles(
    web_client: Tuple[TestClient, Path]
):
    client, _output = web_client
    response = client.get("/")
    assert response.status_code == 200
    html = response.text

    required = (
        "scale_x",
        "scale_y",
        "bgScaleXPct",
        "bgScaleYPct",
        "bgScaleXRange",
        "bgScaleYRange",
        "bgScaleXLive",
        "bgScaleYLive",
        "bgLockAspect",
        "锁定宽高比",
        "bgStretchFill",
        "↔ 拉伸铺满纸张",
        "object-fit: fill",
        "bg-box",
        "bg-handle",
        "pointermove",
        "pointerdown",
        "requestAnimationFrame",
        "bgTransformPayload",
    )
    for token in required:
        assert token in html, token

    for handle in ("n", "s", "e", "w", "ne", "nw", "se", "sw"):
        assert f'data-handle="{handle}"' in html, handle
    assert html.count('class="bg-handle"') >= 8

    # Independent axis number inputs must not impose an upper bound.
    for input_id in ("bgScaleXPct", "bgScaleYPct"):
        start = html.index(f'id="{input_id}"')
        tag_start = html.rindex("<input", 0, start)
        tag_end = html.index(">", start)
        assert "max=" not in html[tag_start:tag_end], input_id

