"""Milestone 4 acceptance tests: real conversion progress and async web API.

Covers the staged ``convert_pdf`` callback, the background web conversion
endpoint with its poll-able status API, invalid task ids and the CLI progress
renderer.  No artificial sleeps are used to fake progress; every event comes
from a real execution node.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import load_machine_profile, load_pipeline_config
from src.pdf_pipeline import convert_pdf

DEMO_PDF = PROJECT_ROOT / "samples" / "demo_mixed_report.pdf"
EVENT_KEYS = {
    "percent",
    "current_page",
    "total_pages",
    "page_number",
    "stage",
    "message",
    "elapsed_sec",
}


def _assert_monotonic(percents: List[float]) -> None:
    assert percents, "no progress events were recorded"
    for before, after in zip(percents, percents[1:]):
        assert after >= before, f"progress went backwards: {before} -> {after}"


# ---------------------------------------------------------------------------
# 1) Pipeline callback
# ---------------------------------------------------------------------------
def test_convert_pdf_emits_real_monotonic_progress(tmp_path: Path):
    events: List[Dict[str, Any]] = []
    results = convert_pdf(
        DEMO_PDF,
        tmp_path,
        load_pipeline_config(),
        load_machine_profile(),
        pages=[1],
        progress_callback=events.append,
    )
    assert len(results) == 1
    assert len(events) >= 6

    for event in events:
        assert EVENT_KEYS <= set(event.keys())
        assert isinstance(event["percent"], float)
        assert 0.0 <= event["percent"] <= 100.0
        assert isinstance(event["current_page"], int)
        assert isinstance(event["total_pages"], int)
        assert isinstance(event["page_number"], int)
        assert isinstance(event["stage"], str) and event["stage"]
        assert isinstance(event["message"], str) and event["message"]
        assert any("\u4e00" <= char <= "\u9fff" for char in event["message"])
        assert isinstance(event["elapsed_sec"], float)
        assert event["elapsed_sec"] >= 0.0

    percents = [event["percent"] for event in events]
    _assert_monotonic(percents)
    assert percents[0] == pytest.approx(0.0)
    assert percents[-1] == pytest.approx(100.0)

    stages = {event["stage"] for event in events}
    assert {
        "init",
        "page_parse",
        "page_formula",
        "page_handwrite",
        "page_raster",
        "page_optimize",
        "done",
    } <= stages

    page_events = [event for event in events if event["stage"].startswith("page_")]
    assert page_events
    for event in page_events:
        assert event["current_page"] == 1
        assert event["total_pages"] == 1
        assert event["page_number"] == 1
        assert "第 1/1 页" in event["message"]

    elapsed = [event["elapsed_sec"] for event in events]
    _assert_monotonic(elapsed)
    assert events[-1]["stage"] == "done"


# ---------------------------------------------------------------------------
# 2) Async web conversion + polling
# ---------------------------------------------------------------------------
def test_async_web_convert_progress_and_result():
    from fastapi.testclient import TestClient

    from src.web_app import app

    with TestClient(app) as client:
        response = client.post(
            "/api/convert_async",
            data={
                "sample": "true",
                "font": "",
                "pages": "",
                "remove_dashed": "true",
                "remove_light": "true",
                "remove_footer": "true",
                "remove_placeholders": "false",
                "jitter": "0.35",
                "char_spacing": "1.15",
                "cjk_min_advance": "0.85",
                "z_up": "0.0",
                "z_down": "2.0",
                "z_speed": "3000",
                "feed_rate": "1500",
                "dwell_down_sec": "0.15",
            },
        )
        assert response.status_code == 200, response.text
        queued = response.json()
        assert queued["status"] == "queued"
        assert queued["task_id"]
        assert queued["job_id"].startswith("job_")

        task_id = queued["task_id"]
        percents: List[float] = []
        statuses: List[str] = []
        deadline = time.monotonic() + 180.0
        payload: Dict[str, Any] = {}
        while time.monotonic() < deadline:
            status_response = client.get(f"/api/convert_status/{task_id}")
            assert status_response.status_code == 200, status_response.text
            payload = status_response.json()
            for key in (
                "task_id",
                "job_id",
                "status",
                "percent",
                "current_page",
                "total_pages",
                "stage",
                "message",
                "elapsed_sec",
            ):
                assert key in payload
            assert payload["task_id"] == task_id
            assert payload["job_id"] == queued["job_id"]
            percents.append(float(payload["percent"]))
            statuses.append(str(payload["status"]))
            if payload["status"] in {"done", "error"}:
                break
            time.sleep(0.2)
        else:  # pragma: no cover - only on a hung conversion
            pytest.fail("async conversion did not finish within 180s")

        assert payload["status"] == "done", payload.get("error")
        assert payload["percent"] == pytest.approx(100.0, abs=1e-9)
        assert payload["current_page"] == 3
        assert payload["total_pages"] == 3
        assert statuses[0] in {"queued", "running"}
        _assert_monotonic(percents)
        assert payload.get("error") is None

        result = payload["result"]
        assert result["ok"] is True
        assert result["job"] == queued["job_id"]
        assert len(result["pages"]) == 3
        assert [page["page"] for page in result["pages"]] == [1, 2, 3]
        assert result.get("font", "").endswith(".tfont")

        # Preview links published by the status result must be reachable and
        # must really be the generated paper/overlay PNGs.
        for page in result["pages"]:
            for view in ("paper", "overlay"):
                image_response = client.get(page["files"][view])
                assert image_response.status_code == 200, page["files"][view]
                assert image_response.headers["content-type"].startswith("image/png")
                assert len(image_response.content) > 1000

        # The old synchronous endpoint remains available and unchanged.
        sync_response = client.post(
            "/api/convert",
            data={"sample": "true", "pages": "1", "font": ""},
        )
        assert sync_response.status_code == 200, sync_response.text
        sync_payload = sync_response.json()
        assert len(sync_payload["pages"]) == 1
        assert sync_payload["pages"][0]["files"]["paper"]


def test_invalid_convert_task_id_returns_404():
    from fastapi.testclient import TestClient

    from src.web_app import app

    with TestClient(app) as client:
        response = client.get("/api/convert_status/does-not-exist")
        assert response.status_code == 404
        assert "不存在" in response.json()["detail"]


# ---------------------------------------------------------------------------
# 3) CLI progress output
# ---------------------------------------------------------------------------
def test_cli_convert_prints_progress(tmp_path: Path):
    out_dir = tmp_path / "cli_progress"
    proc = subprocess.run(
        [
            sys.executable,
            "cli.py",
            "convert",
            "samples/demo_mixed_report.pdf",
            "--pages",
            "1",
            "--out",
            str(out_dir),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    output = proc.stdout
    assert "[convert]" in output
    assert "100.0%" in output, output
    assert "第 1/1 页" in output, output
    assert "已用" in output, output
    # The progress bar uses block glyphs and reaches the final page summary.
    assert "█" in output and "░" in output
    assert "page_01: svg=" in output

    for name in (
        "page_01.svg",
        "page_01.gcode",
        "page_01_stats.json",
        "page_01_preview_paper.png",
        "page_01_preview_overlay.png",
        "page_01_preview_toolpath.png",
        "page_01_preview.html",
    ):
        path = out_dir / name
        assert path.is_file(), f"missing {path}"
        assert path.stat().st_size > 0, f"empty {path}"
