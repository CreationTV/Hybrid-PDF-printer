"""Milestone 5 acceptance tests: unlimited realtime speed control.

Covered:
* extreme values (``0.5`` / ``0.25`` / ``100000`` / ``80000`` / ``12.5``) survive
  the G-code generator, :class:`GrblSender` and the Web API unchanged;
* ``rapid_rate < feed_rate`` is never silently rewritten;
* editing ``speed_scale`` / ``override_feed_rate`` while ``mock:grbl`` is
  streaming changes the ``F`` words on the wire for the very next line;
* ``GET/POST /api/device/speed`` (including ``persist``) and
  ``POST /api/device/feed_override`` (0x90..0x94 bytes);
* ``cli.py convert --feed-rate ... --rapid-rate ... --z-speed ...``.
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.web_app as web_app
from src.gcode_generator import GCodeGenerator
from src.grbl_sender import FEED_OVERRIDE_BYTES, MOCK_PORT, GrblSender
from src.models import LayerBundle, MachineProfile, Polyline, load_machine_profile

SAMPLE_PDF = PROJECT_ROOT / "samples" / "demo_mixed_report.pdf"
PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
G1_XY_F_RE = re.compile(r"^G1 X[-0-9.]+ Y[-0-9.]+ F([0-9.]+)$")


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------
def wait_for(
    predicate: Callable[[], Any],
    timeout: float = 20.0,
    interval: float = 0.01,
    message: str = "condition not met",
) -> Any:
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError(f"timeout after {timeout:.1f}s: {message}")


def wait_sender(sender: GrblSender, statuses: set[str], timeout: float = 30.0) -> Dict[str, Any]:
    def probe() -> Optional[Dict[str, Any]]:
        state = sender.get_state()
        return state if state["status"] in statuses else None

    return wait_for(probe, timeout=timeout, message=f"status not in {statuses}")


def make_speed_gcode(line_count: int = 80, feed: float = 1500.0) -> str:
    lines = [
        "G21",
        "G90",
        "G0 Z0.000",
        "G0 X1.000 Y1.000 F3000.000",
    ]
    for index in range(line_count):
        lines.append(
            f"G1 X{1.0 + index * 0.01:.3f} Y1.000 F{feed:.3f}"
        )
    lines.extend(["G1 Z2.000 F3000.000", "G0 Z0.000", "M2", ""])
    return "\n".join(lines)


def generated_gcode_text(machine: MachineProfile, tmp_path: Path) -> str:
    path = tmp_path / "speed.gcode"
    GCodeGenerator(machine).generate(
        LayerBundle(
            text=[
                Polyline([(10.0, 20.0), (40.0, 30.0), (80.0, 120.0)]),
            ]
        ),
        path,
    )
    return path.read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def clean_device() -> Any:
    """Never leak the module-level sender or extreme speeds between tests."""

    sender = web_app._sender
    try:
        if sender.connected:
            sender.disconnect()
    except Exception:
        pass
    yield
    try:
        if sender.connected:
            sender.disconnect()
    except Exception:
        pass
    try:
        sender.set_speed(
            feed_rate=1500.0,
            rapid_rate=3000.0,
            z_speed=3000.0,
            jog_speed=3000.0,
            speed_scale=1.0,
            clear_overrides=True,
        )
        sender._jog_speed_is_custom = False  # noqa: SLF001 - test cleanup
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 1) Generator preserves extreme / inverted speeds exactly
# ---------------------------------------------------------------------------
def test_generator_preserves_extreme_and_inverted_speeds(tmp_path: Path):
    machine = MachineProfile(
        feed_rate=0.5,
        rapid_rate=0.25,
        z_speed=80000.0,
        include_header_comments=False,
        include_dwell=False,
    )
    text = generated_gcode_text(machine, tmp_path)
    assert "F0.500" in text
    assert "F0.250" in text
    assert "F80000.000" in text

    huge = MachineProfile(
        feed_rate=100000.0,
        rapid_rate=5000.0,
        z_speed=80000.0,
        include_header_comments=False,
        include_dwell=False,
    )
    huge_text = generated_gcode_text(huge, tmp_path)
    assert "F100000.000" in huge_text
    assert "F5000.000" in huge_text
    assert "F80000.000" in huge_text
    # rapid_rate < feed_rate must survive untouched.
    assert huge.rapid_rate == pytest.approx(5000.0)
    assert huge.feed_rate == pytest.approx(100000.0)


# ---------------------------------------------------------------------------
# 2) GrblSender accepts any finite positive speed without clamping
# ---------------------------------------------------------------------------
def test_sender_set_speed_has_no_bounds_and_allows_disconnected():
    sender = GrblSender(load_machine_profile())
    initial = sender.get_speed()
    assert initial["speed_scale"] == pytest.approx(1.0)

    snapshot = sender.set_speed(
        feed_rate=0.5,
        rapid_rate=0.25,
        z_speed=80000.0,
        jog_speed=0.125,
        speed_scale=12.5,
    )
    assert snapshot["feed_rate"] == pytest.approx(0.5)
    assert snapshot["rapid_rate"] == pytest.approx(0.25)
    assert snapshot["z_speed"] == pytest.approx(80000.0)
    assert snapshot["jog_speed"] == pytest.approx(0.125)
    assert snapshot["speed_scale"] == pytest.approx(12.5)
    assert snapshot["rapid_rate"] < snapshot["feed_rate"]
    assert sender.machine.feed_rate == pytest.approx(0.5)
    assert sender.machine.rapid_rate == pytest.approx(0.25)
    assert sender.machine.z_speed == pytest.approx(80000.0)

    state = sender.get_state()
    assert state["speed"]["feed_rate"] == pytest.approx(snapshot["feed_rate"])
    assert state["speed"]["rapid_rate"] == pytest.approx(snapshot["rapid_rate"])
    assert state["speed"]["z_speed"] == pytest.approx(snapshot["z_speed"])
    assert state["speed"]["jog_speed"] == pytest.approx(snapshot["jog_speed"])
    assert state["speed"]["speed_scale"] == pytest.approx(snapshot["speed_scale"])

    overridden = sender.set_speed(
        override_feed_rate=25000.0,
        override_rapid_rate=1.5,
        override_z_speed=70000.0,
    )
    assert overridden["override_feed_rate"] == pytest.approx(25000.0)
    assert overridden["override_rapid_rate"] == pytest.approx(1.5)
    assert overridden["override_z_speed"] == pytest.approx(70000.0)

    cleared = sender.set_speed(clear_overrides=True, speed_scale=1.0)
    assert cleared["override_feed_rate"] is None
    assert cleared["override_rapid_rate"] is None
    assert cleared["override_z_speed"] is None

    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            sender.set_speed(feed_rate=bad)
        with pytest.raises(ValueError):
            sender.set_speed(speed_scale=bad)


# ---------------------------------------------------------------------------
# 3) Realtime line rewriting while mock:grbl is streaming
# ---------------------------------------------------------------------------
def test_live_speed_scale_rewrites_next_line_on_the_wire():
    sender = GrblSender(load_machine_profile())
    sender.connect(MOCK_PORT, mock_delay_sec=0.01)
    try:
        sender.start_job([{"label": "scale", "gcode_text": make_speed_gcode(120)}])
        wait_for(
            lambda: sender.get_state()["current_line"] >= 12,
            timeout=10,
            message="job did not start streaming",
        )
        sender.set_speed(speed_scale=2.5)

        final = wait_sender(sender, {"IDLE", "ERROR"})
        assert final["status"] == "IDLE", final.get("last_error")

        feed_values = [
            float(match.group(1))
            for match in (
                G1_XY_F_RE.match(line) for line in sender.mock.received_lines
            )
            if match is not None
        ]
        assert len(feed_values) >= 100
        assert feed_values[0] == pytest.approx(1500.0)
        assert 1500.0 in feed_values
        assert 3750.0 in feed_values
        # The tail (after the live change) must be scaled.
        assert feed_values[-1] == pytest.approx(3750.0)
        assert feed_values.index(3750.0) > 0
    finally:
        sender.disconnect()


def test_live_absolute_override_and_z_override_on_the_wire():
    sender = GrblSender(load_machine_profile())
    sender.connect(MOCK_PORT, mock_delay_sec=0.01)
    try:
        sender.start_job([{"label": "override", "gcode_text": make_speed_gcode(120)}])
        wait_for(
            lambda: sender.get_state()["current_line"] >= 12,
            timeout=10,
            message="job did not start streaming",
        )
        sender.set_speed(
            override_feed_rate=25000.0,
            override_rapid_rate=0.125,
            override_z_speed=90000.0,
        )

        final = wait_sender(sender, {"IDLE", "ERROR"})
        assert final["status"] == "IDLE", final.get("last_error")

        lines = sender.mock.received_lines
        feed_values = [
            float(match.group(1))
            for match in (G1_XY_F_RE.match(line) for line in lines)
            if match is not None
        ]
        assert 1500.0 in feed_values
        assert feed_values[-1] == pytest.approx(25000.0)
        assert 25000.0 in feed_values
        # The final safe Z-only strokes must use override_z_speed.
        assert any(line.endswith("F90000.000") for line in lines if line.startswith("G1 Z"))
    finally:
        sender.disconnect()


# ---------------------------------------------------------------------------
# 4) Web APIs: /api/convert*, /api/text_convert_async, /api/calibrate
# ---------------------------------------------------------------------------
def test_web_convert_endpoints_preserve_rapid_rate(monkeypatch: pytest.MonkeyPatch):
    captured: List[MachineProfile] = []

    def fake_run_convert_job(
        job_dir: Path,
        pdf_path: Path,
        config: Any,
        machine: MachineProfile,
        pages: Any,
        convert_progress: Any = None,
        preview_progress: Any = None,
        manual_overlays: Any = None,
    ) -> Dict[str, Any]:
        captured.append(machine)
        return {
            "ok": True,
            "job": job_dir.name,
            "pages": [],
            "index_url": "",
            "source_pdf": pdf_path.name,
            "machine": machine.to_dict(),
        }

    monkeypatch.setattr(web_app, "_run_convert_job", fake_run_convert_job)

    with TestClient(web_app.app) as client:
        response = client.post(
            "/api/convert",
            data={
                "sample": "true",
                "pages": "1",
                "feed_rate": "0.5",
                "rapid_rate": "0.25",
                "z_speed": "80000",
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["machine"]["feed_rate"] == pytest.approx(0.5)
        assert payload["machine"]["rapid_rate"] == pytest.approx(0.25)

        response = client.post(
            "/api/convert_async",
            data={
                "sample": "true",
                "pages": "1",
                "feed_rate": "100000",
                "rapid_rate": "5000",
                "z_speed": "80000",
            },
        )
        assert response.status_code == 200, response.text
        task_id = response.json()["task_id"]
        status: Dict[str, Any] = {}
        deadline = time.time() + 30
        while time.time() < deadline:
            status = client.get(f"/api/convert_status/{task_id}").json()
            if status.get("status") in {"done", "error"}:
                break
            time.sleep(0.05)
        assert status.get("status") == "done", status
        machine = status["result"]["machine"]
        assert machine["feed_rate"] == pytest.approx(100000.0)
        assert machine["rapid_rate"] == pytest.approx(5000.0)
        assert machine["z_speed"] == pytest.approx(80000.0)

    assert len(captured) == 2
    assert captured[0].rapid_rate == pytest.approx(0.25)
    assert captured[1].rapid_rate == pytest.approx(5000.0)


def test_web_text_and_calibrate_preserve_extreme_speeds(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(web_app, "WEB_OUTPUT", PROJECT_ROOT / "output" / "web")

    with TestClient(web_app.app) as client:
        response = client.post(
            "/api/text_convert_async",
            data={
                "text": "速度测试 A1",
                "font_size_mm": "6",
                "feed_rate": "0.5",
                "rapid_rate": "0.25",
                "z_speed": "80000",
            },
        )
        assert response.status_code == 200, response.text
        task_id = response.json()["task_id"]
        status: Dict[str, Any] = {}
        deadline = time.time() + 90
        while time.time() < deadline:
            status = client.get(f"/api/convert_status/{task_id}").json()
            if status.get("status") in {"done", "error"}:
                break
            time.sleep(0.1)
        assert status.get("status") == "done", status
        machine = status["result"]["machine"]
        assert machine["feed_rate"] == pytest.approx(0.5)
        assert machine["rapid_rate"] == pytest.approx(0.25)
        assert machine["z_speed"] == pytest.approx(80000.0)

        response = client.post(
            "/api/calibrate",
            data={
                "z_up": "0.0",
                "z_down": "2.0",
                "feed_rate": "0.5",
                "rapid_rate": "0.25",
                "z_speed": "80000",
            },
        )
        assert response.status_code == 200, response.text
        gcode_url = response.json()["files"]["gcode"]
        gcode = client.get(gcode_url).text
        assert "F0.500" in gcode
        assert "F0.250" in gcode
        assert "F80000.000" in gcode


# ---------------------------------------------------------------------------
# 5) GET/POST /api/device/speed and feed override
# ---------------------------------------------------------------------------
def test_device_speed_api_get_post_and_persist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    profile_path = tmp_path / "machine_profile.yaml"
    shutil.copy(PROJECT_ROOT / "config" / "machine_profile.yaml", profile_path)
    monkeypatch.setattr(web_app, "MACHINE_PROFILE_PATH", profile_path)
    original_text = profile_path.read_text(encoding="utf-8")

    with TestClient(web_app.app) as client:
        response = client.get("/api/device/speed")
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["ok"] is True
        assert {"feed_rate", "rapid_rate", "z_speed", "jog_speed", "speed_scale"} <= set(
            payload["speed"]
        )
        assert payload["machine_profile"]["feed_rate"] == pytest.approx(3000.0)
        assert payload["machine_profile"]["rapid_rate"] == pytest.approx(6000.0)

        response = client.post(
            "/api/device/speed",
            json={
                "feed_rate": 100000.0,
                "rapid_rate": 0.25,
                "z_speed": 80000.0,
                "jog_speed": 0.125,
                "speed_scale": 12.5,
                "persist": False,
            },
        )
        assert response.status_code == 200, response.text
        applied = response.json()
        assert applied["speed"]["feed_rate"] == pytest.approx(100000.0)
        assert applied["speed"]["rapid_rate"] == pytest.approx(0.25)
        assert applied["speed"]["z_speed"] == pytest.approx(80000.0)
        assert applied["speed"]["jog_speed"] == pytest.approx(0.125)
        assert applied["speed"]["speed_scale"] == pytest.approx(12.5)
        assert applied["persisted"] is False
        # persist=False must not touch the YAML file.
        assert profile_path.read_text(encoding="utf-8") == original_text

        response = client.post(
            "/api/device/speed",
            json={
                "feed_rate": 0.5,
                "rapid_rate": 0.25,
                "z_speed": 50000.0,
                "speed_scale": 2.5,
                "persist": True,
            },
        )
        assert response.status_code == 200, response.text
        persisted = response.json()
        assert persisted["persisted"] is True
        reloaded = MachineProfile.load(profile_path)
        assert reloaded.feed_rate == pytest.approx(0.5)
        assert reloaded.rapid_rate == pytest.approx(0.25)
        assert reloaded.z_speed == pytest.approx(50000.0)

        response = client.post(
            "/api/device/speed",
            json={"feed_rate": 0.0},
        )
        assert response.status_code == 400, response.text

        response = client.post(
            "/api/device/speed",
            json={"speed_scale": float("nan")},
        )
        assert response.status_code == 400, response.text

        response = client.post(
            "/api/device/speed",
            json={"speed_scale": 1.0, "clear_overrides": True},
        )
        assert response.status_code == 200, response.text
        assert response.json()["speed"]["speed_scale"] == pytest.approx(1.0)


def test_device_feed_override_sends_grbl_realtime_bytes():
    with TestClient(web_app.app) as client:
        response = client.post(
            "/api/device/connect",
            json={
                "port": MOCK_PORT,
                "feed_rate": 1500.0,
                "rapid_rate": 3000.0,
                "z_speed": 3000.0,
                "mock_delay_sec": 0.0,
            },
        )
        assert response.status_code == 200, response.text
        try:
            actions = ["reset", "inc10", "dec10", "inc1", "dec1"]
            for action in actions:
                response = client.post(
                    "/api/device/feed_override", json={"action": action}
                )
                assert response.status_code == 200, response.text
                assert response.json()["action"] == action

            mock = web_app._sender.mock
            assert mock is not None
            expected = [chr(FEED_OVERRIDE_BYTES[action]) for action in actions]
            assert mock.feed_override_commands == expected
            assert mock.feed_override_bytes == [FEED_OVERRIDE_BYTES[action] for action in actions]
            assert [cmd for cmd in mock.realtime_commands if ord(cmd) in FEED_OVERRIDE_BYTES.values()] == expected

            response = client.post(
                "/api/device/feed_override", json={"action": "bogus"}
            )
            assert response.status_code == 400, response.text
        finally:
            client.post("/api/device/disconnect")


def test_device_connect_preserves_rapid_rate_below_feed_rate():
    with TestClient(web_app.app) as client:
        response = client.post(
            "/api/device/connect",
            json={
                "port": MOCK_PORT,
                "feed_rate": 50000.0,
                "rapid_rate": 0.25,
                "z_speed": 80000.0,
                "mock_delay_sec": 0.0,
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["machine"]["feed_rate"] == pytest.approx(50000.0)
        assert payload["machine"]["rapid_rate"] == pytest.approx(0.25)
        assert payload["machine"]["z_speed"] == pytest.approx(80000.0)
        assert payload["speed"]["rapid_rate"] == pytest.approx(0.25)
        client.post("/api/device/disconnect")


# ---------------------------------------------------------------------------
# 6) CLI convert / send speed flags
# ---------------------------------------------------------------------------
def test_cli_convert_extreme_speeds(tmp_path: Path):
    output_dir = tmp_path / "cli_speed"
    proc = subprocess.run(
        [
            str(PYTHON),
            str(PROJECT_ROOT / "cli.py"),
            "convert",
            str(SAMPLE_PDF),
            "--out",
            str(output_dir),
            "--pages",
            "1",
            "--feed-rate",
            "20000",
            "--rapid-rate",
            "5000",
            "--z-speed",
            "50000",
            "--no-preview",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    gcode = (output_dir / "page_01.gcode").read_text(encoding="utf-8")
    assert "F20000.000" in gcode
    assert "F5000.000" in gcode
    assert "F50000.000" in gcode
    # rapid_rate (5000) < feed_rate (20000) must not be overwritten.
    assert "rapid=5000" in gcode or "rapid=5000.0" in gcode
    assert "feed=20000" in gcode


def test_cli_send_speed_scale(tmp_path: Path):
    gcode_path = tmp_path / "speed_page_01.gcode"
    gcode_path.write_text(make_speed_gcode(20, feed=1500.0), encoding="utf-8")
    proc = subprocess.run(
        [
            str(PYTHON),
            str(PROJECT_ROOT / "cli.py"),
            "send",
            str(gcode_path),
            "--port",
            MOCK_PORT,
            "--yes",
            "--mock-delay",
            "0",
            "--speed-scale",
            "2.5",
            "--feed-rate",
            "0.5",
            "--rapid-rate",
            "0.25",
            "--z-speed",
            "80000",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "实时速度（无限制）" in proc.stdout
    assert "状态=IDLE" in proc.stdout
