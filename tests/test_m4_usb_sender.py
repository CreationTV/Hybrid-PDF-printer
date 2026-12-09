"""Milestone 4 acceptance tests: USB GRBL sender, CLI and Web device API.

Every hardware interaction runs against the built-in ``mock:grbl`` transport,
so the whole suite is deterministic and needs no real writing machine.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.grbl_sender as grbl_sender
from src.grbl_sender import (
    MOCK_PORT,
    GCodeOutOfBoundsError,
    GrblConnectionError,
    GrblSender,
    clean_gcode_text,
    list_serial_ports,
)
from src.models import load_machine_profile

MACHINE = load_machine_profile()
CALIBRATION_GCODE = PROJECT_ROOT / "output" / "calibration" / "calibration_card.gcode"
DEMO_M3 = PROJECT_ROOT / "output" / "demo_m3"
SAMPLE_PDF = PROJECT_ROOT / "samples" / "demo_mixed_report.pdf"


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------
def wait_for(
    predicate: Callable[[], Any],
    timeout: float = 20.0,
    interval: float = 0.02,
    message: str = "condition not met",
) -> Any:
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError(f"timeout after {timeout:.1f}s: {message}")


def wait_sender_status(
    sender: GrblSender,
    statuses: set[str],
    timeout: float = 20.0,
    message: str = "",
) -> Dict[str, Any]:
    def probe() -> Optional[Dict[str, Any]]:
        state = sender.get_state()
        return state if state["status"] in statuses else None

    return wait_for(
        probe,
        timeout=timeout,
        message=message or f"sender status not in {sorted(statuses)}",
    )


def make_gcode(line_count: int = 40, *, start_x: float = 1.0) -> str:
    lines = [
        "; 中文注释：发送前必须被剥离",
        "G21",
        "G90",
        "G0 Z0.000",
        f"G0 X{start_x:.3f} Y1.000 F3000.000",
    ]
    for index in range(line_count):
        lines.append(
            f"G1 X{start_x + index * 0.01:.3f} Y1.000 F1500.000  ; 行内中文注释"
        )
        if index % 10 == 0:
            lines.append("(括号内中文注释，不应发送)")
    lines.extend(["G0 Z0.000", "M2", ""])
    return "\n".join(lines)


def run_cli(args: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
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
def calibration_text() -> str:
    if CALIBRATION_GCODE.is_file():
        return CALIBRATION_GCODE.read_text(encoding="utf-8", errors="replace")
    from src.calibration_card import build_calibration_card

    output_dir = PROJECT_ROOT / "output" / "m4_calibration"
    result = build_calibration_card(MACHINE, output_dir)
    return result.gcode_path.read_text(encoding="utf-8", errors="replace")


@pytest.fixture(scope="session")
def demo_m3_dir() -> Path:
    """Ensure output/demo_m3 has at least page 1 / page 2 for the CLI test."""

    needed = [DEMO_M3 / "page_01.gcode", DEMO_M3 / "page_02.gcode"]
    if not all(path.is_file() for path in needed):
        assert SAMPLE_PDF.is_file(), "demo PDF is missing"
        proc = run_cli(
            [
                "convert",
                "samples/demo_mixed_report.pdf",
                "--out",
                str(DEMO_M3),
                "--pages",
                "1,2",
            ],
            timeout=900,
        )
        assert proc.returncode == 0, f"convert failed:\n{proc.stdout}\n{proc.stderr}"
    return DEMO_M3


# ---------------------------------------------------------------------------
# 1) Port enumeration, mock connection and real-port error message
# ---------------------------------------------------------------------------
def test_ports_and_mock_connect(monkeypatch: pytest.MonkeyPatch):
    ports = list_serial_ports()
    assert any(item["port"] == MOCK_PORT and item["is_mock"] for item in ports)
    mock_entry = next(item for item in ports if item["port"] == MOCK_PORT)
    assert "仿真" in mock_entry["description"]
    assert mock_entry["is_usb_serial"] is False

    # USB adapters must be sorted before mock:grbl, which is before plain ports.
    class FakeInfo:
        device = "COM99"
        description = "USB-SERIAL CH340"
        hwid = "USB VID:PID=1A86:7523"
        manufacturer = "wch.cn"

    monkeypatch.setattr(
        grbl_sender._serial_list_ports, "comports", lambda: [FakeInfo()]
    )
    ordered = list_serial_ports()
    assert ordered[0]["port"] == "COM99"
    assert ordered[0]["is_usb_serial"] is True
    assert ordered[1]["port"] == MOCK_PORT

    sender = GrblSender(MACHINE)
    state = sender.connect(MOCK_PORT, mock_delay_sec=0.0)
    assert state["connected"] is True
    assert state["status"] == "IDLE"
    assert state["port"] == MOCK_PORT
    assert sender.mock is not None
    assert any("Grbl 1.1h" in log["message"] for log in state["logs"])

    state = sender.disconnect()
    assert state["connected"] is False
    assert state["status"] == "DISCONNECTED"

    with pytest.raises(GrblConnectionError) as excinfo:
        sender.connect("COM_DOES_NOT_EXIST_9999")
    message = str(excinfo.value)
    assert "无法打开串口" in message
    assert "奎享雕刻" in message
    assert sender.connected is False


# ---------------------------------------------------------------------------
# 2) Manual GRBL commands are byte-for-byte correct
# ---------------------------------------------------------------------------
def test_jog_zero_pen_home_unlock_commands():
    sender = GrblSender(MACHINE)
    sender.connect(MOCK_PORT, mock_delay_sec=0.0)
    try:
        sender.jog(1.0, -2.0, 0.5)
        sender.jog(0.0, 0.0, 0.0)  # no-op, must not emit commands
        sender.jog(0.0, 0.0, 0.2, feed=600)
        sender.set_zero("XYZ")
        sender.set_zero("XY")
        sender.set_zero("Z")
        sender.pen_up()
        sender.pen_down()
        sender.go_home()
        sender.unlock()

        lines = sender.mock.received_lines
        assert "G91" in lines
        assert "G1 X1.000 Y-2.000 Z0.500 F6000.000" in lines
        assert "G1 X0.000 Y0.000 Z0.200 F600.000" in lines
        assert "G92 X0.000 Y0.000 Z0.000" in lines
        assert "G92 X0.000 Y0.000" in lines
        assert "G92 Z0.000" in lines
        assert "G0 Z0.000" in lines
        assert "G1 Z2.000 F5000.000" in lines
        assert "G0 X0.000 Y0.000 F6000.000" in lines
        assert "$X" in lines

        # The jog sequences are strictly G91 -> G1 -> G90.
        for index, command in enumerate(lines):
            if command == "G91":
                assert lines[index + 1].startswith("G1 ")
                assert lines[index + 2] == "G90"

        # go_home must lift before the XY rapid.
        home_index = lines.index("G0 X0.000 Y0.000 F6000.000")
        previous_z = max(
            index
            for index, command in enumerate(lines[:home_index])
            if command.startswith("G0 Z")
        )
        assert lines[previous_z] == "G0 Z0.000"

        state = sender.get_state()
        assert state["status"] == "IDLE"
        assert state["position"] == {"x": 0.0, "y": 0.0, "z": 0.0}

        with pytest.raises(ValueError):
            sender.set_zero("")
        with pytest.raises(ValueError):
            sender.set_zero("ABC")
    finally:
        sender.disconnect()


# ---------------------------------------------------------------------------
# 3) Border tracing is always pen-up
# ---------------------------------------------------------------------------
def test_trace_border_never_pen_down():
    sender = GrblSender(MACHINE)
    sender.connect(MOCK_PORT, mock_delay_sec=0.0)
    try:
        state = sender.trace_border(10.0, 20.0, 180.0, 260.0)
        lines = sender.mock.received_lines

        # Only G0 motion; a G1 would mean the pen could be down.
        assert not any(command.startswith("G1") for command in lines)
        z_commands = [command for command in lines if "Z" in command]
        assert z_commands == ["G0 Z0.000"]
        assert all("Z2.000" not in command for command in lines)

        corners = [
            "G0 X10.000 Y20.000 F6000.000",
            "G0 X180.000 Y20.000 F6000.000",
            "G0 X180.000 Y260.000 F6000.000",
            "G0 X10.000 Y260.000 F6000.000",
            "G0 X10.000 Y20.000 F6000.000",
        ]
        assert [command for command in lines if command.startswith("G0 X")] == corners
        assert state["trace_bounds"] == {
            "min_x": 10.0,
            "min_y": 20.0,
            "max_x": 180.0,
            "max_y": 260.0,
        }

        with pytest.raises(ValueError):
            sender.trace_border(100.0, 10.0, 50.0, 20.0)
        with pytest.raises(grbl_sender.GrblStateError):
            sender.trace_border(0.0, 0.0, 500.0, 500.0)
    finally:
        sender.disconnect()


# ---------------------------------------------------------------------------
# 4) Comment stripping + a full single-page streamed job
# ---------------------------------------------------------------------------
def test_clean_comments_and_single_page_completes(calibration_text: str):
    cleaned = clean_gcode_text(
        "; 文件头中文注释\nG21\n(括号内中文注释)\n\nG90\nG1 X1 Y1 ; 行尾注释\n"
    )
    assert [(line.line_no, line.text) for line in cleaned] == [
        (2, "G21"),
        (5, "G90"),
        (6, "G1 X1 Y1"),
    ]

    sender = GrblSender(MACHINE)
    sender.connect(MOCK_PORT, mock_delay_sec=0.0)
    try:
        state = sender.start_job(
            [{"label": "calibration_card", "gcode_text": calibration_text}]
        )
        assert state["status"] == "RUNNING"
        assert state["total_pages"] == 1

        final = wait_sender_status(sender, {"IDLE", "ERROR"}, timeout=30)
        assert final["status"] == "IDLE", final.get("last_error")
        assert final["progress_pct"] == pytest.approx(100.0)
        assert final["overall_lines_done"] == final["overall_total_lines"]
        assert final["current_page_index"] == 0
        assert final["total_pages"] == 1

        sent_lines = sender.mock.received_lines
        assert len(sent_lines) > 100
        assert not any(";" in line for line in sent_lines)
        assert not any(any(ord(char) > 127 for char in line) for line in sent_lines)
        assert not any("中文注释" in line for line in sent_lines)
        assert all(line.strip() == line for line in sent_lines)
    finally:
        sender.disconnect()


# ---------------------------------------------------------------------------
# 5) Pause writes "!" and resume writes "~"
# ---------------------------------------------------------------------------
def test_pause_and_resume():
    text = make_gcode(220)
    sender = GrblSender(MACHINE)
    sender.connect(MOCK_PORT, mock_delay_sec=0.004)
    try:
        sender.start_job([{"label": "pause_demo", "gcode_text": text}])
        wait_for(
            lambda: sender.get_state()["current_line"] >= 20,
            timeout=8,
            message="job did not reach line 20",
        )

        assert sender.pause() is True
        paused = sender.get_state()
        assert paused["status"] == "PAUSED"
        assert "!" in sender.mock.realtime_commands

        progress_before = paused["overall_lines_done"]
        time.sleep(0.35)
        progress_after = sender.get_state()["overall_lines_done"]
        # At most the in-flight line may still be acknowledged.
        assert progress_after - progress_before <= 2
        assert sender.get_state()["status"] == "PAUSED"

        assert sender.resume() is True
        resumed = sender.get_state()
        assert resumed["status"] == "RUNNING"
        assert "~" in sender.mock.realtime_commands

        final = wait_sender_status(sender, {"IDLE", "ERROR"}, timeout=30)
        assert final["status"] == "IDLE"
        assert final["progress_pct"] == pytest.approx(100.0)
        assert sender.mock.realtime_commands[:2] == ["!", "~"]
    finally:
        sender.disconnect()


# ---------------------------------------------------------------------------
# 6) E-Stop writes 0x18, then $X + G90 + safe pen lift
# ---------------------------------------------------------------------------
def test_estop_writes_reset_and_safe_lift():
    sender = GrblSender(MACHINE)
    sender.connect(MOCK_PORT, mock_delay_sec=0.004)
    try:
        sender.start_job([{"label": "estop_demo", "gcode_text": make_gcode(400)}])
        wait_for(
            lambda: sender.get_state()["current_line"] >= 10,
            timeout=8,
            message="job did not start",
        )

        state = sender.estop()
        assert state["status"] == "STOPPED"
        assert "\x18" in sender.mock.realtime_commands

        records = [record["data"] for record in sender.mock.records]
        reset_index = records.index("\x18")
        after_reset = records[reset_index + 1 :]
        assert "$X" in after_reset
        assert "G90" in after_reset
        assert "G0 Z0.000" in after_reset
        # The recovery sequence is $X -> G90 -> G0 Z{z_up}.
        assert records[-3:] == ["$X", "G90", "G0 Z0.000"]

        # The cancelled job thread must not overwrite STOPPED with ERROR/IDLE.
        time.sleep(0.3)
        assert sender.get_state()["status"] == "STOPPED"
    finally:
        sender.disconnect()


# ---------------------------------------------------------------------------
# 7) Two-page queue stops at WAITING_PAPER and resumes after confirmation
# ---------------------------------------------------------------------------
def test_multi_page_waiting_paper_queue():
    first = make_gcode(30, start_x=1.0)
    second = make_gcode(30, start_x=2.0)
    sender = GrblSender(MACHINE)
    sender.connect(MOCK_PORT, mock_delay_sec=0.0)
    try:
        sender.start_job(
            [
                {"label": "page_01", "gcode_text": first},
                {"label": "page_02", "gcode_text": second},
            ],
            auto_advance_pages=False,
        )
        waiting = wait_sender_status(sender, {"WAITING_PAPER", "ERROR"}, timeout=20)
        assert waiting["status"] == "WAITING_PAPER", waiting.get("last_error")
        assert waiting["current_page_index"] == 0
        assert waiting["total_pages"] == 2
        assert "换" in (waiting["waiting_message"] or "")

        # Page 1 must have been parked: lift then rapid home.
        tail = sender.mock.received_lines[-3:]
        assert tail == [
            "G90",
            "G0 Z0.000",
            "G0 X0.000 Y0.000 F6000.000",
        ]

        assert sender.confirm_next_page() is True
        resumed = sender.get_state()
        assert resumed["status"] == "RUNNING"

        final = wait_sender_status(sender, {"IDLE", "ERROR"}, timeout=20)
        assert final["status"] == "IDLE", final.get("last_error")
        assert final["current_page_index"] == 1
        assert final["progress_pct"] == pytest.approx(100.0)
    finally:
        sender.disconnect()


# ---------------------------------------------------------------------------
# 8) Out-of-bounds G-code is rejected unless explicitly allowed
# ---------------------------------------------------------------------------
def test_out_of_bounds_is_rejected_by_default():
    oob = "\n".join(
        [
            "G21",
            "G90",
            "G0 Z0.000",
            "G0 X10.000 Y10.000 F3000.000",
            "G1 Z2.000 F3000.000",
            "G1 X250.000 Y10.000 F1500.000",  # beyond the 210 mm bed
            "G0 Z0.000",
            "M2",
        ]
    )
    sender = GrblSender(MACHINE)
    sender.connect(MOCK_PORT, mock_delay_sec=0.0)
    try:
        with pytest.raises(GCodeOutOfBoundsError) as excinfo:
            sender.start_job([{"label": "oob", "gcode_text": oob}])
        assert "越界" in str(excinfo.value)
        assert "拒绝发送" in str(excinfo.value)
        assert sender.get_state()["status"] == "IDLE"
        assert "X250.000" not in sender.mock.received_lines

        sender.start_job(
            [{"label": "oob", "gcode_text": oob}], allow_out_of_bounds=True
        )
        final = wait_sender_status(sender, {"IDLE", "ERROR"}, timeout=20)
        assert final["status"] == "IDLE"
        assert "G1 X250.000 Y10.000 F1500.000" in sender.mock.received_lines
    finally:
        sender.disconnect()


# ---------------------------------------------------------------------------
# 9) CLI end-to-end: ports + multi-page mock send
# ---------------------------------------------------------------------------
def test_cli_ports_and_send(demo_m3_dir: Path, tmp_path: Path):
    proc = run_cli(["ports"])
    assert proc.returncode == 0, proc.stderr
    assert "mock:grbl" in proc.stdout
    assert "仿真" in proc.stdout
    assert "推荐端口" in proc.stdout

    proc = run_cli(
        [
            "send",
            "output/demo_m3",
            "--port",
            "mock:grbl",
            "--pages",
            "1,2",
            "--yes",
            "--mock-delay",
            "0",
        ],
        timeout=300,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "状态=IDLE" in proc.stdout
    assert "2/2" in proc.stdout
    assert "页数=2" in proc.stdout

    # A rejected out-of-bounds job must exit cleanly (no traceback).
    oob_file = tmp_path / "oob_page_01.gcode"
    oob_file.write_text(
        "\n".join(
            [
                "G21",
                "G90",
                "G0 Z0.000",
                "G0 X10.000 Y10.000 F3000.000",
                "G1 Z2.000 F3000.000",
                "G1 X250.000 Y10.000 F1500.000",
                "G0 Z0.000",
                "M2",
            ]
        ),
        encoding="utf-8",
    )
    proc = run_cli(
        [
            "send",
            str(oob_file),
            "--port",
            "mock:grbl",
            "--yes",
            "--mock-delay",
            "0",
        ]
    )
    assert proc.returncode == 2, proc.stdout
    assert "越界" in proc.stderr
    assert "Traceback" not in proc.stderr


# ---------------------------------------------------------------------------
# 10) Web API end-to-end with TestClient
# ---------------------------------------------------------------------------
def _wait_web(
    client: Any,
    statuses: set[str],
    timeout: float = 30.0,
) -> Dict[str, Any]:
    def probe() -> Optional[Dict[str, Any]]:
        response = client.get("/api/device/status")
        if response.status_code != 200:
            return None
        payload = response.json()
        return payload if payload.get("status") in statuses else None

    return wait_for(probe, timeout=timeout, message=f"web status not in {statuses}")


def test_web_device_api_end_to_end():
    from fastapi.testclient import TestClient

    from src.web_app import app

    with TestClient(app) as client:
        try:
            response = client.get("/api/device/ports")
            assert response.status_code == 200
            ports_payload = response.json()
            assert ports_payload["ok"] is True
            assert any(item["port"] == MOCK_PORT for item in ports_payload["ports"])

            response = client.post(
                "/api/device/connect",
                json={
                    "port": MOCK_PORT,
                    "baudrate": 115200,
                    "z_up": 0.0,
                    "z_down": 2.0,
                    "z_speed": 3000.0,
                    "feed_rate": 1500.0,
                    "mock_delay_sec": 0.0,
                },
            )
            assert response.status_code == 200, response.text
            assert response.json()["status"] == "IDLE"
            assert response.json()["connected"] is True

            response = client.post(
                "/api/device/jog", json={"dx": 1.0, "dy": -1.0, "dz": 0.0}
            )
            assert response.status_code == 200, response.text
            assert response.json()["status"] == "IDLE"

            response = client.post("/api/device/zero", json={"axes": "XY"})
            assert response.status_code == 200, response.text

            response = client.post(
                "/api/device/trace_border",
                json={"min_x": 5, "min_y": 5, "max_x": 100, "max_y": 120},
            )
            assert response.status_code == 200, response.text
            assert response.json()["bounds"]["max_x"] == pytest.approx(100.0)

            # A) one-click 60x60 calibration card.
            response = client.post("/api/device/send", json={"target": "calibration"})
            assert response.status_code == 200, response.text
            payload = response.json()
            assert payload["status"] == "RUNNING"
            assert payload["total_pages"] == 1
            finished = _wait_web(client, {"IDLE", "ERROR"}, timeout=40)
            assert finished["status"] == "IDLE", finished.get("last_error")
            assert finished["progress_pct"] == pytest.approx(100.0)

            # B) send a job returned by /api/calibrate via job_id.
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
            job_id = response.json()["job"]
            response = client.post(
                "/api/device/send",
                json={"job_id": job_id, "pages": "all"},
            )
            assert response.status_code == 200, response.text
            assert response.json()["total_pages"] == 1
            finished = _wait_web(client, {"IDLE", "ERROR"}, timeout=40)
            assert finished["status"] == "IDLE", finished.get("last_error")

            # C) multi-page queue pauses at WAITING_PAPER, then next_page.
            text = make_gcode(25)
            response = client.post(
                "/api/device/send",
                json={
                    "pages": [
                        {"label": "web_page_01", "gcode_text": text},
                        {"label": "web_page_02", "gcode_text": text},
                    ],
                    "auto_advance_pages": False,
                },
            )
            assert response.status_code == 200, response.text
            assert response.json()["total_pages"] == 2

            waiting = _wait_web(client, {"WAITING_PAPER", "ERROR"}, timeout=20)
            assert waiting["status"] == "WAITING_PAPER", waiting.get("last_error")
            assert waiting["current_page_index"] == 0
            assert "换" in (waiting["waiting_message"] or "")

            response = client.post("/api/device/next_page", json={})
            assert response.status_code == 200, response.text
            assert response.json()["status"] == "RUNNING"

            finished = _wait_web(client, {"IDLE", "ERROR"}, timeout=20)
            assert finished["status"] == "IDLE", finished.get("last_error")
            assert finished["progress_pct"] == pytest.approx(100.0)

            # D) E-Stop + disconnect.
            response = client.post("/api/device/estop", json={})
            assert response.status_code == 200, response.text
            assert response.json()["status"] == "STOPPED"

            response = client.post("/api/device/disconnect", json={})
            assert response.status_code == 200, response.text
            assert response.json()["status"] == "DISCONNECTED"
            assert response.json()["connected"] is False
        finally:
            # Never leak a connected singleton into the next test.
            try:
                client.post("/api/device/disconnect", json={})
            except Exception:
                pass
