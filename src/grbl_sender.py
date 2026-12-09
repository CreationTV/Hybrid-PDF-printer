"""Thread-safe GRBL Z-axis pen-plotter USB serial sender.

This module is the Milestone 4 hardware bridge between the generated G-code and
a real GRBL 0.9 / 1.1 writing machine (or the built-in ``mock:grbl`` simulator).

Highlights
----------
* :func:`list_serial_ports` enumerates real serial ports and always appends the
  ``mock:grbl`` virtual port, with CH340 / CH341 / CP210x / FTDI / Arduino / USB
  serial adapters detected and listed first.
* :class:`MockGrblTransport` emulates a GRBL 1.1h controller *line by line*:
  it answers every command with ``ok``, supports the realtime bytes ``!`` feed
  hold, ``~`` cycle start and ``\\x18`` soft reset, and records every command
  so tests can assert on the exact wire traffic.
* :class:`GrblSender` owns the serial port, the background streaming thread,
  pause / resume / E-stop, safe pen lifts, border tracing and a multi-page
  paper-change queue with a :attr:`JobStatus.WAITING_PAPER` state.

Coordinate convention
---------------------
The sender talks **machine millimetres** to GRBL.  The higher level pipeline
already maps page millimetres to machine millimetres.  The one sender-side
mapping is the relative jog: :meth:`GrblSender.jog` applies the differential of
:meth:`MachineProfile.map_point` so the jog pad follows the same
``flip_x`` / ``flip_y`` / ``swap_xy`` transform as the generated G-code.

All public mutating methods are safe to call from FastAPI worker threads and
from the CLI; the job thread only releases the state lock while it blocks on
the serial port.
"""

from __future__ import annotations

import math
import os
import queue
import re
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .gcode_previewer import GCodeSimulation, pen_is_down, simulate_gcode
from .models import (
    MachineProfile,
    load_machine_profile,
    normalize_origin_reference,
    normalize_page_origin,
)

# pyserial is a hard runtime dependency, but importing this module must still
# work in a bare interpreter so ``list_serial_ports`` can report the mock port.
try:  # pragma: no cover - exercised on every real install
    import serial
    from serial.tools import list_ports as _serial_list_ports
except Exception:  # pragma: no cover - defensive fallback
    serial = None  # type: ignore[assignment]
    _serial_list_ports = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Public constants / exceptions
# ---------------------------------------------------------------------------
MOCK_PORT = "mock:grbl"
MOCK_DESCRIPTION = "无硬件仿真测试端口 (GRBL 1.1h Mock)"

USB_SERIAL_KEYWORDS: Tuple[str, ...] = (
    "ch340",
    "ch341",
    "ch342",
    "ch343",
    "ch9102",
    "cp210",
    "cp2102",
    "cp210x",
    "ftdi",
    "ft232",
    "ft2232",
    "arduino",
    "usb serial",
    "usb-serial",
    "usb serial port",
    "silicon labs",
    "prolific",
    "pl2303",
    "wch",
)

# GRBL realtime bytes.
RT_FEED_HOLD = b"!"
RT_CYCLE_START = b"~"
RT_SOFT_RESET = b"\x18"

# GRBL 1.1 native realtime feed-override bytes.  These are deliberately *not*
# clamped by the sender: the firmware owns the 10%..200% multiplier, and the
# local ``speed_scale`` is a completely independent line-level multiplier.
FEED_OVERRIDE_BYTES: Dict[str, int] = {
    "reset": 0x90,
    "inc10": 0x91,
    "dec10": 0x92,
    "inc1": 0x93,
    "dec1": 0x94,
}
FEED_OVERRIDE_LABELS: Dict[int, str] = {
    0x90: "Feed Override Reset 100%",
    0x91: "Feed Override +10%",
    0x92: "Feed Override -10%",
    0x93: "Feed Override +1%",
    0x94: "Feed Override -1%",
}


class GrblError(RuntimeError):
    """Base class for every recoverable sender error."""


class GrblConnectionError(GrblError):
    """The serial port could not be opened or was lost."""


class GrblStateError(GrblError):
    """The requested action is illegal in the current machine state."""


class GrblCommandError(GrblError):
    """GRBL replied ``error:N`` or timed out waiting for ``ok``."""

    def __init__(self, command: str, reply: str):
        self.command = command
        self.reply = reply
        super().__init__(f"GRBL 指令失败: {command!r} -> {reply}")


class GrblAlarmError(GrblCommandError):
    """GRBL entered Alarm state (``ALARM:N``)."""


class GCodeOutOfBoundsError(GrblError):
    """A page contains motion outside the configured machine envelope."""


class JobStatus(str, Enum):
    """Lifecycle of the sending controller."""

    DISCONNECTED = "DISCONNECTED"
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    WAITING_PAPER = "WAITING_PAPER"
    STOPPED = "STOPPED"
    ERROR = "ERROR"

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.value


_ACTIVE_STATES = (JobStatus.RUNNING, JobStatus.PAUSED, JobStatus.WAITING_PAPER)
_MANUAL_STATES = (
    JobStatus.IDLE,
    JobStatus.PAUSED,
    JobStatus.WAITING_PAPER,
    JobStatus.STOPPED,
)


# ---------------------------------------------------------------------------
# G-code cleaning
# ---------------------------------------------------------------------------
_PAREN_COMMENT_RE = re.compile(r"\([^)]*\)")
_WORD_RE = re.compile(r"([A-Za-z])\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)")
_PAGE_FILE_RE = re.compile(r"page[_-]?(\d+)", re.IGNORECASE)
# An ``F`` address may be preceded by a space or directly by another word.
_F_WORD_RE = re.compile(
    r"(?<![A-Za-z0-9_.])F\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)


@dataclass(frozen=True)
class GCodeLine:
    """One cleaned, machine-safe G-code line with its original line number."""

    line_no: int
    text: str

    def to_dict(self) -> Dict[str, Any]:
        return {"line_no": int(self.line_no), "text": self.text}


def clean_gcode_text(text: str) -> List[GCodeLine]:
    """Strip comments / blank lines and keep the original line-number mapping.

    The generated G-code can contain Chinese header comments and ``(...)``
    annotations.  Some old GRBL builds answer ``error:1`` / ``error:20`` to
    those, so only clean, standard ASCII command lines are sent on the wire.
    """

    result: List[GCodeLine] = []
    for line_no, raw in enumerate(str(text).splitlines(), start=1):
        # Parentheses are always comments in RS-274; drop the whole group.
        code = _PAREN_COMMENT_RE.sub("", raw)
        # ``;`` starts a trailing comment.
        code = code.split(";", 1)[0].strip()
        if not code or code == "%":
            continue
        result.append(GCodeLine(line_no=line_no, text=code))
    return result


def page_number_from_path(path: str | Path) -> Optional[int]:
    """Extract the 1-based page number from ``page_01.gcode`` style names."""

    match = _PAGE_FILE_RE.search(Path(path).name)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:  # pragma: no cover - defensive
        return None


# ---------------------------------------------------------------------------
# Serial port discovery
# ---------------------------------------------------------------------------
def _is_usb_serial(description: str, hwid: str, manufacturer: str = "") -> bool:
    haystack = f"{description} {hwid} {manufacturer}".casefold()
    return any(keyword in haystack for keyword in USB_SERIAL_KEYWORDS)


def list_serial_ports() -> List[Dict[str, Any]]:
    """Return structured serial ports plus the always-available mock port.

    USB serial adapters (CH340/CH341/CP210x/FTDI/Arduino/USB Serial) are
    sorted first, then ``mock:grbl``, then any remaining native ports.
    """

    found: List[Dict[str, Any]] = []
    if _serial_list_ports is not None:
        try:
            for info in _serial_list_ports.comports():
                port = str(getattr(info, "device", "") or "").strip()
                if not port:
                    continue
                description = str(getattr(info, "description", "") or "").strip()
                hwid = str(getattr(info, "hwid", "") or "").strip()
                manufacturer = str(getattr(info, "manufacturer", "") or "").strip()
                is_usb = _is_usb_serial(description, hwid, manufacturer)
                found.append(
                    {
                        "port": port,
                        "description": description or "未知串口设备",
                        "hwid": hwid,
                        "manufacturer": manufacturer,
                        "is_usb_serial": bool(is_usb),
                        "is_mock": False,
                        "recommended": bool(is_usb),
                        "kind": "usb-serial" if is_usb else "serial",
                    }
                )
        except Exception:
            # Port enumeration must never take the workbench down.
            found = []

    usb_ports = sorted(
        (item for item in found if item["is_usb_serial"]),
        key=lambda item: item["port"].casefold(),
    )
    other_ports = sorted(
        (item for item in found if not item["is_usb_serial"]),
        key=lambda item: item["port"].casefold(),
    )

    mock_port: Dict[str, Any] = {
        "port": MOCK_PORT,
        "description": MOCK_DESCRIPTION,
        "hwid": "MOCK://grbl-1.1h",
        "manufacturer": "Hybrid PDF Plotter",
        "is_usb_serial": False,
        "is_mock": True,
        "recommended": True,
        "kind": "mock",
    }
    return usb_ports + [mock_port] + other_ports


def recommended_port(ports: Optional[Sequence[Dict[str, Any]]] = None) -> str:
    """Return the best port to preselect in the UI (USB first, else mock)."""

    items = list(ports) if ports is not None else list_serial_ports()
    for item in items:
        if item.get("is_usb_serial"):
            return str(item.get("port"))
    return MOCK_PORT


# ---------------------------------------------------------------------------
# Mock GRBL 1.1h transport
# ---------------------------------------------------------------------------
class MockGrblTransport:
    """Thread-safe in-process emulation of a GRBL 1.1h serial controller.

    The transport speaks the same *bytes* API as ``serial.Serial``:
    :meth:`write` accepts ``bytes`` and :meth:`readline` returns ``bytes``.
    Every normal command is answered with a line-level ``ok`` (after an
    optional ``mock_delay_sec`` pause), while realtime bytes are handled out of
    band exactly like GRBL does.
    """

    banner = "Grbl 1.1h ['$' for help]"

    def __init__(self, delay_sec: float = 0.002):
        self.delay_sec = max(0.0, float(delay_sec))
        self._lock = threading.RLock()
        self._out: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self._closed = False

        # Full wire record for tests / the console log.
        self.records: List[Dict[str, Any]] = []
        self.received_lines: List[str] = []
        self.realtime_commands: List[str] = []
        # Only the GRBL 1.1 feed-override bytes (0x90..0x94), in wire order.
        self.feed_override_commands: List[str] = []
        self.feed_override_bytes: List[int] = []

        # Minimal controller state so ``?`` reports something believable.
        self.state = "Idle"
        self.position = [0.0, 0.0, 0.0]
        self._absolute = True
        self._inch = False
        self._feed = 0.0

        self._put_line(self.banner)

    # -- serial-like API ---------------------------------------------------
    @property
    def is_open(self) -> bool:
        return not self._closed

    @property
    def in_waiting(self) -> int:
        return self._out.qsize()

    def has_data(self) -> bool:
        return not self._out.empty()

    def readline(self, timeout: float = 1.0) -> bytes:
        try:
            item = self._out.get(timeout=max(0.0, float(timeout)))
        except queue.Empty:
            return b""
        if item is None:
            return b""
        return item

    def write(self, data: Union[bytes, bytearray, str]) -> int:
        if isinstance(data, (bytes, bytearray)):
            text = bytes(data).decode("latin-1", errors="replace")
            length = len(data)
        else:
            text = str(data)
            length = len(text.encode("latin-1", errors="replace"))
        with self._lock:
            if self._closed:
                raise IOError("mock:grbl 端口已关闭")

        # GRBL 1.1 feed override bytes are single realtime characters.  They
        # must be recorded as-is (the firmware does not answer them with ok).
        override_chars = [char for char in text if ord(char) in FEED_OVERRIDE_LABELS]
        if override_chars:
            with self._lock:
                for char in override_chars:
                    self.records.append(
                        {
                            "kind": "realtime",
                            "data": char,
                            "time": time.time(),
                            "label": FEED_OVERRIDE_LABELS[ord(char)],
                        }
                    )
                    self.realtime_commands.append(char)
                    self.feed_override_commands.append(char)
                    self.feed_override_bytes.append(ord(char))
            for char in override_chars:
                text = text.replace(char, "")
            if not text.strip():
                return length

        if "\x18" in text:
            self._soft_reset()
            return length

        stripped = text.strip()
        if stripped == "!":
            self._feed_hold()
            return length
        if stripped == "~":
            self._cycle_start()
            return length
        if stripped == "?":
            self._status_report()
            return length

        for raw in re.split(r"[\r\n]+", text):
            line = raw.strip()
            if line:
                self._handle_line(line)
        return length

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._out.put(None)

    def flush_input(self) -> None:
        while True:
            try:
                self._out.get_nowait()
            except queue.Empty:
                break

    # -- internals ---------------------------------------------------------
    def _put_line(self, line: str) -> None:
        self._out.put(line.encode("latin-1", errors="replace"))

    def _record(self, kind: str, data: str) -> None:
        with self._lock:
            self.records.append({"kind": kind, "data": data, "time": time.time()})
            if kind == "line":
                self.received_lines.append(data)
            else:
                self.realtime_commands.append(data)

    def _soft_reset(self) -> None:
        self._record("realtime", "\x18")
        with self._lock:
            self.state = "Alarm"
            self._absolute = True
            self._inch = False
        # A real soft reset drops the receive buffer and prints the banner.
        self.flush_input()
        self._put_line(self.banner)

    def _feed_hold(self) -> None:
        self._record("realtime", "!")
        with self._lock:
            self.state = "Hold"
        self._status_report()

    def _cycle_start(self) -> None:
        self._record("realtime", "~")
        with self._lock:
            self.state = "Run" if self.state == "Hold" else "Idle"
        self._status_report()

    def _status_report(self) -> None:
        with self._lock:
            state = self.state
            x, y, z = self.position
            feed = self._feed
        self._put_line(f"<{state}|MPos:{x:.3f},{y:.3f},{z:.3f}|FS:{feed:.0f},0>")

    def _handle_line(self, line: str) -> None:
        self._record("line", line)
        # Simulated transmission time.  Do not hold the lock while sleeping so
        # realtime ``!`` / ``~`` / soft-reset bytes stay responsive.
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)

        upper = line.upper()
        if upper.startswith("$X"):
            with self._lock:
                self.state = "Idle"
            self._put_line("ok")
            return
        if upper.startswith("$H"):
            with self._lock:
                self.state = "Idle"
                self.position = [0.0, 0.0, 0.0]
            self._put_line("ok")
            return
        if upper.startswith("$"):
            self._put_line("ok")
            return

        words = [(letter.upper(), float(value)) for letter, value in _WORD_RE.findall(line)]
        g_values = [int(round(value)) for letter, value in words if letter == "G"]
        with self._lock:
            if 20 in g_values:
                self._inch = True
            if 21 in g_values:
                self._inch = False
            if 90 in g_values:
                self._absolute = True
            if 91 in g_values:
                self._absolute = False
            unit = 25.4 if self._inch else 1.0
            for letter, value in words:
                if letter == "F":
                    self._feed = abs(value) * unit
            if 92 in g_values:
                for letter, _value in words:
                    if letter == "X":
                        self.position[0] = 0.0
                    elif letter == "Y":
                        self.position[1] = 0.0
                    elif letter == "Z":
                        self.position[2] = 0.0
            elif 0 in g_values or 1 in g_values:
                for letter, value in words:
                    if letter == "X":
                        self.position[0] = (
                            value * unit
                            if self._absolute
                            else self.position[0] + value * unit
                        )
                    elif letter == "Y":
                        self.position[1] = (
                            value * unit
                            if self._absolute
                            else self.position[1] + value * unit
                        )
                    elif letter == "Z":
                        self.position[2] = (
                            value * unit
                            if self._absolute
                            else self.position[2] + value * unit
                        )
        self._put_line("ok")


# ---------------------------------------------------------------------------
# Machine profile helpers
# ---------------------------------------------------------------------------
_MACHINE_OVERRIDE_FIELDS = (
    "z_up",
    "z_down",
    "z_speed",
    "feed_rate",
    "rapid_rate",
    "dwell_down_sec",
    "dwell_up_sec",
    "bed_width_mm",
    "bed_height_mm",
    "safe_margin_mm",
)


def coerce_machine_profile(
    machine_profile: Optional[Union[MachineProfile, Dict[str, Any], str, Path]] = None,
) -> MachineProfile:
    """Accept a profile object, a flat override dict or a YAML path."""

    if machine_profile is None:
        return load_machine_profile()
    if isinstance(machine_profile, MachineProfile):
        return machine_profile
    if isinstance(machine_profile, dict):
        base = load_machine_profile()
        for key in _MACHINE_OVERRIDE_FIELDS:
            if key in machine_profile and machine_profile[key] is not None:
                setattr(base, key, float(machine_profile[key]))
        if machine_profile.get("page_origin") is not None:
            base.page_origin = normalize_page_origin(machine_profile["page_origin"])
        if machine_profile.get("origin_reference") is not None:
            base.origin_reference = normalize_origin_reference(
                machine_profile["origin_reference"]
            )
        for key in ("flip_x", "flip_y", "swap_xy"):
            if key in machine_profile and machine_profile[key] is not None:
                setattr(base, key, bool(machine_profile[key]))
        return base
    if isinstance(machine_profile, (str, Path)):
        return MachineProfile.load(machine_profile)
    raise TypeError(f"unsupported machine_profile type: {type(machine_profile)!r}")


def _fmt(value: float, digits: int = 3) -> str:
    value = float(value)
    if abs(value) < 0.5 * 10 ** (-digits):
        value = 0.0
    return f"{value:.{digits}f}"


class _JobCancelled(Exception):
    """Internal control-flow exception used to unwind the job thread."""


# ---------------------------------------------------------------------------
# Sender / multi-page job controller
# ---------------------------------------------------------------------------
class GrblSender:
    """Thread-safe GRBL serial sender with pause / resume / E-stop / queue."""

    def __init__(self, machine_profile: Optional[Union[MachineProfile, Dict[str, Any], str, Path]] = None):
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)

        self.machine: MachineProfile = coerce_machine_profile(machine_profile)
        self.transport: Optional[Any] = None
        self.port: Optional[str] = None
        self.baudrate: int = 115200

        self._status: JobStatus = JobStatus.DISCONNECTED
        self._logs: Deque[Dict[str, Any]] = deque(maxlen=400)

        self._job_thread: Optional[threading.Thread] = None
        # Monotonic token so a stale job thread can never overwrite the state
        # of a newer connection after disconnect/connect.
        self._generation: int = 0
        self._cancel = threading.Event()
        self._paused = False
        self._waiting_paper = False
        self._waiting_message: Optional[str] = None
        self._auto_advance = False

        self._pages: List[Dict[str, Any]] = []
        self._current_page_index: int = -1
        self._total_pages: int = 0
        self._current_page_label: str = ""
        self._current_line: int = 0
        self._total_lines: int = 0
        self._done_lines: int = 0
        self._overall_total_lines: int = 0
        self._progress_pct: float = 0.0
        self._current_command: str = ""
        self._last_error: Optional[str] = None
        self._last_reply: List[str] = []
        self._started_at: Optional[float] = None
        self._finished_at: Optional[float] = None
        self._estimated_total_sec: float = 0.0
        self._position = {"x": 0.0, "y": 0.0, "z": float(self.machine.z_up)}

        # ---- M7 live writing trace ---------------------------------------
        # ``sent_line_index`` is 1..total_lines within the current page while
        # ``current_source_line`` is the matching 1-based line number in the
        # original .gcode file (comments / blank lines included).
        self._current_sent_line: int = 0
        self._current_source_line: int = 0
        self._current_job_id: str = ""
        self._current_page_key: Any = None
        self._pen_is_down: bool = False
        self._live_page_xy: List[float] = [0.0, 0.0]
        self._stream_absolute: bool = True
        self._stream_inch: bool = False

        # ---- realtime speed state ----------------------------------------
        # The base rates mirror ``self.machine`` so a caller can adjust them
        # before or during a job.  ``speed_scale`` and the optional absolute
        # overrides are applied *per line* by the streaming thread: no clamps,
        # no upper/lower bounds, only finite positive values are accepted.
        self.feed_rate: float = float(self.machine.feed_rate)
        self.rapid_rate: float = float(self.machine.rapid_rate)
        self.z_speed: float = float(self.machine.z_speed)
        self.jog_speed: float = float(self.machine.rapid_rate)
        self._jog_speed_is_custom: bool = False
        self.speed_scale: float = 1.0
        self.override_feed_rate: Optional[float] = None
        self.override_rapid_rate: Optional[float] = None
        self.override_z_speed: Optional[float] = None

        self._log("info", "GRBL 发送器已创建（尚未连接）")

    # -- small helpers -----------------------------------------------------
    @property
    def status(self) -> JobStatus:
        with self._lock:
            return self._status

    @property
    def connected(self) -> bool:
        with self._lock:
            transport = self.transport
        if transport is None:
            return False
        return bool(getattr(transport, "is_open", True))

    @property
    def position(self) -> Dict[str, float]:
        with self._lock:
            return dict(self._position)

    @property
    def received_commands(self) -> List[Dict[str, Any]]:
        """Full wire record when connected to ``mock:grbl`` (empty otherwise)."""

        with self._lock:
            transport = self.transport
        if isinstance(transport, MockGrblTransport):
            return list(transport.records)
        return []

    @property
    def mock(self) -> Optional[MockGrblTransport]:
        with self._lock:
            transport = self.transport
        return transport if isinstance(transport, MockGrblTransport) else None

    def _log(self, level: str, message: str) -> None:
        entry = {
            "time": datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "level": str(level),
            "message": str(message),
        }
        with self._lock:
            self._logs.append(entry)

    # -- connection --------------------------------------------------------
    def connect(
        self,
        port: str,
        baudrate: int = 115200,
        machine_profile: Optional[Union[MachineProfile, Dict[str, Any], str, Path]] = None,
        mock_delay_sec: float = 0.002,
    ) -> Dict[str, Any]:
        """Open ``mock:grbl`` or a real ``COMx`` port and wake up GRBL."""

        port = str(port or "").strip()
        if not port:
            raise GrblConnectionError("串口名称不能为空，请选择 COMx 或 mock:grbl")
        try:
            baudrate = int(baudrate)
        except (TypeError, ValueError):
            raise GrblConnectionError(f"无效的波特率: {baudrate!r}") from None
        if baudrate <= 0:
            raise GrblConnectionError(f"无效的波特率: {baudrate}")

        # A fresh connect always starts from a clean transport.
        self.disconnect()
        # Keep the profile handed to the constructor unless the caller passes a
        # new one explicitly.  This is what lets flip_x / flip_y / swap_xy flow
        # from ``cli.py send --flip-x ...`` into border tracing.
        machine = (
            coerce_machine_profile(machine_profile)
            if machine_profile is not None
            else self.machine
        )

        with self._lock:
            self.machine = machine
            self._position = {"x": 0.0, "y": 0.0, "z": float(machine.z_up)}
            self._pen_is_down = bool(pen_is_down(machine.z_up, machine))
            self._live_page_xy = list(machine.machine_to_page(0.0, 0.0))
            # A new connection always adopts the profile's base rates, but an
            # explicitly configured live multiplier / override is preserved so
            # "set speed, then connect" works as expected.
            self.feed_rate = float(machine.feed_rate)
            self.rapid_rate = float(machine.rapid_rate)
            self.z_speed = float(machine.z_speed)
            if not self._jog_speed_is_custom:
                self.jog_speed = float(machine.rapid_rate)

        if port == MOCK_PORT:
            transport: Any = MockGrblTransport(delay_sec=mock_delay_sec)
            with self._lock:
                self.transport = transport
                self.port = port
                self.baudrate = baudrate
            self._drain_welcome()
            with self._cond:
                self._status = JobStatus.IDLE
                self._log("info", f"已连接仿真端口 {MOCK_PORT}（GRBL 1.1h，无真实硬件）")
                self._log("info", f"仿真行延时 mock_delay_sec={max(0.0, float(mock_delay_sec)):.4f}s")
            return self.get_state()

        if serial is None:  # pragma: no cover - pyserial is in requirements
            raise GrblConnectionError(
                "未安装 pyserial，无法连接真实写字机；请运行 pip install pyserial==3.5"
            )

        try:
            ser = serial.Serial(
                port=port,
                baudrate=baudrate,
                timeout=1.0,
                write_timeout=2.0,
            )
        except Exception as exc:  # PermissionError / pyserial.SerialException
            detail = str(exc) or exc.__class__.__name__
            raise GrblConnectionError(
                f"无法打开串口 {port}：{detail}。"
                "请先关闭奎享雕刻 / Candle / 其他串口助手等占用该端口的软件，"
                "确认 USB 线已插好，并检查设备管理器中的 COM 号是否正确。"
            ) from exc

        with self._lock:
            self.transport = ser
            self.port = port
            self.baudrate = baudrate

        try:
            # Standard GRBL wake-up: two CRLF, then drain the welcome banner.
            ser.write(b"\r\n\r\n")
            time.sleep(0.25)
            self._drain_welcome()
        except Exception as exc:
            try:
                ser.close()
            except Exception:
                pass
            with self._lock:
                self.transport = None
                self.port = None
                self._status = JobStatus.DISCONNECTED
            raise GrblConnectionError(
                f"串口 {port} 已打开但无法完成 GRBL 握手：{exc}。"
                "请确认波特率（默认 115200）与固件设置一致。"
            ) from exc

        with self._cond:
            self._status = JobStatus.IDLE
            self._log("info", f"已连接真实串口 {port} @ {baudrate} baud")
        return self.get_state()

    def _drain_welcome(self) -> None:
        deadline = time.time() + 0.8
        while time.time() < deadline:
            if not self._has_data():
                break
            line = self._readline(0.15)
            if not line:
                break
            self._log("rx", line)

    def _has_data(self) -> bool:
        with self._lock:
            transport = self.transport
        if transport is None:
            return False
        if isinstance(transport, MockGrblTransport):
            return transport.has_data()
        return bool(getattr(transport, "in_waiting", 0))

    def disconnect(self) -> Dict[str, Any]:
        """Safely stop the job thread, close the port and reset all state."""

        with self._cond:
            thread = self._job_thread
            active = self._status in _ACTIVE_STATES
            had_connection = self.transport is not None or self.port is not None
            self._generation += 1
            self._cancel.set()
            self._paused = False
            self._waiting_paper = False
            self._cond.notify_all()

        if active:
            try:
                self.estop()
            except Exception as exc:  # keep disconnect best-effort
                self._log("warn", f"断开前急停未完全成功：{exc}")

        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

        with self._cond:
            transport = self.transport
            self.transport = None
            self.port = None
            self.baudrate = 115200
            self._status = JobStatus.DISCONNECTED
            self._job_thread = None
            self._cancel.set()
            self._paused = False
            self._waiting_paper = False
            self._waiting_message = None
            self._pages = []
            self._current_page_index = -1
            self._total_pages = 0
            self._current_page_label = ""
            self._current_line = 0
            self._total_lines = 0
            self._done_lines = 0
            self._overall_total_lines = 0
            self._progress_pct = 0.0
            self._current_command = ""
            self._last_error = None
            self._started_at = None
            self._finished_at = None
            self._estimated_total_sec = 0.0
            self._current_sent_line = 0
            self._current_source_line = 0
            self._current_job_id = ""
            self._current_page_key = None
            self._pen_is_down = False
            self._live_page_xy = [0.0, 0.0]
            self._stream_absolute = True
            self._stream_inch = False
            if had_connection:
                self._log("info", "串口已断开，发送器状态复位")

        if transport is not None:
            try:
                transport.close()
            except Exception:
                pass
        return self.get_state()

    # Alias used by the FastAPI shutdown lifespan.
    shutdown = disconnect

    # -- low level I/O -----------------------------------------------------
    def _readline(self, timeout: float = 0.25) -> str:
        with self._lock:
            transport = self.transport
        if transport is None:
            return ""
        try:
            if isinstance(transport, MockGrblTransport):
                raw = transport.readline(timeout)
            else:
                raw = transport.readline()
        except Exception as exc:
            raise GrblConnectionError(f"串口读取失败：{exc}") from exc
        if not raw:
            return ""
        if isinstance(raw, (bytes, bytearray)):
            return bytes(raw).decode("utf-8", errors="replace").strip()
        return str(raw).strip()

    def _write_raw(self, data: bytes) -> None:
        with self._lock:
            transport = self.transport
        if transport is None:
            raise GrblConnectionError("尚未连接写字机，请先选择端口并连接")
        try:
            transport.write(data)
        except Exception as exc:
            raise GrblConnectionError(f"串口写入失败：{exc}") from exc

    def _write_realtime(self, data: bytes) -> None:
        self._write_raw(data)
        if data == RT_SOFT_RESET:
            label = "\\x18 Soft Reset"
        elif data == RT_FEED_HOLD:
            label = "! Feed Hold"
        elif data == RT_CYCLE_START:
            label = "~ Cycle Start"
        elif len(data) == 1 and data[0] in FEED_OVERRIDE_LABELS:
            label = f"0x{data[0]:02X} {FEED_OVERRIDE_LABELS[data[0]]}"
        else:  # pragma: no cover - only the GRBL realtime bytes are used
            label = repr(data)
        self._log("tx", f"[实时] {label}")

    def _send_line(
        self,
        command: str,
        *,
        timeout: float = 8.0,
        check_cancel: bool = True,
        raise_on_error: bool = True,
    ) -> Dict[str, Any]:
        command = str(command).replace("\r", " ").replace("\n", " ").strip()
        if not command:
            return {"ok": True, "command": "", "responses": []}
        self._log("tx", command)
        self._write_raw((command + "\n").encode("utf-8", errors="replace"))

        responses: List[str] = []
        deadline = time.time() + max(0.1, float(timeout))
        while time.time() < deadline:
            # Only the active job thread honours the cancel flag; manual jog /
            # pen commands issued after an E-stop must still work.
            if check_cancel and self._cancel.is_set() and self._job_thread is not None:
                raise _JobCancelled()
            line = self._readline(0.2)
            if not line:
                continue
            self._log("rx", line)
            responses.append(line)
            lowered = line.lower()
            if lowered.startswith("ok"):
                with self._lock:
                    self._last_reply = responses[-10:]
                return {"ok": True, "command": command, "responses": responses}
            if lowered.startswith("error"):
                if raise_on_error:
                    raise GrblCommandError(command, line)
                with self._lock:
                    self._last_reply = responses[-10:]
                return {"ok": False, "command": command, "responses": responses}
            if lowered.startswith("alarm"):
                if raise_on_error:
                    raise GrblAlarmError(command, line)
                with self._lock:
                    self._last_reply = responses[-10:]
                return {"ok": False, "command": command, "responses": responses}
            # Status reports / welcome banners are informational only.
        if raise_on_error:
            raise GrblCommandError(command, f"等待 ok 超时（{timeout:.1f}s）")
        return {"ok": False, "command": command, "responses": responses}

    def _send_sequence(self, commands: Sequence[str], **kwargs: Any) -> List[Dict[str, Any]]:
        return [self._send_line(command, **kwargs) for command in commands]

    # -- guards ------------------------------------------------------------
    def _ensure_connected_locked(self) -> None:
        transport = self.transport
        if transport is None or not getattr(transport, "is_open", True):
            raise GrblConnectionError("尚未连接写字机，请先选择端口并连接")

    def _require_manual_mode(self, action: str) -> None:
        self._ensure_connected_locked()
        if self._status == JobStatus.RUNNING:
            raise GrblStateError(f"{action} 被拒绝：作业正在运行，请先【暂停】或【急停】")
        if self._status == JobStatus.ERROR:
            raise GrblStateError(f"{action} 被拒绝：控制器处于 ERROR，请先解锁 $X 或重新连接")
        if self._status == JobStatus.DISCONNECTED:
            raise GrblConnectionError("尚未连接写字机")
        if self._status not in _MANUAL_STATES:  # pragma: no cover - exhaustive
            raise GrblStateError(f"{action} 被拒绝：当前状态 {self._status.value} 不允许手动操作")

    # -- realtime speed (no upper/lower bounds) ---------------------------
    @staticmethod
    def _validated_speed(value: Any, name: str) -> float:
        """Accept any finite number > 0; deliberately impose no range."""

        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} 必须是有限正数（收到 {value!r}）") from None
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"{name} 必须是有限正数（收到 {value!r}）")
        return number

    def get_speed(self) -> Dict[str, Any]:
        """Return the live speed state (base rates, scale and overrides)."""

        with self._lock:
            return {
                "feed_rate": float(self.feed_rate),
                "rapid_rate": float(self.rapid_rate),
                "z_speed": float(self.z_speed),
                "jog_speed": float(self.jog_speed),
                "speed_scale": float(self.speed_scale),
                "override_feed_rate": (
                    None
                    if self.override_feed_rate is None
                    else float(self.override_feed_rate)
                ),
                "override_rapid_rate": (
                    None
                    if self.override_rapid_rate is None
                    else float(self.override_rapid_rate)
                ),
                "override_z_speed": (
                    None
                    if self.override_z_speed is None
                    else float(self.override_z_speed)
                ),
            }

    def set_speed(
        self,
        feed_rate: Optional[float] = None,
        rapid_rate: Optional[float] = None,
        z_speed: Optional[float] = None,
        jog_speed: Optional[float] = None,
        speed_scale: Optional[float] = None,
        override_feed_rate: Optional[float] = None,
        override_rapid_rate: Optional[float] = None,
        override_z_speed: Optional[float] = None,
        clear_overrides: bool = False,
    ) -> Dict[str, Any]:
        """Update the live speed state **without any bounds or clamps**.

        This method is intentionally allowed while disconnected, idle, paused
        or ``RUNNING``.  The streaming thread re-reads the state before every
        G-code line, so the *next* line already uses the new speed.  Only
        finite positive values are accepted; values such as ``0.5``,
        ``50000`` or ``speed_scale=12.5`` (and even ``rapid_rate < feed_rate``)
        are preserved exactly as supplied.
        """

        changes: List[str] = []
        with self._lock:
            if clear_overrides:
                self.override_feed_rate = None
                self.override_rapid_rate = None
                self.override_z_speed = None
                changes.append("overrides=cleared")

            if feed_rate is not None:
                value = self._validated_speed(feed_rate, "feed_rate")
                self.feed_rate = value
                self.machine.feed_rate = value
                changes.append(f"feed={value:g}")

            if rapid_rate is not None:
                value = self._validated_speed(rapid_rate, "rapid_rate")
                self.rapid_rate = value
                self.machine.rapid_rate = value
                if not self._jog_speed_is_custom:
                    self.jog_speed = value
                changes.append(f"rapid={value:g}")

            if z_speed is not None:
                value = self._validated_speed(z_speed, "z_speed")
                self.z_speed = value
                self.machine.z_speed = value
                changes.append(f"z={value:g}")

            if jog_speed is not None:
                value = self._validated_speed(jog_speed, "jog_speed")
                self.jog_speed = value
                self._jog_speed_is_custom = True
                changes.append(f"jog={value:g}")

            if speed_scale is not None:
                value = self._validated_speed(speed_scale, "speed_scale")
                self.speed_scale = value
                changes.append(f"scale={value:g}")

            if override_feed_rate is not None:
                value = self._validated_speed(
                    override_feed_rate, "override_feed_rate"
                )
                self.override_feed_rate = value
                changes.append(f"override_feed={value:g}")

            if override_rapid_rate is not None:
                value = self._validated_speed(
                    override_rapid_rate, "override_rapid_rate"
                )
                self.override_rapid_rate = value
                changes.append(f"override_rapid={value:g}")

            if override_z_speed is not None:
                value = self._validated_speed(
                    override_z_speed, "override_z_speed"
                )
                self.override_z_speed = value
                changes.append(f"override_z={value:g}")

            snapshot = {
                "feed_rate": float(self.feed_rate),
                "rapid_rate": float(self.rapid_rate),
                "z_speed": float(self.z_speed),
                "jog_speed": float(self.jog_speed),
                "speed_scale": float(self.speed_scale),
                "override_feed_rate": self.override_feed_rate,
                "override_rapid_rate": self.override_rapid_rate,
                "override_z_speed": self.override_z_speed,
            }

        self._log(
            "info",
            "实时速度已更新（无限制）: " + (", ".join(changes) if changes else "无变化")
            + f" | base feed={snapshot['feed_rate']:g} rapid={snapshot['rapid_rate']:g} "
            f"z={snapshot['z_speed']:g} jog={snapshot['jog_speed']:g} "
            f"scale={snapshot['speed_scale']:g}",
        )
        return snapshot

    def _rewrite_speed_line(self, text: str) -> str:
        """Apply ``speed_scale`` / absolute overrides to one G-code line.

        * ``G1 Z... F...`` (Z-only) -> ``override_z_speed`` or original ``F``;
        * ``G0 ... F...`` (travel)  -> ``override_rapid_rate`` or original ``F``;
        * ``G1 ... F...`` (drawing) -> ``override_feed_rate`` or original ``F``;
        * the chosen base is then multiplied by ``speed_scale``.

        Lines that carry no ``F`` word, or that are not G0/G1 motion, are
        returned unchanged.
        """

        with self._lock:
            scale = float(self.speed_scale)
            override_feed = self.override_feed_rate
            override_rapid = self.override_rapid_rate
            override_z = self.override_z_speed

        if scale == 1.0 and all(
            value is None for value in (override_feed, override_rapid, override_z)
        ):
            return text

        match = _F_WORD_RE.search(text)
        if match is None:
            return text

        words = [
            (word.group(1).upper(), float(word.group(2)))
            for word in _WORD_RE.finditer(text)
        ]
        g_values = {int(round(value)) for letter, value in words if letter == "G"}
        has_z = any(letter == "Z" for letter, _value in words)
        has_xy = any(letter in ("X", "Y") for letter, _value in words)

        if 1 in g_values and has_z and not has_xy:
            override = override_z
        elif 0 in g_values:
            override = override_rapid
        elif 1 in g_values:
            override = override_feed
        else:
            return text

        base = float(override) if override is not None else float(match.group(1))
        speed = base * scale
        if not math.isfinite(speed) or speed <= 0:
            # Never emit an invalid / non-positive F word.
            return text
        return _F_WORD_RE.sub(lambda _m: f"F{speed:.3f}", text, count=1)

    def send_feed_override(self, action: str) -> Dict[str, Any]:
        """Send a GRBL 1.1 native realtime feed-override byte."""

        key = str(action or "").strip().lower()
        if key not in FEED_OVERRIDE_BYTES:
            allowed = "/".join(FEED_OVERRIDE_BYTES)
            raise ValueError(f"action 必须是 {allowed}，收到 {action!r}")
        code = FEED_OVERRIDE_BYTES[key]
        with self._lock:
            self._ensure_connected_locked()
        self._write_realtime(bytes([code]))
        self._log(
            "info",
            f"GRBL 实时进给倍率 {key} -> 0x{code:02X}",
        )
        state = self.get_state()
        state["feed_override"] = {"action": key, "byte": f"0x{code:02X}"}
        return state

    # -- manual machine tools ---------------------------------------------
    def map_jog_delta(self, dx: float, dy: float) -> Tuple[float, float]:
        """Map a logical page-space jog delta onto machine axes.

        This is intentionally a differential of
        :meth:`MachineProfile.page_to_machine`, so the jog pad, the generated
        G-code and the border tracer all obey exactly the same ``flip_x`` /
        ``flip_y`` / ``swap_xy`` transform.
        """

        with self._lock:
            mdx, mdy = self.machine.map_delta_to_machine(float(dx), float(dy))
        return (float(mdx), float(mdy))

    def set_axes(
        self,
        flip_x: Optional[bool] = None,
        flip_y: Optional[bool] = None,
        swap_xy: Optional[bool] = None,
        page_origin: Optional[str] = None,
        origin_reference: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Switch the live axis mapping without reconnecting the serial port.

        Safe while disconnected, idle or paused.  Only a ``RUNNING`` job is
        refused: mirroring the axes halfway through a page would produce a
        visibly split drawing.
        """

        with self._lock:
            if self._status == JobStatus.RUNNING:
                raise GrblStateError(
                    "轴向映射被拒绝：作业正在运行，请先【暂停】或【急停】后再翻转轴向"
                )
            changes: List[str] = []
            if flip_x is not None:
                value = bool(flip_x)
                if self.machine.flip_x != value:
                    changes.append(f"flip_x={'ON' if value else 'OFF'}")
                self.machine.flip_x = value
            if flip_y is not None:
                value = bool(flip_y)
                if self.machine.flip_y != value:
                    changes.append(f"flip_y={'ON' if value else 'OFF'}")
                self.machine.flip_y = value
            if swap_xy is not None:
                value = bool(swap_xy)
                if self.machine.swap_xy != value:
                    changes.append(f"swap_xy={'ON' if value else 'OFF'}")
                self.machine.swap_xy = value
            if page_origin is not None:
                origin = normalize_page_origin(page_origin)
                if self.machine.page_origin != origin:
                    changes.append(f"page_origin={origin}")
                self.machine.page_origin = origin
            if origin_reference is not None:
                ref = normalize_origin_reference(origin_reference)
                if self.machine.origin_reference != ref:
                    changes.append(f"origin_reference={ref}")
                self.machine.origin_reference = ref
                if ref == "page":
                    self.machine.origin_box = None

            # The live pen-tip readout is expressed in page coordinates, so a
            # mapping change must immediately re-derive it from the same
            # physical machine position.
            self._live_page_xy = list(
                self.machine.machine_to_page(
                    float(self._position["x"]), float(self._position["y"])
                )
            )

            self._log(
                "info",
                "轴向映射已更新: "
                + (", ".join(changes) if changes else "无变化")
                + f" [{self.machine.axis_status}]"
                + "（点动 / 生成立即生效）",
            )
            state = self.get_state()
            message = (
                "轴向映射已更新：" if changes else "轴向映射无变化："
            ) + self.machine.axis_status
            state["message"] = message
            state["changed"] = changes
            return state

    def sync_machine_profile(self, machine: MachineProfile) -> Dict[str, Any]:
        """Mirror saved Z-axis / speed / axis settings into the live sender.

        ``POST /api/machine_profile`` calls this so ``machine_profile.yaml``
        remains the single source of truth.  A running job is never re-mapped
        mid-page; the caller decides whether to skip or surface that.
        """

        with self._lock:
            if self._status == JobStatus.RUNNING:
                raise GrblStateError("作业正在运行，机器参数只能保存，不能实时同步")
            self.machine.z_up = float(machine.z_up)
            self.machine.z_down = float(machine.z_down)
            self.machine.z_speed = float(machine.z_speed)
            self.machine.feed_rate = float(machine.feed_rate)
            self.machine.rapid_rate = float(machine.rapid_rate)
            self.machine.dwell_down_sec = float(machine.dwell_down_sec)
            self.machine.dwell_up_sec = float(machine.dwell_up_sec)
            self.machine.content_scale = float(getattr(machine, "content_scale", 1.0) or 1.0)
            self.feed_rate = float(machine.feed_rate)
            self.rapid_rate = float(machine.rapid_rate)
            self.z_speed = float(machine.z_speed)
            if not self._jog_speed_is_custom:
                self.jog_speed = float(machine.rapid_rate)
            return self.set_axes(
                flip_x=machine.flip_x,
                flip_y=machine.flip_y,
                swap_xy=machine.swap_xy,
                page_origin=machine.page_origin,
                origin_reference=machine.origin_reference,
            )

    def jog(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        feed: Optional[float] = None,
        apply_axis_map: bool = True,
    ) -> Dict[str, Any]:
        """Relative jog using ``G91 -> G1 -> G90`` (GRBL 0.9 & 1.1 safe).

        With ``apply_axis_map=True`` (the default) the logical page-space
        ``dx`` / ``dy`` are converted through the same profile transform as
        the G-code before they are sent, so the X+ / Y+ test buttons already
        honour ``flip_x`` / ``flip_y`` / ``swap_xy``.
        """

        with self._lock:
            self._require_manual_mode("点动")
            dx, dy, dz = float(dx), float(dy), float(dz)
            if not all(math.isfinite(value) for value in (dx, dy, dz)):
                raise ValueError("点动距离必须是有限数值")
            if max(abs(dx), abs(dy), abs(dz)) < 1e-9:
                return self.get_state()
            rate = (
                float(feed)
                if feed is not None
                else float(self.jog_speed)
            )
            if rate <= 0:
                raise ValueError("点动进给必须大于 0")
            if apply_axis_map:
                mdx, mdy = self.map_jog_delta(dx, dy)
            else:
                mdx, mdy = dx, dy
            self._send_line("G91")
            self._send_line(
                f"G1 X{_fmt(mdx)} Y{_fmt(mdy)} Z{_fmt(dz)} F{_fmt(rate)}"
            )
            self._send_line("G90")
            # Track the physical GRBL position, not the logical page one.
            self._position["x"] += mdx
            self._position["y"] += mdy
            self._position["z"] += dz
            self._pen_is_down = bool(pen_is_down(self._position["z"], self.machine))
            self._log(
                "info",
                f"点动 逻辑(dx={dx:.3f}, dy={dy:.3f}) -> "
                f"机器(X{_fmt(mdx)}, Y{_fmt(mdy)}, Z{_fmt(dz)}) "
                f"F={rate:.0f} [{self.machine.axis_status}]",
            )
            state = self.get_state()
            state["last_jog"] = {
                "logical": {"dx": dx, "dy": dy, "dz": dz},
                "machine": {"dx": mdx, "dy": mdy, "dz": dz},
                "apply_axis_map": bool(apply_axis_map),
                "axes": self.machine.axis_status,
            }
            return state

    def set_zero(self, axes: str = "XYZ") -> Dict[str, Any]:
        """Set the current position as work zero with ``G92``."""

        with self._lock:
            self._require_manual_mode("设零")
            requested = str(axes or "").upper()
            normalized = "".join(axis for axis in ("X", "Y", "Z") if axis in requested)
            if not normalized:
                raise ValueError("axes 必须是 XYZ / XY / Z 的非空组合")
            words = " ".join(f"{axis}0.000" for axis in normalized)
            self._send_line(f"G92 {words}")
            for axis in normalized:
                self._position[axis.lower()] = 0.0
            self._log("info", f"已把当前位置设为零点：G92 {words}")
        return self.get_state()

    def pen_up(self) -> Dict[str, Any]:
        with self._lock:
            self._require_manual_mode("抬笔")
            self._send_line("G90")
            self._send_line(f"G0 Z{_fmt(self.machine.z_up)}")
            self._position["z"] = float(self.machine.z_up)
            self._pen_is_down = False
            self._log("info", f"测试抬笔：G0 Z{_fmt(self.machine.z_up)}")
        return self.get_state()

    def pen_down(self) -> Dict[str, Any]:
        with self._lock:
            self._require_manual_mode("落笔")
            self._send_line("G90")
            self._send_line(f"G1 Z{_fmt(self.machine.z_down)} F{_fmt(self.machine.z_speed)}")
            self._position["z"] = float(self.machine.z_down)
            self._pen_is_down = bool(pen_is_down(self.machine.z_down, self.machine))
            self._log("info", f"测试落笔：G1 Z{_fmt(self.machine.z_down)}")
        return self.get_state()

    def go_home(self) -> Dict[str, Any]:
        """Force a safe pen lift *before* the rapid move back to X0 Y0."""

        with self._lock:
            self._require_manual_mode("回原点")
            self._send_line("G90")
            self._send_line(f"G0 Z{_fmt(self.machine.z_up)}")
            self._send_line(
                f"G0 X0.000 Y0.000 F{_fmt(self.machine.rapid_rate)}"
            )
            self._position = {"x": 0.0, "y": 0.0, "z": float(self.machine.z_up)}
            self._pen_is_down = False
            self._log("info", "安全抬笔回原点：G0 Z{z_up} -> G0 X0 Y0")
        return self.get_state()

    def unlock(self) -> Dict[str, Any]:
        with self._lock:
            self._ensure_connected_locked()
            self._send_line("$X")
            self._log("warn", "已发送 $X 解除 GRBL Alarm 锁")
        return self.get_state()

    def send_raw_command(self, command: str) -> Dict[str, Any]:
        """Send one custom G-code / ``$`` line and return GRBL's replies."""

        command = str(command or "").strip()
        if not command:
            raise ValueError("自定义指令不能为空")
        if "\n" in command or "\r" in command:
            raise ValueError("自定义指令只能是一行")
        with self._lock:
            self._ensure_connected_locked()
            kind = "realtime" if command in {"!", "~", "?"} else "line"
            if command == "?":
                self._log("tx", "?")
                self._write_raw(b"?")
                time.sleep(0.05)
                reply = self._readline(0.25)
                if reply:
                    self._log("rx", reply)
                return {"ok": True, "command": command, "responses": [reply] if reply else []}
            if command in {"!", "~"}:
                self._write_realtime(command.encode("ascii"))
                return {"ok": True, "command": command, "responses": []}
            if command == "\\x18" or command == "CTRL-X":
                self._write_realtime(RT_SOFT_RESET)
                return {"ok": True, "command": command, "responses": []}
            result = self._send_line(command, check_cancel=False)
            self._log("info", f"自定义指令 {command!r} 已发送（{kind}）")
            return result

    def trace_border(
        self,
        min_x: float,
        min_y: float,
        max_x: float,
        max_y: float,
        feed: Optional[float] = None,
        *,
        page_space: bool = True,
    ) -> Dict[str, Any]:
        """Raise the pen and trace the job border once, never touching paper.

        The ``min_x .. max_y`` rectangle is expressed in **page millimetres**
        by default and is mapped through this sender's :class:`MachineProfile`
        (``flip_x`` / ``flip_y`` / ``swap_xy`` / offsets / page origin) before a
        single ``G0`` is emitted.  This guarantees the traced frame matches the
        flipped G-code exactly.  Pass ``page_space=False`` for raw machine
        coordinates.
        """

        with self._lock:
            self._require_manual_mode("走框巡边")
            min_x, min_y = float(min_x), float(min_y)
            max_x, max_y = float(max_x), float(max_y)
            if not all(math.isfinite(v) for v in (min_x, min_y, max_x, max_y)):
                raise ValueError("巡边坐标必须是有限数值")
            if max_x <= min_x or max_y <= min_y:
                raise ValueError(
                    f"巡边范围无效：min=({min_x:.2f},{min_y:.2f}) max=({max_x:.2f},{max_y:.2f})"
                )

            eff_machine = (
                self.machine.with_origin_box((min_x, min_y, max_x, max_y))
                if (page_space and self.machine.origin_reference == "ink_bounds")
                else self.machine
            )
            page_corners = [
                (min_x, min_y),
                (max_x, min_y),
                (max_x, max_y),
                (min_x, max_y),
            ]
            if page_space:
                machine_corners = [
                    eff_machine.map_point(x, y) for x, y in page_corners
                ]
                xs = [point[0] for point in machine_corners]
                ys = [point[1] for point in machine_corners]
                m_min_x, m_max_x = min(xs), max(xs)
                m_min_y, m_max_y = min(ys), max(ys)
            else:
                m_min_x, m_min_y, m_max_x, m_max_y = min_x, min_y, max_x, max_y

            if not (
                eff_machine.is_inside(m_min_x, m_min_y)
                and eff_machine.is_inside(m_max_x, m_max_y)
            ):
                width, height = self.machine.bed_width_mm, self.machine.bed_height_mm
                raise GrblStateError(
                    f"巡边范围超出床台 {width:.1f}×{height:.1f} mm："
                    f"({m_min_x:.2f},{m_min_y:.2f}) -> ({m_max_x:.2f},{m_max_y:.2f})"
                )
            rate = float(feed) if feed is not None else float(self.machine.rapid_rate)
            if rate <= 0:
                raise ValueError("巡边进给必须大于 0")

            corners = [
                (m_min_x, m_min_y),
                (m_max_x, m_min_y),
                (m_max_x, m_max_y),
                (m_min_x, m_max_y),
                (m_min_x, m_min_y),
            ]
            self._send_line("G90")
            self._send_line(f"G0 Z{_fmt(self.machine.z_up)}")
            for x, y in corners:
                self._send_line(f"G0 X{_fmt(x)} Y{_fmt(y)} F{_fmt(rate)}")
            self._position["z"] = float(self.machine.z_up)
            self._position["x"] = m_min_x
            self._position["y"] = m_min_y
            self._log(
                "info",
                "抬笔走框巡边完成："
                f"({m_min_x:.2f},{m_min_y:.2f}) -> ({m_max_x:.2f},{m_min_y:.2f}) -> "
                f"({m_max_x:.2f},{m_max_y:.2f}) -> ({m_min_x:.2f},{m_max_y:.2f}) -> 起点"
                + (
                    f" [page ({min_x:.2f},{min_y:.2f})->({max_x:.2f},{max_y:.2f})"
                    f" · {self.machine.axis_status}]"
                    if page_space
                    else ""
                ),
            )
            state = self.get_state()
            state["trace_bounds"] = {
                "min_x": m_min_x,
                "min_y": m_min_y,
                "max_x": m_max_x,
                "max_y": m_max_y,
            }
            return state

    # -- realtime live trace ----------------------------------------------
    def _track_stream_line(self, text: str) -> None:
        """Update the live machine/pen state from one streamed G-code line.

        This is intentionally a tiny modal parser (G20/G21/G90/G91/G92 plus
        X/Y/Z words): it mirrors the generated G-code subset and makes
        ``live_page_xy`` / ``pen_is_down`` available to the browser without
        waiting for a GRBL ``?`` status report.
        """

        code = _PAREN_COMMENT_RE.sub("", str(text))
        code = code.split(";", 1)[0].split("*", 1)[0].strip()
        if not code:
            return
        words = [
            (letter.upper(), float(value))
            for letter, value in _WORD_RE.findall(code)
        ]
        if not words:
            return
        g_values = {int(round(value)) for letter, value in words if letter == "G"}
        with self._lock:
            if 20 in g_values:
                self._stream_inch = True
            if 21 in g_values:
                self._stream_inch = False
            if 90 in g_values:
                self._stream_absolute = True
            if 91 in g_values:
                self._stream_absolute = False
            unit = 25.4 if self._stream_inch else 1.0
            x = float(self._position["x"])
            y = float(self._position["y"])
            z = float(self._position["z"])
            axis_values = {
                letter: value * unit for letter, value in words if letter in {"X", "Y", "Z"}
            }
            if 92 in g_values:  # G92 sets the current position in place.
                if "X" in axis_values or "Y" in axis_values or "Z" in axis_values:
                    x = float(axis_values.get("X", 0.0))
                    y = float(axis_values.get("Y", 0.0))
                    z = float(axis_values.get("Z", 0.0))
            elif 0 in g_values or 1 in g_values:
                for axis, letter in (("x", "X"), ("y", "Y"), ("z", "Z")):
                    if letter not in axis_values:
                        continue
                    value = float(axis_values[letter])
                    if self._stream_absolute:
                        setattr_value = value
                    else:
                        setattr_value = float(self._position[axis]) + value
                    if axis == "x":
                        x = setattr_value
                    elif axis == "y":
                        y = setattr_value
                    else:
                        z = setattr_value
            self._position["x"] = x
            self._position["y"] = y
            self._position["z"] = z
            live_machine = self.machine
            if 0 <= self._current_page_index < len(self._pages):
                page_m = self._pages[self._current_page_index].get("effective_machine")
                if isinstance(page_m, MachineProfile):
                    live_machine = page_m
            self._pen_is_down = bool(pen_is_down(z, live_machine))
            self._live_page_xy = [
                float(live_machine.machine_to_page(x, y)[0]),
                float(live_machine.machine_to_page(x, y)[1]),
            ]

    # -- preflight / job preparation --------------------------------------
    def _simulate_text(self, text: str, label: str) -> GCodeSimulation:
        handle = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".gcode",
            prefix="grbl_preflight_",
            delete=False,
            encoding="utf-8",
            newline="\n",
        )
        path = Path(handle.name)
        try:
            handle.write(text)
            handle.close()
            return simulate_gcode(path, self.machine)
        finally:
            try:
                if not handle.closed:
                    handle.close()
            except Exception:
                pass
            try:
                os.unlink(path)
            except OSError:
                pass

    def _prepare_pages(
        self,
        pages: Sequence[Dict[str, Any]],
        allow_out_of_bounds: bool,
    ) -> Tuple[List[Dict[str, Any]], float]:
        if not isinstance(pages, (list, tuple)) or not pages:
            raise ValueError("pages 不能为空，请至少提供一页 G-code")

        prepared: List[Dict[str, Any]] = []
        estimated_total = 0.0
        for index, page in enumerate(pages):
            if not isinstance(page, dict):
                raise ValueError(f"第 {index + 1} 页参数必须是 dict")
            label = str(page.get("label") or f"page_{index + 1:02d}")
            gcode_text = page.get("gcode_text")
            gcode_path = page.get("gcode_path")
            source = str(page.get("source") or label)
            resolved_gcode_path: Optional[str] = str(gcode_path) if gcode_path else None

            if gcode_text is None:
                if not gcode_path:
                    raise ValueError(
                        f"第 {index + 1} 页（{label}）缺少 gcode_path 或 gcode_text"
                    )
                path = Path(str(gcode_path)).expanduser()
                if not path.is_file():
                    raise FileNotFoundError(f"G-code 文件不存在：{path}")
                gcode_text = path.read_text(encoding="utf-8", errors="replace")
                source = str(path)
                resolved_gcode_path = str(path)

            cleaned = clean_gcode_text(str(gcode_text))
            if not cleaned:
                raise ValueError(f"第 {index + 1} 页（{label}）清洗后没有任何可发送指令")

            simulation = self._simulate_text(str(gcode_text), label)
            out_of_bounds = int(simulation.metrics.get("out_of_bounds_segments", 0))
            if out_of_bounds > 0 and not allow_out_of_bounds:
                bounds = simulation.metrics.get("bounds_xy", {})
                raise GCodeOutOfBoundsError(
                    f"第 {index + 1} 页（{label}）检测到 {out_of_bounds} 段越界轨迹"
                    f"（床台 {self.machine.bed_width_mm:.1f}×{self.machine.bed_height_mm:.1f} mm，"
                    f"实际范围 {bounds.get('min_x', 0):.2f},{bounds.get('min_y', 0):.2f} -> "
                    f"{bounds.get('max_x', 0):.2f},{bounds.get('max_y', 0):.2f} mm），"
                    "已拒绝发送。请修正 G-code，或在确认安全后显式允许越界。"
                )
            if out_of_bounds > 0:
                self._log(
                    "warn",
                    f"第 {index + 1} 页（{label}）含 {out_of_bounds} 段越界轨迹，"
                    "已按 allow_out_of_bounds=True 放行",
                )

            estimated = float(simulation.metrics.get("estimated_time_sec", 0.0))
            estimated_total += estimated
            source_line_numbers = [int(line.line_no) for line in cleaned]
            prepared.append(
                {
                    "label": label,
                    "source": source,
                    "gcode_path": resolved_gcode_path,
                    "gcode_text": str(gcode_text),
                    "page": int(page.get("page", index + 1)),
                    "page_key": page.get("page_key", page.get("page", index + 1)),
                    "job_id": str(page.get("job_id") or ""),
                    "width_mm": page.get(
                        "width_mm", round(float(simulation.page_width_mm), 4)
                    ),
                    "height_mm": page.get(
                        "height_mm", round(float(simulation.page_height_mm), 4)
                    ),
                    "effective_machine": simulation.machine,
                    "lines": cleaned,
                    "source_line_numbers": source_line_numbers,
                    "source_total_lines": int(len(str(gcode_text).splitlines())),
                    "out_of_bounds": out_of_bounds,
                    "estimated_sec": estimated,
                    "bounds": dict(simulation.metrics.get("bounds_xy", {})),
                    "ink_bounds": dict(simulation.metrics.get("ink_bounds", {})),
                    "metrics": dict(simulation.metrics),
                }
            )
        return prepared, estimated_total

    def preflight(
        self,
        pages: Sequence[Dict[str, Any]],
        allow_out_of_bounds: bool = False,
    ) -> List[Dict[str, Any]]:
        """Run the same simulated preflight used by :meth:`start_job`."""

        prepared, _ = self._prepare_pages(pages, allow_out_of_bounds)
        return [
            {
                "label": item["label"],
                "lines": len(item["lines"]),
                "out_of_bounds_segments": item["out_of_bounds"],
                "estimated_sec": item["estimated_sec"],
                "bounds": item["bounds"],
                "ink_bounds": item["ink_bounds"],
            }
            for item in prepared
        ]

    # -- job control -------------------------------------------------------
    def start_job(
        self,
        pages: Sequence[Dict[str, Any]],
        allow_out_of_bounds: bool = False,
        auto_advance_pages: bool = False,
        job_id: str = "",
        auto_zero_xyz: bool = False,
    ) -> Dict[str, Any]:
        """Preflight every page, optionally zero XYZ at start, then stream."""

        with self._lock:
            self._ensure_connected_locked()
            if self._status in _ACTIVE_STATES:
                raise GrblStateError(
                    "已有发送作业在进行中，请等待完成、暂停后取消，或先急停"
                )

        prepared, estimated_total = self._prepare_pages(pages, allow_out_of_bounds)
        overall_lines = sum(len(item["lines"]) for item in prepared)

        if auto_zero_xyz:
            self.set_zero("XYZ")
            self._log("info", "发送前已自动将当前位置设为 XYZ 起始原点 (G92 X0 Y0 Z0)")

        with self._cond:
            self._ensure_connected_locked()
            if self._status in _ACTIVE_STATES:
                raise GrblStateError("已有发送作业在进行中")
            self._cancel.clear()
            self._paused = False
            self._waiting_paper = False
            self._waiting_message = None
            self._auto_advance = bool(auto_advance_pages)
            self._pages = prepared
            self._current_page_index = 0
            self._total_pages = len(prepared)
            self._current_page_label = prepared[0]["label"]
            self._current_line = 0
            self._total_lines = len(prepared[0]["lines"])
            self._done_lines = 0
            self._overall_total_lines = overall_lines
            self._progress_pct = 0.0
            self._current_command = ""
            self._last_error = None
            self._last_reply = []
            self._started_at = time.time()
            self._finished_at = None
            self._estimated_total_sec = estimated_total
            self._status = JobStatus.RUNNING
            self._generation += 1
            generation = self._generation
            self._current_job_id = str(job_id or prepared[0].get("job_id") or "")
            self._current_page_key = prepared[0].get("page_key", 1)
            self._current_sent_line = 0
            self._current_source_line = 0
            self._pen_is_down = False
            first_machine = prepared[0].get("effective_machine")
            live_machine = (
                first_machine if isinstance(first_machine, MachineProfile) else self.machine
            )
            self._live_page_xy = list(
                live_machine.machine_to_page(
                    float(self._position["x"]), float(self._position["y"])
                )
            )
            self._log(
                "info",
                f"开始发送 {len(prepared)} 页 / 共 {overall_lines} 行，"
                f"预计 {estimated_total:.1f}s，"
                f"自动换页={'是' if auto_advance_pages else '否'}",
            )
            self._job_thread = threading.Thread(
                target=self._run_job,
                args=(generation,),
                name="grbl-sender-job",
                daemon=True,
            )
            self._job_thread.start()
        return self.get_state()

    def _run_job(self, generation: int) -> None:
        def stale() -> bool:
            """True when a newer connect/start_job superseded this thread."""

            return generation != self._generation

        try:
            for page_index, page in enumerate(self._pages):
                with self._cond:
                    if self._cancel.is_set() or stale():
                        raise _JobCancelled()
                    self._current_page_index = page_index
                    self._current_page_label = page["label"]
                    self._current_page_key = page.get("page_key", page_index + 1)
                    if page.get("job_id"):
                        self._current_job_id = str(page["job_id"])
                    self._current_line = 0
                    self._current_sent_line = 0
                    self._current_source_line = 0
                    self._total_lines = len(page["lines"])
                    self._status = JobStatus.RUNNING
                    self._log(
                        "info",
                        f"第 {page_index + 1}/{len(self._pages)} 页 "
                        f"{page['label']}：{len(page['lines'])} 行",
                    )

                for offset, item in enumerate(page["lines"], start=1):
                    with self._cond:
                        while self._paused and not self._cancel.is_set():
                            if stale():
                                raise _JobCancelled()
                            self._status = JobStatus.PAUSED
                            self._cond.wait(0.2)
                        if self._cancel.is_set() or stale():
                            raise _JobCancelled()
                        if self._status == JobStatus.PAUSED:
                            self._status = JobStatus.RUNNING

                    sent_text = self._rewrite_speed_line(item.text)
                    with self._cond:
                        self._current_sent_line = offset
                        # ``item.line_no`` is the original .gcode line number,
                        # comments / blanks included.
                        self._current_source_line = int(item.line_no)
                    self._send_line(sent_text)
                    self._track_stream_line(sent_text)

                    with self._cond:
                        self._done_lines += 1
                        self._current_line = offset
                        self._current_command = sent_text
                        if self._overall_total_lines > 0:
                            self._progress_pct = round(
                                min(
                                    100.0,
                                    self._done_lines
                                    / self._overall_total_lines
                                    * 100.0,
                                ),
                                2,
                            )

                # Every page finishes parked: pen up, then home.
                self._safe_park()

                more_pages = page_index < len(self._pages) - 1
                if more_pages and not self._auto_advance:
                    with self._cond:
                        if self._cancel.is_set():
                            raise _JobCancelled()
                        self._waiting_paper = True
                        self._status = JobStatus.WAITING_PAPER
                        self._waiting_message = (
                            f"第 {page_index + 1} 页已写完并回零，"
                            f"请换好纸后继续写第 {page_index + 2} 页"
                        )
                        self._log("info", "等待换纸：" + self._waiting_message)
                        self._cond.notify_all()
                        while self._waiting_paper and not self._cancel.is_set():
                            self._cond.wait(0.2)
                        if self._cancel.is_set():
                            raise _JobCancelled()
                        self._waiting_paper = False
                        self._waiting_message = None
                        self._status = JobStatus.RUNNING
                        self._log(
                            "info",
                            f"已确认换纸，继续发送第 {page_index + 2} 页",
                        )
                elif more_pages:
                    self._log("info", "auto_advance_pages=True：已自动回零，直接写下一页")

            with self._cond:
                self._status = JobStatus.IDLE
                self._progress_pct = 100.0
                self._current_command = ""
                self._finished_at = time.time()
                self._waiting_message = None
                self._log("info", "全部页面发送完成，状态 IDLE")
        except _JobCancelled:
            if stale():
                return
            with self._cond:
                if self._status != JobStatus.ERROR:
                    self._status = JobStatus.STOPPED
                self._paused = False
                self._waiting_paper = False
                self._waiting_message = None
                self._current_command = ""
                self._finished_at = time.time()
                self._log("warn", "发送作业已停止（cancel / E-stop）")
        except (GrblCommandError, GrblConnectionError) as exc:
            if stale():
                return
            with self._cond:
                if self._cancel.is_set():
                    self._status = JobStatus.STOPPED
                else:
                    self._status = JobStatus.ERROR
                    self._last_error = str(exc)
                    self._log("error", f"作业中止：{exc}")
                self._paused = False
                self._waiting_paper = False
                self._waiting_message = None
                self._current_command = ""
                self._finished_at = time.time()
        except Exception as exc:  # pragma: no cover - unexpected
            if stale():
                return
            with self._cond:
                if self._cancel.is_set():
                    self._status = JobStatus.STOPPED
                else:
                    self._status = JobStatus.ERROR
                    self._last_error = f"{exc.__class__.__name__}: {exc}"
                    self._log("error", f"作业异常中止：{self._last_error}")
                self._paused = False
                self._waiting_paper = False
                self._waiting_message = None
                self._current_command = ""
                self._finished_at = time.time()
        finally:
            if not stale():
                with self._cond:
                    self._paused = False
                    self._waiting_paper = False
                    self._job_thread = None
                    self._cond.notify_all()

    def _safe_park(self) -> None:
        """Lift first, then rapid back to X0 Y0 (used between pages)."""

        self._send_line("G90")
        self._send_line(f"G0 Z{_fmt(self.machine.z_up)}")
        self._send_line(f"G0 X0.000 Y0.000 F{_fmt(self.machine.rapid_rate)}")
        with self._lock:
            self._position = {"x": 0.0, "y": 0.0, "z": float(self.machine.z_up)}
            self._pen_is_down = False
        self._log("info", "安全抬笔回零：G90 / G0 Z{z_up} / G0 X0 Y0")

    def pause(self) -> bool:
        """Send GRBL feed hold ``!`` immediately and suspend the queue."""

        with self._cond:
            self._ensure_connected_locked()
            if self._status != JobStatus.RUNNING:
                return False
            self._paused = True
            self._status = JobStatus.PAUSED
        try:
            self._write_realtime(RT_FEED_HOLD)
        except Exception:
            with self._cond:
                self._paused = False
                if self._status == JobStatus.PAUSED:
                    self._status = JobStatus.RUNNING
                self._cond.notify_all()
            raise
        with self._cond:
            self._log("warn", "已暂停：实时字节 ! (Feed Hold)")
            self._cond.notify_all()
        return True

    def resume(self) -> bool:
        """Send GRBL cycle start ``~`` and wake the suspended queue."""

        with self._cond:
            self._ensure_connected_locked()
            if self._status != JobStatus.PAUSED:
                return False
        self._write_realtime(RT_CYCLE_START)
        with self._cond:
            self._paused = False
            self._status = JobStatus.RUNNING
            self._log("info", "已继续：实时字节 ~ (Cycle Start)")
            self._cond.notify_all()
        return True

    def confirm_next_page(self) -> bool:
        """User pressed \"paper changed\": continue the queued next page."""

        with self._cond:
            if self._status != JobStatus.WAITING_PAPER:
                return False
            self._waiting_paper = False
            self._waiting_message = None
            self._status = JobStatus.RUNNING
            self._log("info", "用户确认换纸，继续下一页")
            self._cond.notify_all()
        return True

    def cancel_job(self) -> Dict[str, Any]:
        """Terminate the queue without a controller reset (feed hold + lift)."""

        with self._cond:
            self._ensure_connected_locked()
            active = self._status in _ACTIVE_STATES
            if not active:
                return self.get_state()
            waiting_paper = self._status == JobStatus.WAITING_PAPER
            thread = self._job_thread
            self._cancel.set()
            self._paused = False
            self._waiting_paper = False
            self._waiting_message = None
            self._cond.notify_all()

        if not waiting_paper:
            try:
                self._write_realtime(RT_FEED_HOLD)
            except Exception:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

        # Safe lift only: the bed position is already known.
        try:
            self._send_line("G90", check_cancel=False, raise_on_error=False)
            self._send_line(
                f"G0 Z{_fmt(self.machine.z_up)}",
                check_cancel=False,
                raise_on_error=False,
            )
        except Exception as exc:
            self._log("warn", f"取消后安全抬笔未完成：{exc}")

        with self._cond:
            self._status = JobStatus.STOPPED
            self._waiting_message = None
            self._current_command = ""
            self._finished_at = time.time()
            self._log("warn", "作业已取消，剩余页面不再发送，状态 STOPPED")
        return self.get_state()

    def estop(self) -> Dict[str, Any]:
        """Soft-reset GRBL, clear Alarm, then force a safe pen lift."""

        with self._cond:
            self._ensure_connected_locked()
            thread = self._job_thread
            self._cancel.set()
            self._paused = False
            self._waiting_paper = False
            self._waiting_message = None
            self._cond.notify_all()

        self._write_realtime(RT_SOFT_RESET)
        self._log("error", "急停：已写入实时字节 \\x18 (Soft Reset)")

        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

        # Give the controller a moment to finish its reset banner.
        time.sleep(0.05)

        for command in ("$X", "G90", f"G0 Z{_fmt(self.machine.z_up)}"):
            try:
                self._send_line(
                    command,
                    timeout=2.0,
                    check_cancel=False,
                    raise_on_error=False,
                )
            except Exception as exc:
                self._log("warn", f"急停恢复指令 {command} 失败：{exc}")

        with self._cond:
            self._status = JobStatus.STOPPED
            self._paused = False
            self._waiting_paper = False
            self._waiting_message = None
            self._job_thread = None
            self._current_command = ""
            self._finished_at = time.time()
            self._position["z"] = float(self.machine.z_up)
            self._log("warn", "急停完成：已 $X 解锁并安全抬笔，状态 STOPPED")
        return self.get_state()

    # -- state -------------------------------------------------------------
    def current_page_info(self) -> Optional[Dict[str, Any]]:
        """Return a light-weight descriptor of the page being / last sent."""

        with self._lock:
            if not self._pages:
                return None
            index = max(0, min(self._current_page_index, len(self._pages) - 1))
            page = self._pages[index]
            return {
                "page": page.get("page", index + 1),
                "page_key": page.get("page_key", page.get("page", index + 1)),
                "label": page.get("label", ""),
                "source": page.get("source", ""),
                "gcode_path": page.get("gcode_path"),
                "gcode_text": page.get("gcode_text"),
                "width_mm": page.get("width_mm"),
                "height_mm": page.get("height_mm"),
                "source_total_lines": page.get("source_total_lines", 0),
                "ink_bounds": dict(page.get("ink_bounds") or {}),
                "job_id": str(page.get("job_id") or self._current_job_id or ""),
            }

    def get_state(self) -> Dict[str, Any]:
        """Return the full JSON-serialisable controller snapshot."""

        with self._cond:
            now = time.time()
            elapsed = 0.0
            if self._started_at is not None:
                end = self._finished_at if self._finished_at is not None else now
                elapsed = max(0.0, end - self._started_at)

            done = min(self._done_lines, self._overall_total_lines)
            total = self._overall_total_lines
            if self._status == JobStatus.IDLE and total > 0 and done >= total:
                progress = 100.0
            elif total > 0:
                progress = round(min(100.0, done / total * 100.0), 2)
            else:
                progress = round(self._progress_pct, 2)

            if self._status in (JobStatus.IDLE, JobStatus.STOPPED, JobStatus.ERROR):
                eta = 0.0
            elif total > 0:
                if self.port == MOCK_PORT:
                    # The simulator runs far faster than real motion.  Use the
                    # observed mock throughput so the progress ETA is useful
                    # for demos instead of the physical-time estimate.
                    eta = (
                        max(0.0, elapsed * (total - done) / done)
                        if done > 0 and elapsed > 0
                        else 0.0
                    )
                else:
                    eta = max(
                        0.0,
                        self._estimated_total_sec * (1.0 - done / total),
                    )
            else:
                eta = 0.0 if self.port == MOCK_PORT else max(0.0, self._estimated_total_sec)

            logs = list(self._logs)[-80:]
            status = self._status.value
            connected = bool(
                self.transport is not None
                and getattr(self.transport, "is_open", True)
            )
            live_machine = self.machine
            if 0 <= self._current_page_index < len(self._pages):
                page_m = self._pages[self._current_page_index].get("effective_machine")
                if isinstance(page_m, MachineProfile):
                    live_machine = page_m
            live_x, live_y = live_machine.machine_to_page(
                float(self._position["x"]), float(self._position["y"])
            )
            source_total_lines = 0
            current_page_key: Any = self._current_page_key
            if 0 <= self._current_page_index < len(self._pages):
                page = self._pages[self._current_page_index]
                source_total_lines = int(page.get("source_total_lines", 0) or 0)
                if current_page_key is None:
                    current_page_key = page.get("page_key", page.get("page"))
            return {
                "connected": connected,
                "port": self.port,
                "baudrate": int(self.baudrate),
                "status": status,
                "current_page_index": int(self._current_page_index),
                "total_pages": int(self._total_pages),
                "current_page_label": self._current_page_label,
                "current_page_key": current_page_key,
                "current_job_id": str(self._current_job_id or ""),
                "current_line": int(self._current_line),
                "total_lines": int(self._total_lines),
                "current_sent_line": int(self._current_sent_line),
                "current_source_line": int(self._current_source_line),
                "source_total_lines": source_total_lines,
                "pen_is_down": bool(self._pen_is_down),
                "live_page_xy": [round(float(live_x), 4), round(float(live_y), 4)],
                "progress_pct": float(progress),
                "current_command": self._current_command,
                "elapsed_sec": round(elapsed, 3),
                "eta_sec": round(eta, 3),
                "last_error": self._last_error,
                "waiting_message": self._waiting_message,
                "machine_z_up": float(self.machine.z_up),
                "machine_z_down": float(self.machine.z_down),
                "logs": logs,
                # Convenience extras used by the web workbench / CLI.
                "overall_lines_done": int(done),
                "overall_total_lines": int(total),
                "auto_advance_pages": bool(self._auto_advance),
                "position": {
                    "x": round(float(self._position["x"]), 3),
                    "y": round(float(self._position["y"]), 3),
                    "z": round(float(self._position["z"]), 3),
                },
                "machine": self.machine.to_dict(),
                "axes": {
                    "flip_x": bool(self.machine.flip_x),
                    "flip_y": bool(self.machine.flip_y),
                    "swap_xy": bool(self.machine.swap_xy),
                    "page_origin": self.machine.page_origin,
                    "origin_reference": self.machine.origin_reference,
                    "label": self.machine.axis_status,
                },
                "last_reply": list(self._last_reply),
                "speed": self.get_speed(),
            }

    # -- context manager convenience --------------------------------------
    def __enter__(self) -> "GrblSender":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            self.disconnect()
        except Exception:
            pass


__all__ = [
    "FEED_OVERRIDE_BYTES",
    "FEED_OVERRIDE_LABELS",
    "GCodeLine",
    "GCodeOutOfBoundsError",
    "GrblAlarmError",
    "GrblCommandError",
    "GrblConnectionError",
    "GrblError",
    "GrblSender",
    "GrblStateError",
    "JobStatus",
    "MOCK_DESCRIPTION",
    "MOCK_PORT",
    "MockGrblTransport",
    "clean_gcode_text",
    "coerce_machine_profile",
    "list_serial_ports",
    "page_number_from_path",
    "recommended_port",
]
