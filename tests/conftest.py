"""Test bootstrap: make the project root importable and keep tests hermetic.

The repository's ``config/machine_profile.yaml`` is a **live user profile**:
the web app lets the operator save real machine choices there (inverted X,
swapped axes, faster feeds, chosen paper origin).  Test modules call
``load_machine_profile()`` at import time and some tests copy the file, so a
per-test fixture alone is too late.  This conftest therefore swaps in a
canonical identity profile *before any test module is imported*, keeps it for
the whole session, and restores the user's file afterwards (including after an
interrupted run, via ``.user_backup``).
"""

from __future__ import annotations

import atexit
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MACHINE_PROFILE_PATH = PROJECT_ROOT / "config" / "machine_profile.yaml"
PROFILE_BACKUP_PATH = PROJECT_ROOT / "config" / "machine_profile.yaml.user_backup"

# Deterministic identity-axis profile every test starts from.
CANONICAL_MACHINE_PROFILE = """name: GRBL-ZStep-A4
description: GRBL + Z-axis stepper pen lift, A4 bed
travel:
  bed_width_mm: 210.0
  bed_height_mm: 297.0
  safe_margin_mm: 0.0
z_axis:
  z_up: 0.0
  z_down: 2.0
  z_speed: 5000.0
motion:
  feed_rate: 3000.0
  rapid_rate: 6000.0
  dwell_down_sec: 0.06
  dwell_up_sec: 0.02
coordinate:
  page_origin: top_left
  flip_x: false
  flip_y: false
  swap_xy: false
  offset_x_mm: 0.0
  offset_y_mm: 0.0
limits:
  strict: false
gcode:
  decimal_places: 3
  include_dwell: true
  include_header_comments: true
  park_at_origin: true
"""


def _restore_user_profile() -> None:
    """Put the operator's real profile back (idempotent)."""

    if PROFILE_BACKUP_PATH.is_file():
        MACHINE_PROFILE_PATH.write_text(
            PROFILE_BACKUP_PATH.read_text(encoding="utf-8"), encoding="utf-8"
        )
        PROFILE_BACKUP_PATH.unlink(missing_ok=True)


# Recover from a previous run that was killed before pytest_sessionfinish.
_restore_user_profile()

if MACHINE_PROFILE_PATH.is_file():
    _original_profile = MACHINE_PROFILE_PATH.read_text(encoding="utf-8")
    if _original_profile != CANONICAL_MACHINE_PROFILE:
        PROFILE_BACKUP_PATH.write_text(_original_profile, encoding="utf-8")
    MACHINE_PROFILE_PATH.write_text(CANONICAL_MACHINE_PROFILE, encoding="utf-8")
else:  # pragma: no cover - repository always ships a profile
    MACHINE_PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    MACHINE_PROFILE_PATH.write_text(CANONICAL_MACHINE_PROFILE, encoding="utf-8")

atexit.register(_restore_user_profile)


def pytest_sessionfinish(session, exitstatus) -> None:  # noqa: ANN001
    """Restore the user's live profile no matter how the session ended."""

    _restore_user_profile()


@pytest.fixture(autouse=True)
def _canonical_machine_profile():
    """Reset the canonical profile before each test in case a test wrote it."""

    MACHINE_PROFILE_PATH.write_text(CANONICAL_MACHINE_PROFILE, encoding="utf-8")
    yield
    # The session finalizer restores the user's real file; leaving the
    # canonical content here keeps subsequent import-time loads deterministic.
