"""Hybrid PDF -> monoline handwriting plotter package (Milestone 4)."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_VENDOR_CNCDRAW = _Path(__file__).resolve().parent.parent / "vendor" / "CNCDraw"
if _VENDOR_CNCDRAW.is_dir() and str(_VENDOR_CNCDRAW) not in _sys.path:
    _sys.path.insert(0, str(_VENDOR_CNCDRAW))

from .gcode_previewer import GCodePreviewer, GCodeSimulation, simulate_gcode
from .grbl_sender import GrblSender, JobStatus, list_serial_ports
from .models import (
    LayerBundle,
    MachineProfile,
    PageConversionResult,
    PipelineConfig,
    Polyline,
    load_machine_profile,
    load_pipeline_config,
)

__all__ = [
    "GCodePreviewer",
    "GCodeSimulation",
    "GrblSender",
    "JobStatus",
    "LayerBundle",
    "MachineProfile",
    "PageConversionResult",
    "PipelineConfig",
    "Polyline",
    "list_serial_ports",
    "load_machine_profile",
    "load_pipeline_config",
    "simulate_gcode",
]

__version__ = "4.0.0"
