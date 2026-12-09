"""Acceptance script: 4 page origins under the user's real machine axes.

For ``samples/demo_mixed_report.pdf`` page 1 this script generates one
diagnostic tool-path PNG per paper origin with the real machine parameters
``flip_x=True, flip_y=False, swap_xy=True``::

    output/verify_origins/toolpath_top_left.png
    output/verify_origins/toolpath_top_right.png
    output/verify_origins/toolpath_bottom_left.png
    output/verify_origins/toolpath_bottom_right.png

Each PNG gets a red ``ORIGIN (0,0)`` crosshair in the corner that GRBL calls
work-zero.  The script also writes ``summary.json`` with the exact
``machine_to_page(0,0)`` result, the first ``G0`` target and the simulated
first pen-down page point for every origin.

Run with::

    .venv\\Scripts\\python.exe scripts\\verify_origin_toolpaths.py
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gcode_generator import GCodeGenerator
from src.gcode_previewer import GCodePreviewer, simulate_gcode
from src.models import (
    PAGE_ORIGINS,
    LayerBundle,
    MachineProfile,
    load_machine_profile,
    load_pipeline_config,
)
from src.pdf_pipeline import convert_pdf

SAMPLE_PDF = PROJECT_ROOT / "samples" / "demo_mixed_report.pdf"
OUTPUT_DIR = PROJECT_ROOT / "output" / "verify_origins"
WORK_DIR = OUTPUT_DIR / "work"
G0_RE = re.compile(r"^G0 X(-?\d+(?:\.\d+)?) Y(-?\d+(?:\.\d+)?)")


def _first_g0(gcode_path: Path) -> List[float]:
    for line in gcode_path.read_text(encoding="utf-8").splitlines():
        match = G0_RE.match(line)
        if match:
            return [float(match.group(1)), float(match.group(2))]
    raise RuntimeError(f"no G0 X/Y found in {gcode_path}")


def main() -> int:
    if not SAMPLE_PDF.is_file():
        raise SystemExit(f"sample PDF missing: {SAMPLE_PDF}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if WORK_DIR.exists():
        resolved = WORK_DIR.resolve()
        if OUTPUT_DIR.resolve() not in resolved.parents:
            raise SystemExit(f"refusing to delete unexpected path: {resolved}")
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    # The user's real machine: X motor inverted and the final machine axes
    # swapped.  ``page_origin`` is varied below; flips never move the corner.
    base = load_machine_profile()
    user_machine = replace(
        base,
        flip_x=True,
        flip_y=False,
        swap_xy=True,
        page_origin="top_left",
        offset_x_mm=0.0,
        offset_y_mm=0.0,
    )
    config = load_pipeline_config()

    print("Converting sample PDF page 1 (one-time, page-space geometry)...")
    results = convert_pdf(
        SAMPLE_PDF,
        WORK_DIR,
        config,
        user_machine,
        pages=[1],
    )
    result = results[0]
    layers: LayerBundle = result.layers
    width_mm = float(result.width_mm)
    height_mm = float(result.height_mm)
    print(
        f"  page 1: {width_mm:.1f} x {height_mm:.1f} mm, "
        f"layers={layers.counts()}"
    )

    rows: List[Dict[str, Any]] = []
    for origin in PAGE_ORIGINS:
        machine: MachineProfile = replace(user_machine, page_origin=origin)
        # A fresh previewer per origin: it reverse-parses the .gcode with the
        # *same* MachineProfile that generated it.
        previewer = GCodePreviewer(machine)
        stem = f"verify_{origin}"
        gcode_path = WORK_DIR / f"{stem}.gcode"
        stats = GCodeGenerator(machine).generate(
            layers,
            gcode_path,
            source_pdf=SAMPLE_PDF.name,
            page_number=1,
        )
        sim, paths = previewer.preview_file(
            gcode_path,
            WORK_DIR,
            stem=stem,
            pdf_path=SAMPLE_PDF,
            pdf_page=1,
            page_width_mm=width_mm,
            page_height_mm=height_mm,
            write_overlay=False,
            write_html=False,
            write_stats=False,
        )
        target = OUTPUT_DIR / f"toolpath_{origin}.png"
        shutil.copyfile(paths["toolpath"], target)

        first_pen = sim.pen_segments()[0] if sim.pen_segments() else None
        row = {
            "page_origin": origin,
            "machine": {
                "flip_x": True,
                "flip_y": False,
                "swap_xy": True,
            },
            "machine_to_page_0_0": [
                round(machine.machine_to_page(0.0, 0.0)[0], 4),
                round(machine.machine_to_page(0.0, 0.0)[1], 4),
            ],
            "first_g0_machine_xy": _first_g0(gcode_path),
            "first_pen_page_xy": (
                [round(first_pen.start_xy[0], 4), round(first_pen.start_xy[1], 4)]
                if first_pen
                else None
            ),
            "gcode_out_of_bounds": bool(stats["out_of_bounds"]),
            "sim_out_of_bounds": bool(sim.metrics["out_of_bounds"]),
            "soft_limits": stats["soft_limits"],
            "toolpath_png": str(target.relative_to(PROJECT_ROOT)),
        }
        rows.append(row)
        print(
            f"  {origin:<13} machine->page(0,0)={row['machine_to_page_0_0']}  "
            f"first_G0={row['first_g0_machine_xy']}  "
            f"OOB={row['gcode_out_of_bounds']}"
        )

    summary_path = OUTPUT_DIR / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "sample_pdf": str(SAMPLE_PDF.relative_to(PROJECT_ROOT)),
                "page": 1,
                "width_mm": width_mm,
                "height_mm": height_mm,
                "flip_x": True,
                "flip_y": False,
                "swap_xy": True,
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {len(rows)} tool-path PNGs to {OUTPUT_DIR}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
