#!/usr/bin/env python
"""Migrate KenjoyDraw ``.gfont`` files to CNCDraw ``.tfont`` trajectory fonts.

The source font directory is treated as strictly read-only.  Every conversion
is isolated in a worker/try-except block and writes a temporary ``.tfont`` next
to the final target; a file is published only after it parses successfully.

Usage (always with the project venv):
    .venv\\Scripts\\python.exe scripts\\migrate_gfonts.py
    .venv\\Scripts\\python.exe scripts\\migrate_gfonts.py --workers 4
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import inspect
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT.parent / "gcodeFonts"
DEFAULT_OUT = PROJECT_ROOT / "fonts_tfont"
DEFAULT_REPORT = DEFAULT_OUT / "font_inventory.json"

# Key symbols needed by engineering / experiment reports.
SYMBOLS = "°±→①②③•[]()+-=%~/:.,;，。、：；（）“”"
SYMBOL_SET = list(dict.fromkeys(SYMBOLS))
ASCII_SET = (
    [chr(cp) for cp in range(ord("a"), ord("z") + 1)]
    + [chr(cp) for cp in range(ord("A"), ord("Z") + 1)]
    + [chr(cp) for cp in range(ord("0"), ord("9") + 1)]
)

# Unicode CJK Unified Ideographs block.  This is the permitted proxy for the
# common-Chinese coverage metric (the task allows 0x4E00-0x9FFF).
CJK_START, CJK_END = 0x4E00, 0x9FFF


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def category_for(filename: str) -> str:
    lowered = filename.lower()
    if "kvenjoy" in lowered:
        return "kvenjoy"
    if "xiongzai" in lowered:
        return "xiongzai"
    return "other"


def _read_metrics(tfont_path: Path, source_path: Path) -> Dict[str, Any]:
    """Parse a generated .tfont and return its coverage metrics."""
    from cncdraw.tfont.format import TFontReader

    reader = TFontReader(str(tfont_path))
    try:
        metadata = reader.parse()
        codepoints = set(reader.get_available_codepoints())
        glyph_count = len(codepoints)
        if glyph_count == 0:
            raise ValueError("converted .tfont contains zero indexed glyphs")

        cjk_count = sum(1 for cp in codepoints if CJK_START <= cp <= CJK_END)
        ascii_count = sum(1 for ch in ASCII_SET if ord(ch) in codepoints)
        symbol_count = sum(1 for ch in SYMBOL_SET if ord(ch) in codepoints)

        return {
            "file": tfont_path.name,
            "name": reader.name,
            "category": category_for(source_path.name),
            "units_per_em": int(reader.units_per_em),
            "glyph_count": int(glyph_count),
            "cjk_common_count": int(cjk_count),
            "ascii_coverage": int(ascii_count),
            "ascii_total": len(ASCII_SET),
            "symbol_coverage": int(symbol_count),
            "symbol_total": len(SYMBOL_SET),
            "source_bytes": int(source_path.stat().st_size),
            "tfont_bytes": int(tfont_path.stat().st_size),
            "metadata_glyph_count": int(getattr(metadata, "glyph_count", 0) or 0),
        }
    finally:
        reader.close()


def _is_drawable(tfont_path: Path) -> bool:
    """Cheap sanity check that at least one glyph has a real stroke."""
    from cncdraw.tfont.format import TFontReader

    reader = TFontReader(str(tfont_path))
    try:
        reader.parse()
        for cp in reader.get_available_codepoints()[:500]:
            glyph = reader.get_glyph(cp)
            if glyph and any(len(path.points) >= 2 for path in glyph.paths):
                return True
        return False
    finally:
        reader.close()


def convert_one(source_str: str, out_dir_str: str) -> Dict[str, Any]:
    """Worker entry point: convert one file, validate it, and publish it.

    Always returns a JSON-serialisable status dict; the parent process never
    sees a conversion exception from this function.
    """
    source = Path(source_str)
    out_dir = Path(out_dir_str)
    final_path = out_dir / (source.stem + ".tfont")
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{source.stem}.", suffix=".tmp.tfont", dir=str(out_dir)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    started = time.perf_counter()
    try:
        from cncdraw.tfont.convert import gfont_to_tfont

        gfont_to_tfont(str(source), str(tmp_path))
        if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            raise ValueError("converter produced no output file")
        if not _is_drawable(tmp_path):
            raise ValueError("converted .tfont has no drawable stroke (>=2 points)")
        metrics = _read_metrics(tmp_path, source)
        os.replace(tmp_path, final_path)
        metrics["file"] = final_path.name
        metrics["status"] = "ok"
        metrics["elapsed_s"] = round(time.perf_counter() - started, 3)
        return metrics
    except BaseException as exc:  # noqa: BLE001 - one bad font must not stop batch
        return {
            "file": source.name,
            "category": category_for(source.name),
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc)[:2000] or repr(exc),
            "source_bytes": int(source.stat().st_size) if source.exists() else 0,
            "elapsed_s": round(time.perf_counter() - started, 3),
        }
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def _score(font: Dict[str, Any]) -> float:
    """Coverage-first score used to rank the migrated handwriting fonts."""
    cjk = min(font["cjk_common_count"] / 3500.0, 1.0)
    ascii_ratio = font["ascii_coverage"] / 62.0
    symbol_ratio = font["symbol_coverage"] / max(1, len(SYMBOL_SET))
    density = min(font["glyph_count"] / 7000.0, 1.0)
    return round(0.40 * cjk + 0.25 * ascii_ratio + 0.30 * symbol_ratio + 0.05 * density, 6)


def build_inventory(
    successes: List[Dict[str, Any]],
    failures: List[Dict[str, Any]],
    total: int,
    source_dir: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    fonts = sorted(successes, key=lambda item: item["file"])
    for font in fonts:
        font["score"] = _score(font)

    ranked = sorted(
        fonts,
        key=lambda item: (
            -item["score"],
            -item["symbol_coverage"],
            -item["cjk_common_count"],
            -item["ascii_coverage"],
            -item["glyph_count"],
            item["file"],
        ),
    )
    top_details = [
        {
            "rank": idx + 1,
            "file": font["file"],
            "category": font["category"],
            "score": font["score"],
            "glyph_count": font["glyph_count"],
            "cjk_common_count": font["cjk_common_count"],
            "ascii_coverage": font["ascii_coverage"],
            "ascii_total": font["ascii_total"],
            "symbol_coverage": font["symbol_coverage"],
            "symbol_total": font["symbol_total"],
        }
        for idx, font in enumerate(ranked[:10])
    ]

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_dir": str(source_dir),
        "output_dir": str(out_dir),
        "total": int(total),
        "succeeded": len(fonts),
        "failed": len(failures),
        "criteria": {
            "cjk_common_count": "codepoints in U+4E00..U+9FFF",
            "ascii_coverage": "out of 62 (a-z, A-Z, 0-9)",
            "symbol_coverage": "out of " + str(len(SYMBOL_SET)),
            "symbols": "".join(SYMBOL_SET),
        },
        "recommended_top10": [item["file"] for item in top_details],
        "recommended_top10_details": top_details,
        "fonts": fonts,
        "failures": sorted(failures, key=lambda item: item["file"]),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="parallel conversion workers (default: 4)",
    )
    parser.add_argument("--limit", type=int, default=None, help="debug: only first N files")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    _configure_stdout()
    args = parse_args(argv)
    source_dir = args.source.resolve()
    out_dir = args.out.resolve()
    report_path = args.report.resolve()

    if not source_dir.is_dir():
        print(f"ERROR: source directory not found: {source_dir}", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    files = sorted(source_dir.glob("*.gfont"))
    if args.limit is not None:
        files = files[: max(0, args.limit)]
    if not files:
        print(f"ERROR: no .gfont files in {source_dir}", file=sys.stderr)
        return 2

    try:
        from cncdraw.tfont.convert import gfont_to_tfont

        api_signature = str(inspect.signature(gfont_to_tfont))
    except Exception as exc:
        print(f"ERROR: cannot import CNCDraw conversion API: {exc}", file=sys.stderr)
        return 2

    workers = max(1, min(args.workers, len(files)))
    print(f"CNCDraw API: gfont_to_tfont{api_signature}")
    print(f"Source (read-only): {source_dir}")
    print(f"Output: {out_dir}")
    print(f"Files: {len(files)}  workers: {workers}", flush=True)

    successes: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    started = time.perf_counter()

    # ProcessPoolExecutor isolates crashes.  If the pool itself dies, fall back
    # to sequential conversion for any files that did not return a result.
    completed_names: set[str] = set()
    if workers > 1:
        futures: Dict[cf.Future, Path] = {}
        with cf.ProcessPoolExecutor(max_workers=workers) as pool:
            for path in files:
                future = pool.submit(convert_one, str(path), str(out_dir))
                futures[future] = path
            for index, future in enumerate(cf.as_completed(futures), 1):
                path = futures[future]
                try:
                    result = future.result()
                except BaseException as exc:  # pragma: no cover - pool level failure
                    result = {
                        "file": path.name,
                        "category": category_for(path.name),
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "error": f"worker/pool failure: {exc}"[:2000],
                        "source_bytes": int(path.stat().st_size),
                    }
                completed_names.add(path.name)
                if result.get("status") == "ok":
                    successes.append(result)
                    print(
                        f"[{index:03d}/{len(files):03d}] OK   {result['file']}  "
                        f"glyphs={result['glyph_count']} cjk={result['cjk_common_count']} "
                        f"ascii={result['ascii_coverage']}/62 sym={result['symbol_coverage']}",
                        flush=True,
                    )
                else:
                    failures.append(result)
                    print(
                        f"[{index:03d}/{len(files):03d}] FAIL {result['file']}  "
                        f"{result.get('error_type')}: {result.get('error')}",
                        flush=True,
                    )
    else:
        for index, path in enumerate(files, 1):
            result = convert_one(str(path), str(out_dir))
            completed_names.add(path.name)
            if result.get("status") == "ok":
                successes.append(result)
                print(
                    f"[{index:03d}/{len(files):03d}] OK   {result['file']}  "
                    f"glyphs={result['glyph_count']} cjk={result['cjk_common_count']} "
                    f"ascii={result['ascii_coverage']}/62 sym={result['symbol_coverage']}",
                    flush=True,
                )
            else:
                failures.append(result)
                print(
                    f"[{index:03d}/{len(files):03d}] FAIL {result['file']}  "
                    f"{result.get('error_type')}: {result.get('error')}",
                    flush=True,
                )

    # If the pool failed catastrophically before submitting/returning results,
    # retry the missing files sequentially so a single crash cannot lose data.
    missing = [path for path in files if path.name not in completed_names]
    for path in missing:
        result = convert_one(str(path), str(out_dir))
        if result.get("status") == "ok":
            successes.append(result)
        else:
            failures.append(result)

    inventory = build_inventory(successes, failures, len(files), source_dir, out_dir)
    tmp_report = report_path.with_name(report_path.name + ".tmp")
    tmp_report.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(tmp_report, report_path)

    elapsed = time.perf_counter() - started
    print("\n" + "=" * 72)
    print(
        f"MIGRATION COMPLETE: total={inventory['total']} "
        f"succeeded={inventory['succeeded']} failed={inventory['failed']} "
        f"elapsed={elapsed:.1f}s"
    )
    print(f"Inventory: {report_path}")
    print("Recommended top 10:")
    for item in inventory["recommended_top10_details"]:
        print(
            f"  {item['rank']:2d}. {item['file']}  score={item['score']:.3f} "
            f"glyphs={item['glyph_count']} cjk={item['cjk_common_count']} "
            f"ascii={item['ascii_coverage']}/62 sym={item['symbol_coverage']}/{item['symbol_total']}"
        )
    if failures:
        print(f"Failures ({len(failures)}):")
        for failure in inventory["failures"][:20]:
            print(f"  - {failure['file']}: {failure.get('error_type')}: {failure.get('error')}")
        if len(failures) > 20:
            print(f"  ... {len(failures) - 20} more in {report_path.name}")

    return 0 if inventory["succeeded"] > 0 else 1


if __name__ == "__main__":
    # Required for spawn-based multiprocessing on Windows.
    from multiprocessing import freeze_support

    freeze_support()
    raise SystemExit(main())
