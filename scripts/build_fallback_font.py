#!/usr/bin/env python
"""Build the default single-line symbol fallback font from Microsoft YaHei.

CNCDraw's ``ttf_to_tfont`` accepts a TTF/OTF but not a collection index, so the
first face of ``C:\\Windows\\Fonts\\msyh.ttc`` is materialised (fontNumber=0)
inside the project output directory and then converted with
``mode="centerline"``.  A few dot-like punctuation glyphs can collapse to a
single skeleton pixel and be dropped by CNCDraw; those rare cases get a tiny
two-point pen mark derived from the glyph's real bounding box.

Output:
    fonts_fallback/default_symbols.tfont
    fonts_fallback/default_symbols_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MSYH = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "msyh.ttc"
DEFAULT_OUT = PROJECT_ROOT / "fonts_fallback" / "default_symbols.tfont"
DEFAULT_REPORT = PROJECT_ROOT / "fonts_fallback" / "default_symbols_report.json"

ASCII_PRINTABLE = "".join(chr(cp) for cp in range(32, 127))
CHINESE_PUNCT = "，。、：；（）【】《》〈〉「」『』“”‘’！？…—–·～￥％＃＠＆＊＋－＝／＼｜＜＞"
MATH_SYMBOLS = "°±×÷≤≥≠≈∞∑∫√πμΩαβγδεθλσΔ→←↑↓①②③④⑤⑥⑦⑧⑨⑩•—–"
# A few extra engineering/report glyphs that YaHei also supplies.  They are a
# bonus, not part of the hard acceptance set.
EXTRA_SYMBOLS = "℃℉№µ′″‰"

REQUIRED = list(dict.fromkeys(ASCII_PRINTABLE + CHINESE_PUNCT + MATH_SYMBOLS + EXTRA_SYMBOLS))
VISIBLE_REQUIRED = [ch for ch in REQUIRED if ch != " "]
REQUIRED_SET = {ord(ch) for ch in REQUIRED}
VISIBLE_REQUIRED_SET = {ord(ch) for ch in VISIBLE_REQUIRED}

ALTERNATE_FONTS = [
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "segoeui.ttf",
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "seguisym.ttf",
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arial.ttf",
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "Deng.ttf",
]


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _has_drawable_stroke(glyph) -> bool:
    """Accept either TFontGlyph (``strokes``) or the shared Glyph (``paths``)."""
    if not glyph:
        return False
    strokes = getattr(glyph, "strokes", None)
    if strokes is not None:
        return any(len(stroke) >= 2 for stroke in strokes)
    paths = getattr(glyph, "paths", None) or []
    return any(len(path.points) >= 2 for path in paths)


def _materialize_font(source: Path, dest_dir: Path) -> Path:
    """Return a TTF path CNCDraw can open.

    For a .ttc we write face 0 to a temporary .ttf in the project output dir.
    Existing .ttf/.otf files are used in place (read-only).
    """
    if source.suffix.lower() not in {".ttc", ".otc"}:
        return source
    from fontTools.ttLib import TTFont

    dest = dest_dir / "msyh_face0.ttf"
    font = TTFont(str(source), fontNumber=0)
    try:
        font.save(str(dest))
    finally:
        font.close()
    return dest


def _convert_centerline(
    source_ttf: Path,
    out_path: Path,
    chars: Iterable[str],
    font_label: str,
    raster: int,
) -> None:
    from cncdraw.tfont.ttf import ttf_to_tfont

    ttf_to_tfont(
        str(source_ttf),
        str(out_path),
        chars="".join(dict.fromkeys(chars)),
        units_per_em=1000,
        mode="centerline",
        name=font_label,
        centerline_raster=raster,
    )


def _read_tfont(path: Path) -> Tuple[Any, Dict[int, Any], int, str]:
    """Return (reader, glyphs, units_per_em, name).  Caller must close reader."""
    from cncdraw.tfont.format import TFontReader

    reader = TFontReader(str(path))
    reader.parse()
    glyphs: Dict[int, Any] = {}
    for cp in reader.get_available_codepoints():
        glyphs[cp] = reader.get_tfont_glyph(cp)
    return reader, glyphs, int(reader.units_per_em), reader.name


def _glyph_bounds(source_font_path: Path, cp: int) -> Optional[Tuple[float, float, float, float, int, int]]:
    """Bounding box in font units and (upm, advance) for one codepoint."""
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.ttLib import TTFont

    font = TTFont(str(source_font_path), fontNumber=0)
    try:
        cmap = font.getBestCmap()
        gname = cmap.get(cp)
        if not gname:
            return None
        glyph_set = font.getGlyphSet()
        pen = BoundsPen(glyph_set)
        glyph_set[gname].draw(pen)
        if pen.bounds is None:
            return None
        upm = int(font["head"].unitsPerEm)
        advance = int(font["hmtx"].metrics.get(gname, (upm // 2, 0))[0])
        x0, y0, x1, y1 = (float(v) for v in pen.bounds)
        return x0, y0, x1, y1, upm, advance
    finally:
        font.close()


def _synthetic_mark(
    ch: str,
    source_font_path: Path,
    units_per_em: int = 1000,
) -> Tuple[List[List[Tuple[int, int]]], int]:
    """Create a visible two-point pen mark inside a glyph's real bbox.

    This is deliberately a last resort for a dot/quote whose medial axis is a
    single pixel.  Keeping the mark inside the glyph's bbox means punctuation
    still sits in the right place on the baseline.
    """
    cp = ord(ch)
    bounds = _glyph_bounds(source_font_path, cp)
    if bounds is None:
        # Generic small mark above the baseline.
        return [[(280, -80), (420, -80)]], int(units_per_em * 0.5)

    x0, y0, x1, y1, upm, advance = bounds
    scale = units_per_em / float(upm)
    w = max(1.0, x1 - x0)
    h = max(1.0, y1 - y0)
    xm = (x0 + x1) / 2.0
    ym = (y0 + y1) / 2.0

    def tx(x: float) -> int:
        return max(-32768, min(32767, int(round(x * scale))))

    def ty(y: float) -> int:  # font coordinates are y-up; tfont is y-down
        return max(-32768, min(32767, int(round(-y * scale))))

    min_len = max(24.0, 0.045 * upm)

    def hmark(cx: float, cy: float, half: float) -> List[Tuple[int, int]]:
        return [(tx(cx - half), ty(cy)), (tx(cx + half), ty(cy))]

    # Filled punctuation has no medial axis left after thinning.  Represent it
    # with the minimal readable pen strokes instead of a generic dash.
    if ch in (":", "："):
        return [
            hmark(xm, y0 + 0.72 * h, min_len * 0.65),
            hmark(xm, y0 + 0.28 * h, min_len * 0.65),
        ], int(round(advance * scale))
    if ch == "…":
        return [
            hmark(x0 + 0.18 * w, ym, min_len * 0.55),
            hmark(x0 + 0.50 * w, ym, min_len * 0.55),
            hmark(x0 + 0.82 * w, ym, min_len * 0.55),
        ], int(round(advance * scale))
    if ch == "•":
        radius = max(min_len * 0.75, 0.38 * min(w, h))
        ring = []
        import math

        for index in range(12):
            angle = 2.0 * math.pi * index / 12.0
            ring.append(
                (
                    tx(xm + radius * math.cos(angle)),
                    ty(ym + radius * math.sin(angle)),
                )
            )
        ring.append(ring[0])
        return [ring], int(round(advance * scale))

    if w >= h:
        half = max(min_len / 2.0, w * 0.22)
        p0 = (tx(xm - half), ty(ym))
        p1 = (tx(xm + half), ty(ym))
    else:
        half = max(min_len / 2.0, h * 0.22)
        p0 = (tx(xm), ty(ym - half))
        p1 = (tx(xm), ty(ym + half))

    if p0 == p1:
        p1 = (p0[0] + 24, p0[1] + 24)
    return [[p0, p1]], int(round(advance * scale))


def _write_final(
    sources: List[Tuple[Path, Dict[int, Any], int, str]],
    synthetic: Dict[int, Tuple[List[List[Tuple[int, int]]], int]],
    out_path: Path,
    source_description: str,
) -> None:
    from cncdraw.tfont.format import TFontWriter

    writer = TFontWriter(name="Default Symbols (YaHei centerline)", units_per_em=1000, y_down=True)
    stat = {"from_centerline": 0, "synthetic_mark": 0, "empty_space": 0}
    for ch in REQUIRED:
        cp = ord(ch)
        chosen = None
        for _path, glyphs, _upm, _name in sources:
            glyph = glyphs.get(cp)
            if glyph is not None and any(len(stroke) >= 2 for stroke in glyph.strokes):
                chosen = glyph
                break

        if ch == " ":
            # A space legitimately has no ink; keep its codepoint indexed so
            # ASCII printable coverage is complete.
            writer.add_strokes(cp, [], advance=500)
            stat["empty_space"] += 1
        elif chosen is not None:
            writer.add_strokes(cp, chosen.strokes, advance=chosen.advance)
            stat["from_centerline"] += 1
        else:
            strokes, advance = synthetic.get(cp, ([[(300, -80), (400, -80)]], 500))
            writer.add_strokes(cp, strokes, advance=advance)
            stat["synthetic_mark"] += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".default_symbols.", suffix=".tmp.tfont", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        writer.write(str(tmp_path))
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    print(f"Wrote {out_path} ({stat}) from {source_description}")


def build(msyh: Path, out_path: Path, report_path: Path, raster: int = 260) -> Dict[str, Any]:
    if not msyh.is_file():
        raise FileNotFoundError(f"Microsoft YaHei font not found: {msyh}")

    from cncdraw.tfont.format import TFontReader

    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Primary font: {msyh}")
    print(f"Required glyphs: {len(REQUIRED)} ({len(VISIBLE_REQUIRED)} drawable + space)")
    print(f"Centerline raster: {raster}px", flush=True)

    with tempfile.TemporaryDirectory(prefix="fallback_build_", dir=str(out_path.parent)) as td:
        work = Path(td)
        materialized = _materialize_font(msyh, work)
        if materialized != msyh:
            print(f"TTC face 0 extracted to: {materialized} ({materialized.stat().st_size} bytes)")

        primary_tfont = work / "primary_centerline.tfont"
        print("Running CNCDraw ttf_to_tfont(mode='centerline') for primary font...", flush=True)
        _convert_centerline(materialized, primary_tfont, VISIBLE_REQUIRED, "Default Symbols", raster)

        reader, primary_glyphs, _upm, _name = _read_tfont(primary_tfont)
        reader.close()
        present = {
            cp
            for cp in VISIBLE_REQUIRED_SET
            if _has_drawable_stroke(primary_glyphs.get(cp))
        }
        missing = sorted(VISIBLE_REQUIRED_SET - present)
        print(
            f"Primary centerline drawable: {len(present)}/{len(VISIBLE_REQUIRED)}; "
            f"gaps={len(missing)}: {''.join(chr(cp) for cp in missing)!r}",
            flush=True,
        )

        sources: List[Tuple[Path, Dict[int, Any], int, str]] = [
            (materialized, primary_glyphs, 1000, "Microsoft YaHei face 0")
        ]
        used_alternates: List[str] = []

        # Try system sans/symbol fonts for any gaps.  All are read-only.
        remaining = set(missing)
        for alt in ALTERNATE_FONTS:
            if not remaining or not alt.is_file():
                continue
            try:
                alt_tfont = work / f"alt_{alt.stem}.tfont"
                print(f"Trying alternate font for {len(remaining)} gaps: {alt}", flush=True)
                _convert_centerline(
                    alt, alt_tfont, [chr(cp) for cp in sorted(remaining)], f"Fallback {alt.stem}", raster
                )
                alt_reader, alt_glyphs, _alt_upm, _alt_name = _read_tfont(alt_tfont)
                alt_reader.close()
                found = {
                    cp
                    for cp in remaining
                    if _has_drawable_stroke(alt_glyphs.get(cp))
                }
                if found:
                    sources.append((alt, alt_glyphs, 1000, alt.name))
                    used_alternates.append(str(alt))
                remaining -= found
                print(f"  {alt.name}: filled {len(found)}, remaining {len(remaining)}", flush=True)
            except Exception as exc:  # alternate is optional; primary still works
                print(f"  alternate failed: {type(exc).__name__}: {exc}", flush=True)

        synthetic_chars = sorted(chr(cp) for cp in remaining)
        synthetic: Dict[int, Tuple[List[List[Tuple[int, int]]], int]] = {}
        for ch in synthetic_chars:
            synthetic[ord(ch)] = _synthetic_mark(ch, materialized)
        if synthetic_chars:
            print(f"Synthetic marks for: {''.join(synthetic_chars)!r}", flush=True)

        _write_final(sources, synthetic, out_path, f"{msyh.name} face 0 / centerline")

    # ---- verify final output ----
    reader = TFontReader(str(out_path))
    reader.parse()
    try:
        final_cps = set(reader.get_available_codepoints())
        missing_required = sorted(REQUIRED_SET - final_cps)
        no_stroke = []
        for ch in VISIBLE_REQUIRED:
            glyph = reader.get_glyph(ord(ch))
            if not _has_drawable_stroke(glyph):
                no_stroke.append(ch)
        if missing_required:
            raise RuntimeError(
                "final .tfont is missing required codepoints: "
                + ", ".join(f"U+{cp:04X}({chr(cp)!r})" for cp in missing_required)
            )
        if no_stroke:
            raise RuntimeError(f"final .tfont has no drawable stroke for: {''.join(no_stroke)!r}")
        final_glyph_count = len(final_cps)
        final_units = int(reader.units_per_em)
        final_name = reader.name
    finally:
        reader.close()

    ascii_present = sum(1 for ch in ASCII_PRINTABLE if ord(ch) in final_cps)
    punct_present = sum(1 for ch in dict.fromkeys(CHINESE_PUNCT) if ord(ch) in final_cps)
    math_present = sum(1 for ch in dict.fromkeys(MATH_SYMBOLS) if ord(ch) in final_cps)
    extra_present = sum(1 for ch in dict.fromkeys(EXTRA_SYMBOLS) if ord(ch) in final_cps)
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "output": out_path.name,
        "font_name": final_name,
        "units_per_em": final_units,
        "backend": "CNCDraw ttf_to_tfont(mode='centerline')",
        "source_font": str(msyh),
        "source_face_index": 0,
        "centerline_raster_px": raster,
        "required_codepoints": len(REQUIRED),
        "drawable_codepoints": len(VISIBLE_REQUIRED),
        "glyph_count": final_glyph_count,
        "ascii_printable_coverage": f"{ascii_present}/95",
        "chinese_punctuation_coverage": f"{punct_present}/{len(dict.fromkeys(CHINESE_PUNCT))}",
        "math_symbol_coverage": f"{math_present}/{len(dict.fromkeys(MATH_SYMBOLS))}",
        "extra_symbol_coverage": f"{extra_present}/{len(dict.fromkeys(EXTRA_SYMBOLS))}",
        "synthetic_chars": synthetic_chars,
        "alternate_sources_used": used_alternates,
        "all_required_present": True,
        "all_visible_drawable": True,
    }
    tmp_report = report_path.with_name(report_path.name + ".tmp")
    tmp_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_report, report_path)

    print("\n" + "=" * 72)
    print(
        f"FALLBACK FONT COMPLETE: glyphs={final_glyph_count} "
        f"ASCII={ascii_present}/95 punctuation={punct_present}/{len(dict.fromkeys(CHINESE_PUNCT))} "
        f"math={math_present}/{len(dict.fromkeys(MATH_SYMBOLS))} extra={extra_present}/{len(dict.fromkeys(EXTRA_SYMBOLS))}"
    )
    print(f"Drawable glyphs: {len(VISIBLE_REQUIRED)}/{len(VISIBLE_REQUIRED)}")
    print(f"Report: {report_path}")
    return report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--msyh", type=Path, default=DEFAULT_MSYH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--raster", type=int, default=260)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    _configure_stdout()
    args = parse_args(argv)
    try:
        build(args.msyh, args.out.resolve(), args.report.resolve(), raster=max(80, args.raster))
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
