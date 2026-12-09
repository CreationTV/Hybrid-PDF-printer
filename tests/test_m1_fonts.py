"""Milestone 1 acceptance tests: environment, migration inventory, fallback font.

Run from the project root with the isolated environment:
    .venv\\Scripts\\python.exe -m pytest -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INVENTORY_PATH = PROJECT_ROOT / "fonts_tfont" / "font_inventory.json"
FALLBACK_PATH = PROJECT_ROOT / "fonts_fallback" / "default_symbols.tfont"
TFONT_DIR = PROJECT_ROOT / "fonts_tfont"

SENTENCE = "工业机器人 J5 = -90° 示教器（DEADMAN）→ ①"

# Symbols that the fallback font must provide in addition to ASCII.
CHINESE_PUNCT = "，。、：；（）【】《》〈〉「」『』“”‘’！？…—–·～￥％＃＠＆＊＋－＝／＼｜＜＞"
MATH_SYMBOLS = "°±×÷≤≥≠≈∞∑∫√πμΩαβγδεθλσΔ→←↑↓①②③④⑤⑥⑦⑧⑨⑩•—–"
EXTRA_SYMBOLS = "℃℉№µ′″‰"
REQUIRED_CHARS = list(
    dict.fromkeys("".join(chr(cp) for cp in range(32, 127)) + CHINESE_PUNCT + MATH_SYMBOLS + EXTRA_SYMBOLS)
)


def _load_inventory() -> dict:
    assert INVENTORY_PATH.is_file(), f"missing {INVENTORY_PATH}"
    with INVENTORY_PATH.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    assert isinstance(data, dict)
    return data


def _drawable_strokes(reader, ch: str):
    """Return strokes (>=2 points each) for ch from a parsed TFontReader."""
    glyph = reader.get_glyph(ord(ch))
    if glyph is None:
        return []
    return [
        [(float(x), float(y)) for x, y in path.points]
        for path in glyph.paths
        if len(path.points) >= 2
    ]


def test_isolated_venv_and_core_imports():
    """All required libraries import, and Python is the project .venv."""
    assert Path(sys.executable).resolve() == (PROJECT_ROOT / ".venv" / "Scripts" / "python.exe").resolve()

    import cv2
    import fastapi
    import fitz
    import matplotlib
    import numpy
    import PIL
    import skimage
    import svgwrite
    import yaml

    import cncdraw
    from cncdraw.tfont import TFontReader, TFontWriter, gfont_to_tfont, ttf_to_tfont

    assert cv2.__version__
    assert fastapi.__version__
    assert fitz.__doc__
    assert matplotlib.__version__
    assert numpy.__version__
    assert PIL.__version__
    assert skimage.__version__
    assert svgwrite.__version__
    assert yaml.__version__
    assert cncdraw.__version__ == "1.0.0"
    assert callable(gfont_to_tfont) and callable(ttf_to_tfont)
    assert TFontReader and TFontWriter

    # The editable install must resolve to the vendored CNCDraw checkout.
    vendor = (PROJECT_ROOT / "vendor" / "CNCDraw").resolve()
    assert Path(cncdraw.__file__).resolve().is_relative_to(vendor)


def test_font_inventory_schema_and_migrated_count():
    """Inventory is valid, reports 379 inputs, and >100 real .tfont outputs."""
    data = _load_inventory()
    for key in ("total", "succeeded", "failed", "recommended_top10", "fonts", "failures"):
        assert key in data, f"inventory missing {key}"

    assert data["total"] == 379
    assert data["succeeded"] > 100
    assert data["failed"] == data["total"] - data["succeeded"]
    assert len(data["fonts"]) == data["succeeded"]
    assert len(data["failures"]) == data["failed"]
    assert len(data["recommended_top10"]) <= 10 and data["recommended_top10"]

    actual = list(TFONT_DIR.glob("*.tfont"))
    assert len(actual) >= data["succeeded"] > 100

    font_names = {entry["file"] for entry in data["fonts"]}
    for entry in data["fonts"]:
        target = TFONT_DIR / entry["file"]
        assert target.is_file(), f"inventory lists missing {target}"
        assert target.read_bytes()[:5] == b"TFONT"
        assert entry["glyph_count"] > 0
        assert entry["ascii_coverage"] <= 62
        assert entry["symbol_coverage"] <= entry.get("symbol_total", 30)

    for name in data["recommended_top10"]:
        assert isinstance(name, str) and name in font_names
        assert (TFONT_DIR / name).is_file()

    assert len(data.get("recommended_top10_details", [])) == len(data["recommended_top10"])


def test_default_symbols_tfont_loads_and_covers_required_chars():
    """Fallback font parses and covers ASCII + punctuation + engineering symbols."""
    from cncdraw.tfont import TFontReader

    assert FALLBACK_PATH.is_file(), f"missing {FALLBACK_PATH}"
    reader = TFontReader(str(FALLBACK_PATH))
    try:
        reader.parse()
        cps = set(reader.get_available_codepoints())
        assert len(cps) >= len(REQUIRED_CHARS)
        missing = [ch for ch in REQUIRED_CHARS if ord(ch) not in cps]
        assert not missing, f"fallback missing codepoints: {''.join(missing)!r}"

        # ASCII printable includes space, which is intentionally an empty glyph.
        for cp in range(32, 127):
            assert cp in cps
        assert all(chr(cp).isspace() or _drawable_strokes(reader, chr(cp)) for cp in range(33, 127))

        for ch in "①→°±×÷≤≥≠≈∞∑∫√πμΩΔ•—–":
            assert _drawable_strokes(reader, ch), f"no drawable stroke for {ch!r}"

        assert reader.units_per_em == 1000
    finally:
        reader.close()


def test_recommended_font_plus_fallback_covers_test_sentence():
    """Every non-whitespace char in the M1 sentence has a non-empty polyline."""
    from cncdraw.tfont import TFontReader

    data = _load_inventory()
    assert data["recommended_top10"], "no recommended handwriting font"
    top_name = data["recommended_top10"][0]
    primary_path = TFONT_DIR / top_name
    assert primary_path.is_file()
    assert FALLBACK_PATH.is_file()

    primary = TFontReader(str(primary_path))
    fallback = TFontReader(str(FALLBACK_PATH))
    try:
        primary.parse()
        fallback.parse()

        # Regardless of which font wins for these characters, the fallback
        # itself must be able to supply them.
        assert _drawable_strokes(fallback, "①")
        assert _drawable_strokes(fallback, "→")

        checked = []
        for ch in SENTENCE:
            if ch.isspace():
                continue
            strokes = _drawable_strokes(primary, ch)
            source = top_name
            if not strokes:
                strokes = _drawable_strokes(fallback, ch)
                source = FALLBACK_PATH.name
            assert strokes, f"no drawable stroke for {ch!r} (U+{ord(ch):04X})"
            assert all(len(stroke) >= 2 for stroke in strokes)
            assert all(
                isinstance(x, float) and isinstance(y, float)
                for stroke in strokes
                for x, y in stroke
            )
            checked.append((ch, source, len(strokes)))

        assert len(checked) == len([ch for ch in SENTENCE if not ch.isspace()])
    finally:
        primary.close()
        fallback.close()
