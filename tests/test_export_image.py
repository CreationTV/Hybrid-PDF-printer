"""Tests for direct PNG/JPG image rendering & export without plotter connection."""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.web_app import app


def test_export_image_png_and_jpg_single_and_zip():
    with TestClient(app) as client:
        resp = client.post(
            "/api/convert",
            data={"sample": "true", "pages": "1,2", "font": ""},
        )
        assert resp.status_code == 200, resp.text
        job_id = resp.json()["job"]

        # 1. PNG export
        png_resp = client.get(
            f"/api/job/{job_id}/export_image",
            params={"page": 1, "format": "png", "view": "paper"},
        )
        assert png_resp.status_code == 200, png_resp.text
        assert png_resp.headers["content-type"].startswith("image/png")
        assert "attachment;" in png_resp.headers.get("content-disposition", "")
        assert png_resp.content.startswith(b"\x89PNG\r\n\x1a\n")
        with Image.open(io.BytesIO(png_resp.content)) as im:
            assert im.width > 200 and im.height > 200

        # 2. JPG export (with white RGB background)
        jpg_resp = client.get(
            f"/api/job/{job_id}/export_image",
            params={"page": 1, "format": "jpg", "view": "paper", "quality": 92},
        )
        assert jpg_resp.status_code == 200, jpg_resp.text
        assert jpg_resp.headers["content-type"].startswith("image/jpeg")
        assert jpg_resp.content.startswith(b"\xff\xd8\xff")
        with Image.open(io.BytesIO(jpg_resp.content)) as im:
            assert im.mode == "RGB"
            assert im.width > 200 and im.height > 200

        # 3. Multi-page ZIP export (JPG)
        zip_resp = client.get(
            f"/api/job/{job_id}/export_images_zip",
            params={"format": "jpg", "view": "paper"},
        )
        assert zip_resp.status_code == 200, zip_resp.text
        assert zip_resp.headers["content-type"].startswith("application/zip")
        with zipfile.ZipFile(io.BytesIO(zip_resp.content), "r") as zf:
            names = sorted(zf.namelist())
            assert names == ["page_01_paper.jpg", "page_02_paper.jpg"]
            for name in names:
                data = zf.read(name)
                assert data.startswith(b"\xff\xd8\xff")

        # 4. Validation errors
        bad_fmt = client.get(
            f"/api/job/{job_id}/export_image",
            params={"page": 1, "format": "bmp"},
        )
        assert bad_fmt.status_code == 400
        bad_view = client.get(
            f"/api/job/{job_id}/export_image",
            params={"page": 1, "format": "png", "view": "unknown"},
        )
        assert bad_view.status_code == 400
        missing = client.get("/api/job/no_such_job/export_image")
        assert missing.status_code == 404


def test_frontend_has_render_image_button_and_export_links():
    with TestClient(app) as client:
        html = client.get("/").text
        assert 'id="tbRenderImage"' in html
        assert "仅出图 PNG/JPG" in html
        assert "/export_image?page=" in html
        assert "/export_images_zip?format=jpg" in html
        assert "/export_images_zip?format=png" in html
