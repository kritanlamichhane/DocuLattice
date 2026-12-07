from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest
from typer.testing import CliRunner

from api.main import app
from api.pipeline import PipelineConfig, parse_page_range
import src.cli as cli_module
from src.serialization.schema import BlockSchema, DocumentSchema, PageSchema


class _DummyPipeline:
    def __init__(self) -> None:
        self.last_page_range: str | None = None
        self.last_figures_dir: Path | None = None

    def process_file(
        self,
        file_path: Path,
        original_filename: str,
        page_range: str | None = None,
        figures_dir: Path | None = None,
        include_previews: bool = False,
    ) -> DocumentSchema:
        self.last_page_range = page_range
        self.last_figures_dir = figures_dir
        if page_range is not None:
            parse_page_range(page_range, total_pages=3)
        return DocumentSchema(
            source_filename=original_filename,
            generated_at_utc="2026-01-01T00:00:00Z",
            total_pages=1,
            pages=[
                PageSchema(
                    page_num=1,
                    width_px=200,
                    height_px=100,
                    dpi=200,
                    blocks=[
                        BlockSchema(
                            block_id=0,
                            label="Title",
                            confidence=0.99,
                            bbox_px=(10, 10, 180, 40),
                            bbox_norm=(0.05, 0.1, 0.9, 0.4),
                            text="DocuLattice",
                            markdown="# DocuLattice",
                        )
                    ],
                    preview_data_url=(
                        "data:image/jpeg;base64,stub" if include_previews else None
                    ),
                )
            ],
            full_markdown="# DocuLattice",
        )

    def shutdown(self) -> None:
        pass


def test_parse_page_range_and_env_config(monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_page_range("1", 3) == [1]
    assert parse_page_range("1-2, 4", 5) == [1, 2, 4]

    for invalid in ("", "0", "4-2", "6", "1-9", "abc"):
        with pytest.raises(ValueError):
            parse_page_range(invalid, 5)

    monkeypatch.setenv("DOCULATTICE_DPI", "300")
    monkeypatch.setenv("DOCULATTICE_USE_NATIVE_PDF_TEXT", "false")
    cfg = PipelineConfig.from_env()
    assert cfg.dpi == 300
    assert cfg.use_native_pdf_text is False


def test_fastapi_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DOCULATTICE_API_KEY", raising=False)
    app.state.pipeline = None
    client = TestClient(app)
    assert client.get("/health").json() == {
        "status": "degraded",
        "pipeline_loaded": False,
        "auth_required": False,
    }

    dummy = _DummyPipeline()
    app.state.pipeline = dummy
    app.state.max_upload_bytes = 1024

    assert client.get("/health").json() == {
        "status": "healthy",
        "pipeline_loaded": True,
        "auth_required": False,
    }

    bad_ext = client.post("/api/v1/parse", files={"file": ("doc.txt", b"hello", "text/plain")})
    assert bad_ext.status_code == 415

    empty = client.post("/api/v1/parse", files={"file": ("doc.png", b"", "image/png")})
    assert empty.status_code == 400

    too_big = client.post(
        "/api/v1/parse", files={"file": ("doc.png", b"x" * 2048, "image/png")}
    )
    assert too_big.status_code == 413

    bad_pages = client.post(
        "/api/v1/parse?pages=99", files={"file": ("doc.png", b"pngbytes", "image/png")}
    )
    assert bad_pages.status_code == 400

    ok_json = client.post(
        "/api/v1/parse?pages=1-2", files={"file": ("doc.png", b"pngbytes", "image/png")}
    )
    assert ok_json.status_code == 200
    assert ok_json.json()["full_markdown"] == "# DocuLattice"
    assert dummy.last_page_range == "1-2"

    ok_md = client.post(
        "/api/v1/parse/markdown", files={"file": ("doc.png", b"pngbytes", "image/png")}
    )
    assert ok_md.status_code == 200
    assert ok_md.text == "# DocuLattice"

    ok_preview = client.post(
        "/api/v1/parse?include_previews=true",
        files={"file": ("doc.png", b"pngbytes", "image/png")},
    )
    assert ok_preview.status_code == 200
    assert ok_preview.json()["pages"][0]["preview_data_url"] == "data:image/jpeg;base64,stub"


def test_api_key_authentication(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCULATTICE_API_KEY", "clauseguard-secret")
    app.state.pipeline = _DummyPipeline()
    app.state.max_upload_bytes = 1024
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["auth_required"] is True

    # Missing or invalid key -> 401
    assert (
        client.post(
            "/api/v1/parse", files={"file": ("doc.png", b"pngbytes", "image/png")}
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/v1/parse/markdown",
            headers={"X-API-Key": "wrong-key"},
            files={"file": ("doc.png", b"pngbytes", "image/png")},
        ).status_code
        == 401
    )

    # Valid X-API-Key or Bearer token -> 200
    ok_x = client.post(
        "/api/v1/parse",
        headers={"X-API-Key": "clauseguard-secret"},
        files={"file": ("doc.png", b"pngbytes", "image/png")},
    )
    assert ok_x.status_code == 200

    ok_bearer = client.post(
        "/api/v1/parse/markdown",
        headers={"Authorization": "Bearer clauseguard-secret"},
        files={"file": ("doc.png", b"pngbytes", "image/png")},
    )
    assert ok_bearer.status_code == 200
    assert ok_bearer.text == "# DocuLattice"


def test_frontend_routes() -> None:
    client = TestClient(app)
    root = client.get("/")
    assert root.status_code == 200
    assert "DocuLattice" in root.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_cli_parse_and_eval_teds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    img_path = tmp_path / "sample.png"
    cv2.imwrite(str(img_path), np.zeros((100, 200, 3), dtype=np.uint8))

    dummy = _DummyPipeline()
    monkeypatch.setattr(cli_module, "_build_pipeline", lambda **kwargs: dummy)

    runner = CliRunner()
    out_dir = tmp_path / "out"
    res = runner.invoke(
        cli_module.app,
        ["parse", str(img_path), "--output-dir", str(out_dir), "--format", "all"],
    )
    assert res.exit_code == 0
    assert (out_dir / "sample.json").exists()
    assert (out_dir / "sample.md").read_text(encoding="utf-8") == "# DocuLattice"

    pred_file = tmp_path / "pred.html"
    gt_file = tmp_path / "gt.html"
    pred_file.write_text("<table><tr><td>A</td></tr></table>", encoding="utf-8")
    gt_file.write_text("<table><tr><td>A</td></tr></table>", encoding="utf-8")

    teds_res = runner.invoke(
        cli_module.app, ["eval-teds", str(pred_file), str(gt_file), "--structure-only"]
    )
    assert teds_res.exit_code == 0
    assert "1.000000" in teds_res.stdout
