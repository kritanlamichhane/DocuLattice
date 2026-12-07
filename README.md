# DocuLattice

> **Spatial Layout Parsing and Hierarchical Table Structure Reconstruction from Unstructured Document Images & PDFs**
>
> Read the mathematical and algorithmic specification in [ARCHITECTURE.md](./ARCHITECTURE.md).

## Features

* **Stage 0 — Ingestion & Native PDF Word Extraction (`src/layout/pdf_loader.py`):** Renders PDFs via PyMuPDF (`pymupdf`) at configurable DPI and extracts scaled embedded word boxes (`NativeWord`) for born-digital PDFs alongside raster image loading (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tiff`, `.webp`).
* **Stage 1 — Layout Detection (`src/layout/detector.py`):** Batched YOLO11 document layout localization (`Armaggheddon/yolo11-document-layout`) with automatic CUDA FP16 support and `[0, 1]^2` normalized coordinates (`norm_bbox`), plus visual overlay utilities (`src/layout/visualizer.py`).
* **Stage 2 — Reading Order Reconstruction (`src/reading_order/xy_cut.py`):** DPI-aware recursive XY-Cut sorting that isolates `Page-header` and `Page-footer` blocks and orders multi-column layouts.
* **Stage 3 — Content Routing & Table Reconstruction (`src/tables/`):** Uses native PDF words when available with automatic PaddleOCR fallback for scanned pages/blocks, crops and exports `Picture` regions, and reconstructs HTML `<table>` DOM trees (`<thead>`, `<tbody>`, `rowspan`, `colspan`) via `microsoft/table-transformer-structure-recognition` with 1D NMS row/column deduplication.
* **Stage 4 — Serialization, API, CLI & Evaluation (`src/serialization/`, `src/evaluation/`, `api/`, `src/cli.py`):** Outputs Pydantic `DocumentSchema` JSON and Markdown, serves `GET /health`, `POST /api/v1/parse`, and `POST /api/v1/parse/markdown` via FastAPI, and evaluates table fidelity using `TEDSEvaluator` (TEDS / S-TEDS).

## Installation

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
# Optional editable install for the `doculattice` command:
pip install -e . --no-deps
```

## CLI Usage

```bash
# Parse a PDF or image (or a directory of files) to JSON, Markdown, and cropped figures
python -m src.cli parse data/sample.pdf --output-dir outputs --format all

# Parse specific pages and save annotated reading-order layout overlays
python -m src.cli parse data/sample.pdf --pages 1-2 --visualize --output-dir outputs

# Evaluate predicted vs. ground-truth HTML table structure using TEDS / S-TEDS
python -m src.cli eval-teds pred.html gt.html --structure-only
```

If installed via `pip install -e .`, you can invoke `doculattice` directly instead of `python -m src.cli`.

## Web UI & FastAPI Service

Start the combined Web UI and API server:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Then open:

* **Interactive Web UI:** `http://127.0.0.1:8000/` — Upload a PDF or image, filter pages, inspect interactive reading-order bounding-box overlays, preview reconstructed HTML tables, and download Markdown or JSON.
* **Swagger API Docs:** `http://127.0.0.1:8000/docs`

Available endpoints:

* `GET /` — Built-in single-page Web UI (`frontend/index.html`).
* `GET /health` — Service liveness and pipeline readiness status.
* `POST /api/v1/parse?pages=1-3&include_previews=false` — Upload a PDF or image (`multipart/form-data` field `file`) and receive a `DocumentSchema` JSON response.
* `POST /api/v1/parse/markdown?pages=1-3` — Upload a PDF or image and receive `text/markdown` directly.

## Docker Deployment

Build and run the single-container Web UI + FastAPI app (works on Render, Railway, Cloud Run, Fly.io, Hugging Face Spaces, or any VPS):

```bash
docker build -t doculattice .
docker run -p 8000:8000 -v doculattice_models:/app/models doculattice
```

> [!TIP]
> Platforms that inject `PORT` (for example `PORT=7860` on Hugging Face Spaces Docker) are automatically picked up by the container entrypoint. Mount `/app/models` as a persistent volume so downloaded Hugging Face weights are cached across restarts.

### Environment Configuration

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DOCULATTICE_DPI` | `200` | PDF rasterization resolution |
| `DOCULATTICE_LAYOUT_CONF` | `0.35` | YOLO layout detection confidence threshold |
| `DOCULATTICE_X_GAP` | `25` | Horizontal gutter threshold (at reference DPI) |
| `DOCULATTICE_Y_GAP` | `15` | Vertical band gap threshold (at reference DPI) |
| `DOCULATTICE_OCR_LANG` | `en` | PaddleOCR language code |
| `DOCULATTICE_USE_NATIVE_PDF_TEXT` | `true` | Reuse PyMuPDF embedded word spans on digital PDFs |
| `DOCULATTICE_LAZY_OCR` | `true` | Defer PaddleOCR initialization until an OCR pass is required |
| `DOCULATTICE_BATCH_SIZE` | `4` | Same-size page batch size for layout detection |
| `DOCULATTICE_MAX_UPLOAD_MB` | `25` | Maximum upload file size in megabytes |
| `DOCULATTICE_API_KEY` | *(unset)* | Optional API key required via `X-API-Key` or `Authorization: Bearer` on `/api/v1/*` |

## Testing

Run the fast offline unit and API/CLI test suite (uses synthetic documents and mocked model calls):

```bash
pytest
```

Stage-by-stage end-to-end verification scripts against `data/sample.pdf` are also available in `tests/test_stage0.py` through `tests/test_stage4.py`.
