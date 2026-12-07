import asyncio
from contextlib import asynccontextmanager
import hmac
import logging
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import AsyncGenerator, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Security, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from api.pipeline import ALLOWED_EXTENSIONS, DocuLatticePipeline, PipelineConfig
from src.serialization.schema import DocumentSchema

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

MAX_UPLOAD_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB ceiling per request


class HealthResponse(BaseModel):
    """Response model for service readiness checks."""

    status: str
    pipeline_loaded: bool
    auth_required: bool = False


_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer_scheme = HTTPBearer(auto_error=False)


def _configured_api_key() -> str:
    return os.getenv("DOCULATTICE_API_KEY", "").strip()


async def verify_api_key(
    api_key: Optional[str] = Security(_api_key_header),
    bearer: Optional[HTTPAuthorizationCredentials] = Security(_bearer_scheme),
) -> None:
    """Enforces API key authentication when DOCULATTICE_API_KEY is configured."""
    expected = _configured_api_key()
    if not expected:
        return

    provided = (api_key or (bearer.credentials if bearer else "")).strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key. Provide 'X-API-Key' or 'Authorization: Bearer <key>'.",
        )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manages startup initialization and graceful shutdown of ML models."""
    config = PipelineConfig.from_env()
    pipeline = DocuLatticePipeline(config=config)
    app.state.pipeline = pipeline
    app.state.max_upload_bytes = config.max_upload_mb * 1024 * 1024
    try:
        yield
    finally:
        pipeline.shutdown()


app = FastAPI(
    title="DocuLattice API",
    description=(
        "Spatial Document Layout Parsing and Hierarchical Table Structure "
        "Reconstruction Service."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    """Serves the built-in DocuLattice single-page web interface."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Frontend assets not found.",
        )
    return FileResponse(index_path)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check(request: Request) -> HealthResponse:
    """Returns service liveness and pipeline readiness status."""
    pipeline_ready = getattr(request.app.state, "pipeline", None) is not None
    return HealthResponse(
        status="healthy" if pipeline_ready else "degraded",
        pipeline_loaded=pipeline_ready,
        auth_required=bool(_configured_api_key()),
    )


async def _run_parse_upload(
    request: Request,
    file: UploadFile,
    pages: Optional[str],
    include_previews: bool = False,
) -> DocumentSchema:
    """Validates an uploaded document and executes the DocuLattice pipeline."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must include a valid filename.",
        )

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file type '{suffix}'. "
                f"Allowed extensions: {sorted(ALLOWED_EXTENSIONS)}"
            ),
        )

    pipeline: DocuLatticePipeline | None = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference pipeline is not initialized.",
        )

    max_bytes: int = getattr(request.app.state, "max_upload_bytes", MAX_UPLOAD_SIZE_BYTES)
    start_time = time.perf_counter()
    tmp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            shutil.copyfileobj(file.file, tmp_file)
            tmp_path = Path(tmp_file.name)

        file_size = tmp_path.stat().st_size
        if file_size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )
        if file_size > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
            )

        # Offload synchronous vision/OCR inference to a worker thread
        schema = await asyncio.to_thread(
            pipeline.process_file,
            tmp_path,
            file.filename,
            page_range=pages,
            include_previews=include_previews,
        )
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        logger.info(
            "Parsed '%s' (%d page(s)) in %.1f ms",
            file.filename,
            schema.total_pages,
            elapsed_ms,
        )
        return schema

    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Unhandled error while parsing '%s'", file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document processing failed: {exc}",
        ) from exc
    finally:
        await file.close()
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.post(
    "/api/v1/parse",
    response_model=DocumentSchema,
    status_code=status.HTTP_200_OK,
    tags=["Document Parsing"],
    dependencies=[Depends(verify_api_key)],
)
async def parse_document(
    request: Request,
    file: UploadFile = File(..., description="PDF or raster image (.png, .jpg, .tiff)"),
    pages: Optional[str] = Query(
        default=None,
        description="Optional 1-indexed page selection (e.g. '1-3,5').",
    ),
    include_previews: bool = Query(
        default=False,
        description="Include JPEG base64 page preview images for overlay rendering.",
    ),
) -> DocumentSchema:
    """Ingests an unstructured PDF or image and returns a hierarchical DocumentSchema."""
    return await _run_parse_upload(
        request=request,
        file=file,
        pages=pages,
        include_previews=include_previews,
    )


@app.post(
    "/api/v1/parse/markdown",
    response_class=PlainTextResponse,
    status_code=status.HTTP_200_OK,
    tags=["Document Parsing"],
    dependencies=[Depends(verify_api_key)],
)
async def parse_document_markdown(
    request: Request,
    file: UploadFile = File(..., description="PDF or raster image (.png, .jpg, .tiff)"),
    pages: Optional[str] = Query(
        default=None,
        description="Optional 1-indexed page selection (e.g. '1-3,5').",
    ),
) -> PlainTextResponse:
    """Ingests a PDF or image and returns extracted reading-ordered Markdown."""
    schema = await _run_parse_upload(request=request, file=file, pages=pages)
    return PlainTextResponse(content=schema.full_markdown, media_type="text/markdown")