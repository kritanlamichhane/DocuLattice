import asyncio
from contextlib import asynccontextmanager
import logging
from pathlib import Path
import shutil
import tempfile
import time
from typing import AsyncGenerator

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from api.pipeline import ALLOWED_EXTENSIONS, DocuLatticePipeline
from src.serialization.schema import DocumentSchema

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


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manages startup initialization and graceful shutdown of ML models."""
    pipeline = DocuLatticePipeline()
    app.state.pipeline = pipeline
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


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check(request: Request) -> HealthResponse:
    """Returns service liveness and pipeline readiness status."""
    pipeline_ready = getattr(request.app.state, "pipeline", None) is not None
    return HealthResponse(
        status="healthy" if pipeline_ready else "degraded",
        pipeline_loaded=pipeline_ready,
    )


@app.post(
    "/api/v1/parse",
    response_model=DocumentSchema,
    status_code=status.HTTP_200_OK,
    tags=["Document Parsing"],
)
async def parse_document(
    request: Request,
    file: UploadFile = File(..., description="PDF or raster image (.png, .jpg, .tiff)"),
) -> DocumentSchema:
    """Ingests an unstructured PDF or image and returns a hierarchical DocumentSchema."""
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
        if file_size > MAX_UPLOAD_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds maximum allowed size of {MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB.",
            )

        # Offload synchronous vision/OCR inference to a worker thread
        schema = await asyncio.to_thread(
            pipeline.process_file, tmp_path, file.filename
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