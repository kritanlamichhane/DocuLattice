import logging
import os
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from src.layout.detector import DocumentLayoutDetector
from src.layout.pdf_loader import SUPPORTED_IMAGE_EXTS, load_document
from src.reading_order.xy_cut import XYCutReadingOrderSorter
from src.serialization.schema import DocumentSchema, DocumentSerializer
from src.tables.content_router import MultiModalContentRouter

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = SUPPORTED_IMAGE_EXTS | {".pdf"}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class PipelineConfig(BaseModel):
    """Runtime configuration for DocuLatticePipeline, optionally loaded from env."""

    dpi: int = 200
    layout_conf_threshold: float = 0.35
    x_gap_threshold: int = 25
    y_gap_threshold: int = 15
    ocr_lang: str = "en"
    use_native_pdf_text: bool = True
    lazy_ocr: bool = False
    batch_size: int = 4
    max_upload_mb: int = 25

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        """Builds PipelineConfig using DOCULATTICE_* environment overrides."""
        return cls(
            dpi=int(os.getenv("DOCULATTICE_DPI", "200")),
            layout_conf_threshold=float(os.getenv("DOCULATTICE_LAYOUT_CONF", "0.35")),
            x_gap_threshold=int(os.getenv("DOCULATTICE_X_GAP", "25")),
            y_gap_threshold=int(os.getenv("DOCULATTICE_Y_GAP", "15")),
            ocr_lang=os.getenv("DOCULATTICE_OCR_LANG", "en"),
            use_native_pdf_text=_env_bool("DOCULATTICE_USE_NATIVE_PDF_TEXT", True),
            lazy_ocr=_env_bool("DOCULATTICE_LAZY_OCR", False),
            batch_size=int(os.getenv("DOCULATTICE_BATCH_SIZE", "4")),
            max_upload_mb=int(os.getenv("DOCULATTICE_MAX_UPLOAD_MB", "25")),
        )


def parse_page_range(spec: str, total_pages: int) -> list[int]:
    """Parses a 1-indexed page selection string like '1-3,5' into sorted page numbers."""
    if total_pages <= 0:
        raise ValueError("Document contains no pages.")

    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("Page range specification cannot be empty.")

    selected: set[int] = set()
    for part in cleaned.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"Invalid empty token in page range '{spec}'.")
        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2 or not bounds[0].strip().isdigit() or not bounds[1].strip().isdigit():
                raise ValueError(f"Invalid page range segment '{token}'.")
            start, end = int(bounds[0].strip()), int(bounds[1].strip())
            if start < 1 or end < start or end > total_pages:
                raise ValueError(
                    f"Page range '{token}' out of bounds for {total_pages}-page document."
                )
            selected.update(range(start, end + 1))
        else:
            if not token.isdigit():
                raise ValueError(f"Invalid page number '{token}'.")
            page_num = int(token)
            if page_num < 1 or page_num > total_pages:
                raise ValueError(
                    f"Page number {page_num} out of bounds for {total_pages}-page document."
                )
            selected.add(page_num)

    return sorted(selected)


class DocuLatticePipeline:
    """Orchestrates end-to-end document layout parsing and structure extraction."""

    def __init__(
        self,
        dpi: int = 200,
        layout_conf_threshold: float = 0.35,
        x_gap_threshold: int = 25,
        y_gap_threshold: int = 15,
        ocr_lang: str = "en",
        use_native_pdf_text: bool = True,
        lazy_ocr: bool = False,
        batch_size: int = 4,
        config: Optional[PipelineConfig] = None,
    ) -> None:
        """Initializes all model stages once at service startup."""
        cfg = config or PipelineConfig(
            dpi=dpi,
            layout_conf_threshold=layout_conf_threshold,
            x_gap_threshold=x_gap_threshold,
            y_gap_threshold=y_gap_threshold,
            ocr_lang=ocr_lang,
            use_native_pdf_text=use_native_pdf_text,
            lazy_ocr=lazy_ocr,
            batch_size=batch_size,
        )
        self.config = cfg
        self.dpi = cfg.dpi
        self.batch_size = cfg.batch_size

        logger.info("Initializing DocuLattice inference pipeline...")
        self.detector = DocumentLayoutDetector(conf_threshold=cfg.layout_conf_threshold)
        self.sorter = XYCutReadingOrderSorter(
            x_gap_threshold=cfg.x_gap_threshold,
            y_gap_threshold=cfg.y_gap_threshold,
            reference_dpi=cfg.dpi,
        )
        self.router = MultiModalContentRouter(
            lang=cfg.ocr_lang,
            use_native_pdf_text=cfg.use_native_pdf_text,
            lazy_ocr=cfg.lazy_ocr,
        )
        logger.info("DocuLattice pipeline initialized successfully.")

    def process_file(
        self,
        file_path: Path,
        original_filename: str,
        page_range: Optional[str] = None,
        figures_dir: Optional[str | Path] = None,
        include_previews: bool = False,
    ) -> DocumentSchema:
        """Executes Stages 0 through 4 on a local PDF or image file.

        Args:
            file_path: Temporary local path to the uploaded document.
            original_filename: Client-provided filename for schema provenance.
            page_range: Optional 1-indexed page filter (e.g., '1-3,5').
            figures_dir: Optional directory for exporting cropped 'Picture' regions.
            include_previews: If True, embeds JPEG preview data URLs per page.

        Returns:
            Validated DocumentSchema containing ordered blocks, Markdown, and tables.
        """
        pages = load_document(file_path, dpi=self.dpi)
        if page_range is not None:
            selected_nums = set(parse_page_range(page_range, len(pages)))
            pages = [p for p in pages if p.page_num in selected_nums]

        raw_doc_blocks = self.detector.detect_document(pages, batch_size=self.batch_size)
        page_dpis = {p.page_num: p.dpi for p in pages}
        ordered_doc_blocks = self.sorter.sort_document(raw_doc_blocks, page_dpis=page_dpis)
        parsed_doc_blocks = self.router.parse_document(
            pages, ordered_doc_blocks, figures_dir=figures_dir
        )

        return DocumentSerializer.serialize(
            source_filename=original_filename,
            pages=pages,
            parsed_pages=parsed_doc_blocks,
            include_previews=include_previews,
        )

    def shutdown(self) -> None:
        """Releases underlying model references and clears device memory."""
        logger.info("Shutting down DocuLattice pipeline and releasing resources...")
        self.detector.release()
        self.router.release()