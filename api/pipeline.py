import logging
from pathlib import Path

from src.layout.detector import DocumentLayoutDetector
from src.layout.pdf_loader import SUPPORTED_IMAGE_EXTS, load_document
from src.reading_order.xy_cut import XYCutReadingOrderSorter
from src.serialization.schema import DocumentSchema, DocumentSerializer
from src.tables.content_router import MultiModalContentRouter

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = SUPPORTED_IMAGE_EXTS | {".pdf"}


class DocuLatticePipeline:
    """Orchestrates end-to-end document layout parsing and structure extraction."""

    def __init__(
        self,
        dpi: int = 200,
        layout_conf_threshold: float = 0.35,
        x_gap_threshold: int = 25,
        y_gap_threshold: int = 15,
        ocr_lang: str = "en",
    ) -> None:
        """Initializes all model stages once at service startup."""
        self.dpi = dpi
        logger.info("Initializing DocuLattice inference pipeline...")
        self.detector = DocumentLayoutDetector(conf_threshold=layout_conf_threshold)
        self.sorter = XYCutReadingOrderSorter(
            x_gap_threshold=x_gap_threshold,
            y_gap_threshold=y_gap_threshold,
        )
        self.router = MultiModalContentRouter(lang=ocr_lang)
        logger.info("DocuLattice pipeline initialized successfully.")

    def process_file(self, file_path: Path, original_filename: str) -> DocumentSchema:
        """Executes Stages 0 through 4 on a local PDF or image file.

        Args:
            file_path: Temporary local path to the uploaded document.
            original_filename: Client-provided filename for schema provenance.

        Returns:
            Validated DocumentSchema containing ordered blocks, Markdown, and tables.
        """
        pages = load_document(file_path, dpi=self.dpi)
        raw_doc_blocks = self.detector.detect_document(pages)
        ordered_doc_blocks = self.sorter.sort_document(raw_doc_blocks)
        parsed_doc_blocks = self.router.parse_document(pages, ordered_doc_blocks)

        return DocumentSerializer.serialize(
            source_filename=original_filename,
            pages=pages,
            parsed_pages=parsed_doc_blocks,
        )

    def shutdown(self) -> None:
        """Releases underlying model references and clears device memory."""
        logger.info("Shutting down DocuLattice pipeline and releasing resources...")
        self.detector.release()
        self.router.release()