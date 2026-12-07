from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2
import numpy as np
from paddleocr import PaddleOCR

from src.layout.detector import LayoutBlock
from src.layout.pdf_loader import PageImage
from src.tables.table_parser import ParsedTable, TableStructureParser, WordToken

logger = logging.getLogger(__name__)

TEXT_LABELS = frozenset(
    {
        "Title",
        "Section-header",
        "Text",
        "List-item",
        "Caption",
        "Footnote",
        "Page-header",
        "Page-footer",
    }
)


@dataclass(frozen=True)
class _PageOCRLine:
    """Internal representation of an OCR-recognized text line on a full page."""

    text: str
    confidence: float
    bbox: tuple[int, int, int, int]  # Page-level (x1, y1, x2, y2)


@dataclass
class ParsedBlock:
    """Represents a fully decoded document layout element in reading order."""

    block_id: int
    page_num: int
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    norm_bbox: tuple[float, float, float, float]
    text: str = ""
    table: Optional[ParsedTable] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_markdown(self) -> str:
        """Serializes the parsed block into clean Markdown."""
        if self.label == "Title":
            return f"# {self.text}" if self.text else ""
        if self.label == "Section-header":
            return f"## {self.text}" if self.text else ""
        if self.label == "List-item":
            return f"- {self.text}" if self.text else ""
        if self.label == "Table" and self.table is not None:
            return self.table.html
        if self.label == "Formula":
            return f"$$\n{self.text}\n$$" if self.text else ""
        if self.label == "Picture":
            fig_ref = self.metadata.get("figure_path") or f"page_{self.page_num}_fig_{self.block_id}.png"
            return f"![Figure {self.block_id}]({fig_ref})"
        return self.text


class MultiModalContentRouter:
    """Routes reading-ordered LayoutBlocks to specialized OCR and structure decoders.

    Executes single-pass full-page OCR followed by geometric containment assignment
    to map recognized lines and word tokens into layout blocks and table grids.
    """

    def __init__(
        self,
        lang: str = "en",
        table_parser: Optional[TableStructureParser] = None,
        containment_threshold: float = 0.50,
        crop_padding: int = 6,
    ) -> None:
        """Initializes the OCR engine and table structure parser.

        Args:
            lang: Language code passed to PaddleOCR.
            table_parser: Optional pre-configured TableStructureParser instance.
            containment_threshold: Minimum Intersection-over-Line-Area ratio required
                to assign a recognized OCR line to a LayoutBlock.
            crop_padding: Pixel margin added when cropping table blocks for structure parsing.
        """
        self.containment_threshold = containment_threshold
        self.crop_padding = crop_padding

        logging.getLogger("ppocr").setLevel(logging.ERROR)
        logger.info("Initializing PaddleOCR engine (lang='%s')", lang)
        self.ocr = PaddleOCR(
            lang=lang,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,
        )
        self.table_parser = table_parser or TableStructureParser()

    def parse_page(
        self,
        page: PageImage,
        ordered_blocks: list[LayoutBlock],
        figures_dir: Optional[str | Path] = None,
    ) -> list[ParsedBlock]:
        """Extracts text and structured tables for all reading-ordered blocks on a page.

        Args:
            page: Normalized PageImage from Stage 0.
            ordered_blocks: Reading-ordered LayoutBlocks produced by Stage 2.
            figures_dir: Optional directory where cropped 'Picture' regions are saved.

        Returns:
            List of ParsedBlock instances preserving reading order.
        """
        if not ordered_blocks:
            return []

        fig_out_dir = Path(figures_dir) if figures_dir is not None else None
        if fig_out_dir is not None:
            fig_out_dir.mkdir(parents=True, exist_ok=True)

        page_lines = self._run_full_page_ocr(page.image)
        block_lines = self._assign_lines_to_blocks(page_lines, ordered_blocks)

        parsed_blocks: list[ParsedBlock] = []
        for block in ordered_blocks:
            assigned = block_lines.get(block.block_id, [])

            if block.label == "Table":
                crop_x1 = max(0, block.bbox[0] - self.crop_padding)
                crop_y1 = max(0, block.bbox[1] - self.crop_padding)
                crop_x2 = min(page.width, block.bbox[2] + self.crop_padding)
                crop_y2 = min(page.height, block.bbox[3] + self.crop_padding)
                table_crop = page.image[crop_y1:crop_y2, crop_x1:crop_x2].copy()

                word_tokens = self._lines_to_crop_word_tokens(
                    assigned, crop_origin=(crop_x1, crop_y1)
                )
                parsed_table = self.table_parser.parse(table_crop, word_tokens)
                parsed_blocks.append(
                    ParsedBlock(
                        block_id=block.block_id,
                        page_num=block.page_num,
                        label=block.label,
                        confidence=block.confidence,
                        bbox=block.bbox,
                        norm_bbox=block.norm_bbox,
                        table=parsed_table,
                    )
                )
            elif block.label in TEXT_LABELS or block.label == "Formula":
                sorted_lines = sorted(assigned, key=lambda ln: (ln.bbox[1] // 10, ln.bbox[0]))
                text = " ".join(ln.text for ln in sorted_lines).strip()
                parsed_blocks.append(
                    ParsedBlock(
                        block_id=block.block_id,
                        page_num=block.page_num,
                        label=block.label,
                        confidence=block.confidence,
                        bbox=block.bbox,
                        norm_bbox=block.norm_bbox,
                        text=text,
                    )
                )
            else:
                metadata: dict[str, Any] = {}
                if block.label == "Picture" and fig_out_dir is not None:
                    crop = block.crop(page.image)
                    if crop.size > 0:
                        fig_filename = f"page_{block.page_num}_fig_{block.block_id}.png"
                        fig_path = fig_out_dir / fig_filename
                        cv2.imwrite(str(fig_path), crop)
                        metadata["figure_path"] = fig_path.as_posix()

                parsed_blocks.append(
                    ParsedBlock(
                        block_id=block.block_id,
                        page_num=block.page_num,
                        label=block.label,
                        confidence=block.confidence,
                        bbox=block.bbox,
                        norm_bbox=block.norm_bbox,
                        metadata=metadata,
                    )
                )

        return parsed_blocks

    def parse_document(
        self,
        pages: list[PageImage],
        ordered_document_blocks: dict[int, list[LayoutBlock]],
        figures_dir: Optional[str | Path] = None,
    ) -> dict[int, list[ParsedBlock]]:
        """Processes all pages of a document into structured ParsedBlocks."""
        return {
            page.page_num: self.parse_page(
                page,
                ordered_document_blocks.get(page.page_num, []),
                figures_dir=figures_dir,
            )
            for page in pages
        }

    def _run_full_page_ocr(self, page_image: np.ndarray) -> list[_PageOCRLine]:
        """Executes single-pass text detection and recognition across the full page."""
        if page_image.size == 0:
            return []

        results = list(self.ocr.predict(page_image))
        if not results:
            return []

        res = results[0]
        rec_texts = res.get("rec_texts", [])
        rec_scores = res.get("rec_scores", [])
        rec_polys = res.get("rec_polys", [])

        lines: list[_PageOCRLine] = []
        for quad, text_str, conf in zip(rec_polys, rec_texts, rec_scores):
            if not text_str or not text_str.strip():
                continue
            xs = [float(pt[0]) for pt in quad]
            ys = [float(pt[1]) for pt in quad]
            bbox = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
            lines.append(_PageOCRLine(text=text_str.strip(), confidence=float(conf), bbox=bbox))

        return lines

    def _assign_lines_to_blocks(
        self, lines: list[_PageOCRLine], blocks: list[LayoutBlock]
    ) -> dict[int, list[_PageOCRLine]]:
        """Maps each recognized OCR line to its best-overlapping LayoutBlock."""
        assigned: dict[int, list[_PageOCRLine]] = {b.block_id: [] for b in blocks}

        for line in lines:
            best_block_id: Optional[int] = None
            best_ratio = 0.0
            for block in blocks:
                ratio = self._intersection_over_line_area(line.bbox, block.bbox)
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_block_id = block.block_id

            if best_block_id is not None and best_ratio >= self.containment_threshold:
                assigned[best_block_id].append(line)

        return assigned

    @staticmethod
    def _lines_to_crop_word_tokens(
        lines: list[_PageOCRLine], crop_origin: tuple[int, int]
    ) -> list[WordToken]:
        """Converts page-level OCR lines inside a table into crop-relative WordTokens."""
        ox, oy = crop_origin
        tokens: list[WordToken] = []

        for line in lines:
            lx1 = max(0, line.bbox[0] - ox)
            ly1 = max(0, line.bbox[1] - oy)
            lx2 = max(lx1 + 1, line.bbox[2] - ox)
            ly2 = max(ly1 + 1, line.bbox[3] - oy)

            words = line.text.split()
            total_chars = sum(len(w) for w in words) + max(0, len(words) - 1)
            if total_chars == 0:
                continue

            line_width = max(1, lx2 - lx1)
            cursor_x = float(lx1)
            for word in words:
                word_w = (len(word) / total_chars) * line_width
                wx1 = int(round(cursor_x))
                wx2 = int(round(cursor_x + word_w))
                tokens.append(
                    WordToken(
                        text=word,
                        confidence=line.confidence,
                        bbox=(wx1, ly1, max(wx1 + 1, wx2), ly2),
                    )
                )
                cursor_x += word_w + (1.0 / total_chars) * line_width

        return tokens

    @staticmethod
    def _intersection_over_line_area(
        line_box: tuple[int, int, int, int], block_box: tuple[int, int, int, int]
    ) -> float:
        """Computes Area(line ∩ block) / Area(line)."""
        lx1, ly1, lx2, ly2 = line_box
        bx1, by1, bx2, by2 = block_box

        line_area = max(0, lx2 - lx1) * max(0, ly2 - ly1)
        if line_area == 0:
            return 0.0

        inter_x1 = max(lx1, bx1)
        inter_y1 = max(ly1, by1)
        inter_x2 = min(lx2, bx2)
        inter_y2 = min(ly2, by2)

        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        return inter_area / line_area

    def release(self) -> None:
        """Releases underlying table structure model resources."""
        self.table_parser.release()