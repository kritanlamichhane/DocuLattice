import base64
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Optional

import cv2
from pydantic import BaseModel, Field

from src.layout.pdf_loader import PageImage
from src.tables.content_router import ParsedBlock


class TablePayloadSchema(BaseModel):
    """Serializable schema for a reconstructed table structure."""

    num_rows: int
    num_cols: int
    html: str
    grid: list[list[str]]


class BlockSchema(BaseModel):
    """Serializable schema for an individual reading-ordered layout block."""

    block_id: int
    label: str
    confidence: float
    bbox_px: tuple[int, int, int, int]
    bbox_norm: tuple[float, float, float, float]
    text: str = ""
    markdown: str = ""
    table: Optional[TablePayloadSchema] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PageSchema(BaseModel):
    """Serializable schema representing a single processed document page."""

    page_num: int
    width_px: int
    height_px: int
    dpi: int
    blocks: list[BlockSchema]
    preview_data_url: Optional[str] = None


class DocumentSchema(BaseModel):
    """Top-level hierarchical JSON output schema for a parsed document."""

    schema_version: str = "1.0.0"
    source_filename: str
    generated_at_utc: str
    total_pages: int
    pages: list[PageSchema]
    full_markdown: str

    def to_json(self, indent: int = 2) -> str:
        """Serializes the document payload to a formatted JSON string."""
        return self.model_dump_json(indent=indent)

    def save(self, output_path: str | Path, indent: int = 2) -> Path:
        """Writes the serialized JSON schema to disk."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(indent=indent), encoding="utf-8")
        return path


class DocumentSerializer:
    """Compiles multi-page ParsedBlock outputs into a validated DocumentSchema."""

    @staticmethod
    def _encode_preview_data_url(page: PageImage, max_width: int = 1200) -> Optional[str]:
        """Encodes a PageImage as a JPEG base64 data URL for frontend overlay rendering."""
        if page.image.size == 0:
            return None
        img = page.image
        h, w = img.shape[:2]
        if w > max_width > 0:
            scale = max_width / w
            img = cv2.resize(
                img, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA
            )
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            return None
        encoded = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    @staticmethod
    def serialize(
        source_filename: str,
        pages: list[PageImage],
        parsed_pages: dict[int, list[ParsedBlock]],
        include_previews: bool = False,
        preview_max_width: int = 1200,
    ) -> DocumentSchema:
        """Transforms internal pipeline objects into a resolution-independent JSON model.

        Args:
            source_filename: Original name of the ingested document file.
            pages: Ordered list of PageImage metadata objects from Stage 0.
            parsed_pages: Mapping of 1-indexed page numbers to ParsedBlock lists.

        Returns:
            Validated DocumentSchema instance ready for API or file export.
        """
        page_schemas: list[PageSchema] = []
        markdown_sections: list[str] = []

        for page in sorted(pages, key=lambda p: p.page_num):
            blocks = parsed_pages.get(page.page_num, [])
            block_schemas: list[BlockSchema] = []
            page_md_parts: list[str] = []

            for block in blocks:
                table_payload: Optional[TablePayloadSchema] = None
                if block.table is not None:
                    table_payload = TablePayloadSchema(
                        num_rows=block.table.num_rows,
                        num_cols=block.table.num_cols,
                        html=block.table.html,
                        grid=block.table.grid,
                    )

                md_fragment = block.to_markdown()
                if md_fragment:
                    page_md_parts.append(md_fragment)

                block_schemas.append(
                    BlockSchema(
                        block_id=block.block_id,
                        label=block.label,
                        confidence=round(block.confidence, 4),
                        bbox_px=block.bbox,
                        bbox_norm=block.norm_bbox,
                        text=block.text,
                        markdown=md_fragment,
                        table=table_payload,
                        metadata=block.metadata,
                    )
                )

            if page_md_parts:
                markdown_sections.append("\n\n".join(page_md_parts))

            preview_url = (
                DocumentSerializer._encode_preview_data_url(page, max_width=preview_max_width)
                if include_previews
                else None
            )
            page_schemas.append(
                PageSchema(
                    page_num=page.page_num,
                    width_px=page.width,
                    height_px=page.height,
                    dpi=page.dpi,
                    blocks=block_schemas,
                    preview_data_url=preview_url,
                )
            )

        return DocumentSchema(
            source_filename=source_filename,
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            total_pages=len(page_schemas),
            pages=page_schemas,
            full_markdown="\n\n---\n\n".join(markdown_sections),
        )