from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from src.layout.detector import LayoutBlock
from src.layout.pdf_loader import load_document
from src.reading_order.xy_cut import XYCutReadingOrderSorter


def test_load_single_image_and_errors(tmp_path: Path) -> None:
    img_path = tmp_path / "page.png"
    canvas = np.full((120, 240, 3), 255, dtype=np.uint8)
    cv2.imwrite(str(img_path), canvas)

    pages = load_document(img_path, dpi=150)
    assert len(pages) == 1
    assert pages[0].page_num == 1
    assert pages[0].width == 240
    assert pages[0].height == 120
    assert pages[0].dpi == 150
    assert pages[0].native_words == []

    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "missing.pdf")

    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        load_document(bad_file)


def test_load_pdf_extracts_native_words_scaled_by_dpi(tmp_path: Path) -> None:
    pdf_path = tmp_path / "digital.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((72, 72), "DocuLattice Parser", fontsize=14)
    doc.save(str(pdf_path))
    doc.close()

    pages = load_document(pdf_path, dpi=144)  # zoom = 2.0
    assert len(pages) == 1
    p = pages[0]
    assert p.width == 800
    assert p.height == 600
    texts = [w.text for w in p.native_words]
    assert texts == ["DocuLattice", "Parser"]
    assert p.native_words[0].bbox[0] >= 140


def test_xy_cut_isolates_headers_footers_and_sorts_columns() -> None:
    blocks = [
        LayoutBlock(0, 1, "Page-footer", 0.9, (50, 900, 950, 950), (0.05, 0.9, 0.95, 0.95)),
        LayoutBlock(1, 1, "Text", 0.9, (520, 200, 950, 420), (0.52, 0.2, 0.95, 0.42)),
        LayoutBlock(2, 1, "Page-header", 0.9, (50, 10, 950, 40), (0.05, 0.01, 0.95, 0.04)),
        LayoutBlock(3, 1, "Title", 0.95, (50, 60, 950, 140), (0.05, 0.06, 0.95, 0.14)),
        LayoutBlock(4, 1, "Text", 0.9, (50, 380, 450, 550), (0.05, 0.38, 0.45, 0.55)),
        LayoutBlock(5, 1, "Text", 0.9, (50, 200, 450, 350), (0.05, 0.2, 0.45, 0.35)),
    ]
    sorter = XYCutReadingOrderSorter(x_gap_threshold=30, y_gap_threshold=20)
    ordered = sorter.sort_page(blocks)

    assert [b.label for b in ordered] == [
        "Page-header",
        "Title",
        "Text",
        "Text",
        "Text",
        "Page-footer",
    ]
    assert ordered[2].bbox == (50, 200, 450, 350)
    assert ordered[3].bbox == (50, 380, 450, 550)
    assert ordered[4].bbox == (520, 200, 950, 420)
    assert [b.block_id for b in ordered] == [0, 1, 2, 3, 4, 5]


def test_xy_cut_scales_thresholds_with_dpi() -> None:
    sorter = XYCutReadingOrderSorter(
        x_gap_threshold=25, y_gap_threshold=15, reference_dpi=200, scale_with_dpi=True
    )
    assert sorter._effective_thresholds(200) == (25, 15)
    assert sorter._effective_thresholds(400) == (50, 30)
    assert sorter._effective_thresholds(100) == (12, 8)

    with pytest.raises(ValueError):
        XYCutReadingOrderSorter(x_gap_threshold=-1)
    with pytest.raises(ValueError):
        sorter.sort_page([], page_dpi=0)
