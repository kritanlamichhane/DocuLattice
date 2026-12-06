from pathlib import Path

from src.layout.detector import DocumentLayoutDetector
from src.layout.pdf_loader import load_document
from src.reading_order.xy_cut import XYCutReadingOrderSorter
from src.tables.content_router import MultiModalContentRouter
from src.tables.table_parser import TableStructureParser, WordToken


def test_spanning_cell_assembly() -> None:
    """Verifies bipartite token assignment and rowspan/colspan HTML serialization."""
    parser = TableStructureParser.__new__(TableStructureParser)
    parser.word_overlap_threshold = 0.50

    rows = [(0, 0, 300, 50), (0, 50, 300, 100), (0, 100, 300, 150)]
    cols = [(0, 0, 100, 150), (100, 0, 200, 150), (200, 0, 300, 150)]
    header_rows = [(0, 0, 300, 50)]
    spanning_cells = [(100, 0, 300, 50)]  # Spans col 1 and col 2 in header row

    tokens = [
        WordToken("Metric", 0.99, (10, 15, 80, 35)),
        WordToken("Accuracy", 0.99, (150, 15, 240, 35)),
        WordToken("TEDS", 0.99, (10, 65, 70, 85)),
        WordToken("94.2%", 0.99, (120, 65, 180, 85)),
        WordToken("96.8%", 0.99, (220, 65, 280, 85)),
    ]

    parsed = parser._assemble_grid(rows, cols, header_rows, spanning_cells, tokens)
    assert parsed.num_rows == 3
    assert parsed.num_cols == 3
    assert 'colspan="2"' in parsed.html
    assert "Accuracy" in parsed.html
    print("Spanning-cell HTML assembly test passed.")


def run_stage3_pipeline() -> None:
    """Runs full Stage 0 -> Stage 3 extraction on data/sample.pdf and exports Markdown."""
    pages = load_document("data/sample.pdf", dpi=200)

    # Stage 1: Layout localization
    detector = DocumentLayoutDetector(conf_threshold=0.35)
    raw_blocks = detector.detect_page(pages[0])
    detector.release()

    # Stage 2: Reading-order reconstruction
    sorter = XYCutReadingOrderSorter(x_gap_threshold=25, y_gap_threshold=15)
    ordered_blocks = sorter.sort_page(raw_blocks)

    # Stage 3: Multi-modal OCR & Table Structure extraction
    router = MultiModalContentRouter(lang="en")
    parsed_blocks = router.parse_page(pages[0], ordered_blocks)
    router.release()

    markdown_output = "\n\n".join(
        md for block in parsed_blocks if (md := block.to_markdown())
    )
    out_file = Path("data/stage3_extracted.md")
    out_file.write_text(markdown_output, encoding="utf-8")
    print(f"Extracted {len(parsed_blocks)} structured blocks to {out_file}")


if __name__ == "__main__":
    test_spanning_cell_assembly()
    run_stage3_pipeline()