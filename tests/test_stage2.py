import cv2

from src.layout.detector import DocumentLayoutDetector, LayoutBlock
from src.layout.pdf_loader import load_document
from src.layout.visualizer import draw_layout_boxes
from src.reading_order.xy_cut import XYCutReadingOrderSorter


def test_synthetic_two_column_order() -> None:
    """Verifies that staggered two-column blocks are traversed down Column 1 before Column 2."""
    blocks = [
        LayoutBlock(0, 1, "Text", 0.9, (520, 200, 950, 420), (0.5, 0.2, 0.9, 0.42)),   # Col 2, Top
        LayoutBlock(1, 1, "Title", 0.95, (50, 50, 950, 140), (0.05, 0.05, 0.95, 0.14)), # Full-width Title
        LayoutBlock(2, 1, "Text", 0.9, (50, 380, 450, 550), (0.05, 0.38, 0.45, 0.55)),  # Col 1, Bottom
        LayoutBlock(3, 1, "Text", 0.9, (520, 450, 950, 580), (0.5, 0.45, 0.9, 0.58)),  # Col 2, Bottom
        LayoutBlock(4, 1, "Text", 0.9, (50, 200, 450, 350), (0.05, 0.2, 0.45, 0.35)),   # Col 1, Top
    ]

    sorter = XYCutReadingOrderSorter(x_gap_threshold=30, y_gap_threshold=20)
    ordered = sorter.sort_page(blocks)

    expected_labels = ["Title", "Text", "Text", "Text", "Text"]
    expected_bboxes = [
        (50, 50, 950, 140),   # #0 Title
        (50, 200, 450, 350),  # #1 Col 1 Top
        (50, 380, 450, 550),  # #2 Col 1 Bottom
        (520, 200, 950, 420), # #3 Col 2 Top
        (520, 450, 950, 580), # #4 Col 2 Bottom
    ]

    assert [b.label for b in ordered] == expected_labels
    assert [b.bbox for b in ordered] == expected_bboxes
    assert [b.block_id for b in ordered] == [0, 1, 2, 3, 4]
    print("Synthetic two-column reading order test passed.")


def run_stage2_pipeline() -> None:
    """Runs Stage 0 -> Stage 1 -> Stage 2 on data/sample.pdf and saves annotated output."""
    pages = load_document("data/sample.pdf", dpi=200)
    detector = DocumentLayoutDetector(conf_threshold=0.35)
    raw_blocks = detector.detect_page(pages[0])
    detector.release()

    sorter = XYCutReadingOrderSorter(x_gap_threshold=25, y_gap_threshold=15)
    ordered_blocks = sorter.sort_page(raw_blocks)

    print(f"Page 1: Ordered {len(ordered_blocks)} layout blocks:")
    for block in ordered_blocks:
        print(f"  #{block.block_id:02d} [{block.label:<15}] bbox={block.bbox}")

    output_path = "data/stage2_reading_order.png"
    annotated = draw_layout_boxes(pages[0], ordered_blocks)
    cv2.imwrite(output_path, annotated)
    print(f"Saved Stage 2 visualization to {output_path}")


if __name__ == "__main__":
    test_synthetic_two_column_order()
    run_stage2_pipeline()