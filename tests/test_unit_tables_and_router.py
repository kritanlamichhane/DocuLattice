from pathlib import Path

import numpy as np

from src.layout.detector import LayoutBlock
from src.layout.pdf_loader import NativeWord, PageImage
from src.tables.content_router import MultiModalContentRouter, ParsedBlock, _PageOCRLine
from src.tables.table_parser import ParsedTable, TableStructureParser, WordToken


class _StubTableParser:
    def __init__(self) -> None:
        self.received_tokens: list[WordToken] = []

    def parse(self, table_crop: np.ndarray, word_tokens: list[WordToken]) -> ParsedTable:
        self.received_tokens = word_tokens
        return ParsedTable(
            num_rows=1,
            num_cols=1,
            html="<table><tbody><tr><td>ok</td></tr></tbody></table>",
            grid=[["ok"]],
        )

    def release(self) -> None:
        pass


def test_table_deduplication_and_spanning_grid() -> None:
    parser = TableStructureParser.__new__(TableStructureParser)
    parser.word_overlap_threshold = 0.50

    dedup_rows = parser._deduplicate_1d_boxes(
        [
            (0.95, (0, 0, 300, 50)),
            (0.70, (0, 2, 300, 49)),  # near-duplicate of row 0
            (0.90, (0, 50, 300, 100)),
        ],
        axis="y",
        iou_threshold=0.6,
    )
    assert len(dedup_rows) == 2

    rows = [(0, 0, 300, 50), (0, 50, 300, 100), (0, 100, 300, 150)]
    cols = [(0, 0, 100, 150), (100, 0, 200, 150), (200, 0, 300, 150)]
    header_rows = [(0, 0, 300, 50)]
    spanning_cells = [(100, 0, 300, 50)]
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
    assert "<thead>" in parsed.html
    assert "<tbody>" in parsed.html
    assert 'colspan="2"' in parsed.html
    assert parsed.grid[0] == ["Metric", "Accuracy", "Accuracy"]


def test_router_uses_native_words_and_exports_figures(tmp_path: Path) -> None:
    stub_table = _StubTableParser()
    router = MultiModalContentRouter(table_parser=stub_table, lazy_ocr=True)

    page = PageImage(
        page_num=1,
        image=np.full((400, 500, 3), 200, dtype=np.uint8),
        width=500,
        height=400,
        dpi=200,
        native_words=[
            NativeWord("Annual", (20, 20, 90, 45), block_no=0, line_no=0),
            NativeWord("Report", (100, 20, 175, 45), block_no=0, line_no=0),
            NativeWord("CellA", (30, 120, 90, 145), block_no=1, line_no=0),
        ],
    )
    blocks = [
        LayoutBlock(0, 1, "Title", 0.98, (10, 10, 250, 60), (0.02, 0.025, 0.5, 0.15)),
        LayoutBlock(1, 1, "Table", 0.95, (20, 110, 300, 220), (0.04, 0.275, 0.6, 0.55)),
        LayoutBlock(2, 1, "Picture", 0.91, (20, 240, 220, 360), (0.04, 0.6, 0.44, 0.9)),
    ]

    fig_dir = tmp_path / "figs"
    parsed = router.parse_page(page, blocks, figures_dir=fig_dir)

    assert parsed[0].to_markdown() == "# Annual Report"
    assert parsed[1].table is not None
    assert [t.text for t in stub_table.received_tokens] == ["CellA"]

    saved_fig = fig_dir / "page_1_fig_2.png"
    assert saved_fig.exists()
    assert parsed[2].metadata["figure_path"] == saved_fig.as_posix()
    assert parsed[2].to_markdown() == f"![Figure 2]({saved_fig.as_posix()})"


def test_router_falls_back_to_ocr_when_no_native_words() -> None:
    stub_table = _StubTableParser()
    router = MultiModalContentRouter(table_parser=stub_table, lazy_ocr=True)
    router._run_full_page_ocr = lambda _img: [  # type: ignore[method-assign]
        _PageOCRLine(text="Scanned line", confidence=0.95, bbox=(15, 15, 180, 40)),
        _PageOCRLine(text="E = mc^2", confidence=0.92, bbox=(15, 90, 140, 120)),
    ]

    page = PageImage(
        page_num=1,
        image=np.zeros((200, 300, 3), dtype=np.uint8),
        width=300,
        height=200,
        dpi=200,
    )
    blocks = [
        LayoutBlock(0, 1, "List-item", 0.9, (10, 10, 200, 50), (0.03, 0.05, 0.67, 0.25)),
        LayoutBlock(1, 1, "Formula", 0.88, (10, 80, 200, 130), (0.03, 0.4, 0.67, 0.65)),
    ]
    parsed = router.parse_page(page, blocks)
    assert parsed[0].to_markdown() == "- Scanned line"
    assert parsed[1].to_markdown() == "$$\nE = mc^2\n$$"

    empty_pic = ParsedBlock(
        block_id=9,
        page_num=1,
        label="Section-header",
        confidence=0.9,
        bbox=(0, 0, 10, 10),
        norm_bbox=(0.0, 0.0, 0.1, 0.1),
        text="Methods",
    )
    assert empty_pic.to_markdown() == "## Methods"


def test_router_hybrid_page_runs_ocr_only_on_uncovered_crop() -> None:
    stub_table = _StubTableParser()
    router = MultiModalContentRouter(table_parser=stub_table, lazy_ocr=True)
    seen_shapes: list[tuple[int, int]] = []

    def fake_ocr(img: np.ndarray) -> list[_PageOCRLine]:
        seen_shapes.append(img.shape[:2])
        return [_PageOCRLine(text="Scanned snippet", confidence=0.94, bbox=(2, 2, 80, 22))]

    router._run_full_page_ocr = fake_ocr  # type: ignore[method-assign]

    page = PageImage(
        page_num=1,
        image=np.zeros((1000, 800, 3), dtype=np.uint8),
        width=800,
        height=1000,
        dpi=200,
        native_words=[NativeWord("Native", (20, 20, 90, 45), block_no=0, line_no=0)],
    )
    blocks = [
        LayoutBlock(0, 1, "Title", 0.95, (10, 10, 200, 60), (0.01, 0.01, 0.25, 0.06)),
        LayoutBlock(1, 1, "Text", 0.90, (50, 400, 250, 460), (0.06, 0.4, 0.31, 0.46)),
    ]
    parsed = router.parse_page(page, blocks)
    assert parsed[0].text == "Native"
    assert parsed[1].text == "Scanned snippet"
    assert len(seen_shapes) == 1
    assert seen_shapes[0] == (72, 212)  # 60+12 height, 200+12 width (crop_padding=6)
