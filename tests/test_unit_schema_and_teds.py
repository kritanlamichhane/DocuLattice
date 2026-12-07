import json
from pathlib import Path

import numpy as np

from src.evaluation.teds import TEDSEvaluator
from src.layout.pdf_loader import PageImage
from src.serialization.schema import DocumentSchema, DocumentSerializer
from src.tables.content_router import ParsedBlock
from src.tables.table_parser import ParsedTable


def test_document_serializer_and_json_export(tmp_path: Path) -> None:
    pages = [
        PageImage(
            page_num=1,
            image=np.zeros((200, 100, 3), dtype=np.uint8),
            width=100,
            height=200,
            dpi=200,
        )
    ]
    parsed_pages = {
        1: [
            ParsedBlock(
                block_id=0,
                page_num=1,
                label="Title",
                confidence=0.98765,
                bbox=(10, 10, 90, 40),
                norm_bbox=(0.1, 0.05, 0.9, 0.2),
                text="DocuLattice",
            ),
            ParsedBlock(
                block_id=1,
                page_num=1,
                label="Table",
                confidence=0.95,
                bbox=(10, 50, 90, 150),
                norm_bbox=(0.1, 0.25, 0.9, 0.75),
                table=ParsedTable(
                    num_rows=1,
                    num_cols=1,
                    html="<table><tbody><tr><td>42</td></tr></tbody></table>",
                    grid=[["42"]],
                ),
            ),
        ]
    }

    schema = DocumentSerializer.serialize(
        "sample.pdf", pages, parsed_pages, include_previews=True
    )
    assert isinstance(schema, DocumentSchema)
    assert schema.total_pages == 1
    assert schema.pages[0].preview_data_url is not None
    assert schema.pages[0].preview_data_url.startswith("data:image/jpeg;base64,")
    assert schema.pages[0].blocks[0].confidence == 0.9877
    assert "# DocuLattice" in schema.full_markdown
    assert "<table><tbody><tr><td>42</td></tr></tbody></table>" in schema.full_markdown

    out_path = tmp_path / "nested" / "out.json"
    schema.save(out_path)
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["source_filename"] == "sample.pdf"
    assert loaded["pages"][0]["blocks"][1]["table"]["grid"] == [["42"]]


def test_teds_evaluator_variants() -> None:
    evaluator = TEDSEvaluator(structure_only=False)
    struct_evaluator = TEDSEvaluator(structure_only=True)

    gt = '<table><tr><th colspan="2">Metrics</th></tr><tr><td>TEDS</td><td>0.95</td></tr></table>'
    pred_exact = (
        '<table><thead><tr><th colspan="2">Metrics</th></tr></thead>'
        "<tbody><tr><td>TEDS</td><td>0.95</td></tr></tbody></table>"
    )
    pred_typo = '<table><tr><th colspan="2">Metrics</th></tr><tr><td>TEDS</td><td>0.91</td></tr></table>'

    assert evaluator.score(pred_exact, gt) == 1.0
    assert struct_evaluator.score(pred_typo, gt) == 1.0
    assert 0.85 < evaluator.score(pred_typo, gt) < 1.0
    assert evaluator.score("", "") == 1.0
    assert evaluator.score("<div>not a table</div>", gt) < 0.5
