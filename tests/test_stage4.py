import logging
from src.evaluation.teds import TEDSEvaluator
from src.layout.detector import DocumentLayoutDetector
from src.layout.pdf_loader import load_document
from src.reading_order.xy_cut import XYCutReadingOrderSorter
from src.serialization.schema import DocumentSerializer
from src.tables.content_router import MultiModalContentRouter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def test_teds_metric() -> None:
    """Verifies TEDS identical match, structural-only TEDS, and partial mismatch scoring."""
    evaluator = TEDSEvaluator(structure_only=False)
    struct_evaluator = TEDSEvaluator(structure_only=True)

    gt = '<table><tr><th colspan="2">Metrics</th></tr><tr><td>TEDS</td><td>0.95</td></tr></table>'
    pred_exact = '<table><thead><tr><th colspan="2">Metrics</th></tr></thead><tbody><tr><td>TEDS</td><td>0.95</td></tr></tbody></table>'
    pred_typo = '<table><tr><th colspan="2">Metrics</th></tr><tr><td>TEDS</td><td>0.91</td></tr></table>'

    assert evaluator.score(pred_exact, gt) == 1.0
    assert struct_evaluator.score(pred_typo, gt) == 1.0
    assert 0.85 < evaluator.score(pred_typo, gt) < 1.0
    logger.info("TEDS evaluation unit tests passed.")


def run_stage4_pipeline(max_pages: int | None = None) -> None:
    """Runs full Stage 0 -> Stage 4 pipeline and writes structured JSON to disk."""
    pages = load_document("data/sample.pdf", dpi=200)
    if max_pages is not None:
        pages = pages[:max_pages]
    logger.info("Loaded %d page(s) for Stage 4 execution.", len(pages))

    detector = DocumentLayoutDetector(conf_threshold=0.35)
    raw_doc_blocks = detector.detect_document(pages)
    detector.release()
    logger.info("Stage 1 layout detection completed.")

    sorter = XYCutReadingOrderSorter(x_gap_threshold=25, y_gap_threshold=15)
    ordered_doc_blocks = sorter.sort_document(raw_doc_blocks)
    logger.info("Stage 2 reading-order reconstruction completed.")

    router = MultiModalContentRouter(lang="en")
    parsed_doc_blocks = router.parse_document(pages, ordered_doc_blocks)
    router.release()
    logger.info("Stage 3 multi-modal OCR and table parsing completed.")

    doc_schema = DocumentSerializer.serialize(
        source_filename="sample.pdf",
        pages=pages,
        parsed_pages=parsed_doc_blocks,
    )
    out_json = doc_schema.save("data/stage4_output.json")
    logger.info("Serialized %d page(s) to %s", doc_schema.total_pages, out_json)


if __name__ == "__main__":
    test_teds_metric()
    run_stage4_pipeline(max_pages=2)