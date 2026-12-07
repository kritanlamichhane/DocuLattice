from enum import Enum
from pathlib import Path
from typing import Optional

import cv2
from rich.console import Console
from rich.table import Table
import typer

from api.pipeline import ALLOWED_EXTENSIONS, DocuLatticePipeline, parse_page_range
from src.evaluation.teds import TEDSEvaluator
from src.layout.pdf_loader import load_document
from src.layout.visualizer import draw_layout_boxes

app = typer.Typer(
    name="doculattice",
    help="Spatial Document Layout Parsing and Hierarchical Table Reconstruction CLI.",
    no_args_is_help=True,
)
console = Console()


class OutputFormat(str, Enum):
    """Supported output serialization formats for CLI parsing."""

    JSON = "json"
    MD = "md"
    ALL = "all"


def _collect_inputs(input_path: Path) -> list[Path]:
    """Resolves a single file or directory into a sorted list of supported documents."""
    if not input_path.exists():
        raise typer.BadParameter(f"Input path does not exist: {input_path}")
    if input_path.is_file():
        if input_path.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise typer.BadParameter(
                f"Unsupported file extension '{input_path.suffix}'. "
                f"Allowed: {sorted(ALLOWED_EXTENSIONS)}"
            )
        return [input_path]

    files = sorted(
        p
        for p in input_path.iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
    )
    if not files:
        raise typer.BadParameter(
            f"No supported document files found in directory: {input_path}"
        )
    return files


def _build_pipeline(
    dpi: int,
    conf: float,
    lang: str,
    use_native_pdf_text: bool,
) -> DocuLatticePipeline:
    """Factory wrapper around DocuLatticePipeline for clean CLI testability."""
    return DocuLatticePipeline(
        dpi=dpi,
        layout_conf_threshold=conf,
        ocr_lang=lang,
        use_native_pdf_text=use_native_pdf_text,
        lazy_ocr=use_native_pdf_text,
    )


@app.command("parse")
def parse_command(
    input_path: Path = typer.Argument(
        ...,
        help="Path to a PDF/image file or a directory of documents.",
    ),
    output_dir: Path = typer.Option(
        Path("outputs"),
        "--output-dir",
        "-o",
        help="Directory where JSON, Markdown, figures, and overlays are saved.",
    ),
    fmt: OutputFormat = typer.Option(
        OutputFormat.ALL,
        "--format",
        "-f",
        help="Output format to write: json, md, or all.",
    ),
    dpi: int = typer.Option(200, "--dpi", help="PDF rasterization resolution (DPI)."),
    pages: Optional[str] = typer.Option(
        None,
        "--pages",
        "-p",
        help="Optional 1-indexed page selection (e.g. '1-3,5').",
    ),
    conf: float = typer.Option(
        0.35,
        "--conf",
        help="Layout detector confidence threshold in [0.0, 1.0].",
    ),
    lang: str = typer.Option("en", "--lang", help="PaddleOCR language code."),
    save_figures: bool = typer.Option(
        True,
        "--save-figures/--no-save-figures",
        help="Export cropped 'Picture' blocks as PNG files.",
    ),
    visualize: bool = typer.Option(
        False,
        "--visualize/--no-visualize",
        help="Save annotated reading-order layout overlay images.",
    ),
    use_native_pdf_text: bool = typer.Option(
        True,
        "--native-pdf-text/--no-native-pdf-text",
        help="Use PyMuPDF embedded text spans when parsing born-digital PDFs.",
    ),
) -> None:
    """Parses one or more documents into structured JSON and/or Markdown."""
    targets = _collect_inputs(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline = _build_pipeline(
        dpi=dpi,
        conf=conf,
        lang=lang,
        use_native_pdf_text=use_native_pdf_text,
    )

    summary = Table(title="DocuLattice Parse Summary")
    summary.add_column("Document", style="cyan")
    summary.add_column("Pages", justify="right")
    summary.add_column("Blocks", justify="right")
    summary.add_column("Tables", justify="right")
    summary.add_column("Artifacts", style="green")

    try:
        for doc_path in targets:
            doc_out_dir = output_dir / doc_path.stem if len(targets) > 1 else output_dir
            doc_out_dir.mkdir(parents=True, exist_ok=True)
            figures_dir = (doc_out_dir / "figures") if save_figures else None

            schema = pipeline.process_file(
                file_path=doc_path,
                original_filename=doc_path.name,
                page_range=pages,
                figures_dir=figures_dir,
            )

            written: list[str] = []
            if fmt in {OutputFormat.JSON, OutputFormat.ALL}:
                json_path = doc_out_dir / f"{doc_path.stem}.json"
                schema.save(json_path)
                written.append(json_path.name)

            if fmt in {OutputFormat.MD, OutputFormat.ALL}:
                md_path = doc_out_dir / f"{doc_path.stem}.md"
                md_path.write_text(schema.full_markdown, encoding="utf-8")
                written.append(md_path.name)

            if visualize:
                loaded_pages = load_document(doc_path, dpi=dpi)
                if pages is not None:
                    selected = set(parse_page_range(pages, len(loaded_pages)))
                    loaded_pages = [p for p in loaded_pages if p.page_num in selected]
                raw_blocks = pipeline.detector.detect_document(
                    loaded_pages, batch_size=pipeline.batch_size
                )
                ordered_blocks = pipeline.sorter.sort_document(
                    raw_blocks, page_dpis={p.page_num: p.dpi for p in loaded_pages}
                )
                for page_img in loaded_pages:
                    overlay = draw_layout_boxes(
                        page_img, ordered_blocks.get(page_img.page_num, [])
                    )
                    vis_path = doc_out_dir / f"{doc_path.stem}_page_{page_img.page_num}_layout.png"
                    cv2.imwrite(str(vis_path), overlay)
                    written.append(vis_path.name)

            total_blocks = sum(len(p.blocks) for p in schema.pages)
            total_tables = sum(
                1 for p in schema.pages for b in p.blocks if b.label == "Table"
            )
            summary.add_row(
                doc_path.name,
                str(schema.total_pages),
                str(total_blocks),
                str(total_tables),
                ", ".join(written) if written else "-",
            )
    finally:
        pipeline.shutdown()

    console.print(summary)


@app.command("eval-teds")
def eval_teds_command(
    pred_html: Path = typer.Argument(..., exists=True, help="Predicted HTML table file."),
    gt_html: Path = typer.Argument(..., exists=True, help="Ground-truth HTML table file."),
    structure_only: bool = typer.Option(
        False,
        "--structure-only",
        "-s",
        help="Ignore cell text and evaluate pure DOM structure (S-TEDS).",
    ),
) -> None:
    """Computes TEDS similarity score between two HTML table files."""
    pred_content = pred_html.read_text(encoding="utf-8")
    gt_content = gt_html.read_text(encoding="utf-8")
    evaluator = TEDSEvaluator(structure_only=structure_only)
    score = evaluator.score(pred_content, gt_content)
    metric_name = "S-TEDS" if structure_only else "TEDS"
    console.print(f"{metric_name}: [bold green]{score:.6f}[/bold green]")


if __name__ == "__main__":
    app()
