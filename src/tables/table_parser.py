from dataclasses import dataclass, field
import html
import logging
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, TableTransformerForObjectDetection

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WordToken:
    """Represents a single recognized word and its crop-relative bounding box."""

    text: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) relative to table crop


@dataclass(frozen=True)
class TableCell:
    """Represents a reconstructed cell within a logical table grid."""

    row_start: int
    col_start: int
    row_span: int
    col_span: int
    text: str
    is_header: bool = False
    bbox: Optional[tuple[int, int, int, int]] = None


@dataclass
class ParsedTable:
    """Structured representation of a parsed table block."""

    num_rows: int
    num_cols: int
    cells: list[TableCell] = field(default_factory=list)
    html: str = ""
    grid: list[list[str]] = field(default_factory=list)


class TableStructureParser:
    """Reconstructs hierarchical table structures and merged cells from cropped table images.

    Combines Microsoft's Table Transformer (TATR) structural bounding-box detection
    with bipartite Intersection-over-Word-Area token assignment to emit valid HTML
    DOM tables preserving rowspan and colspan attributes.
    """

    def __init__(
        self,
        model_id: str = "microsoft/table-transformer-structure-recognition",
        conf_threshold: float = 0.60,
        word_overlap_threshold: float = 0.50,
        device: Optional[str] = None,
        cache_dir: str = "models",
    ) -> None:
        """Initializes the Table Transformer processor and detection model.

        Args:
            model_id: Hugging Face Hub model identifier for table structure recognition.
            conf_threshold: Minimum confidence score for retaining structural boxes.
            word_overlap_threshold: Minimum Intersection-over-Word-Area ratio required
                to assign an OCR word token to a grid cell.
            device: Target compute device (e.g., 'cuda:0', 'cpu'). Defaults to auto-detection.
            cache_dir: Local directory for caching downloaded model weights.
        """
        self.conf_threshold = conf_threshold
        self.word_overlap_threshold = word_overlap_threshold
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32

        logger.info(
            "Loading table structure model '%s' on device='%s' (dtype=%s)",
            model_id,
            self.device,
            self.dtype,
        )
        self.processor = AutoImageProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        self.model = TableTransformerForObjectDetection.from_pretrained(
            model_id,
            cache_dir=cache_dir,
            torch_dtype=self.dtype,
        ).to(self.device)
        self.model.eval()

    def parse(self, table_crop: np.ndarray, word_tokens: list[WordToken]) -> ParsedTable:
        """Parses a cropped table image and its OCR word tokens into HTML and grid structures.

        Args:
            table_crop: BGR image crop corresponding to a detected 'Table' LayoutBlock.
            word_tokens: OCR WordToken instances whose coordinates are relative to table_crop.

        Returns:
            ParsedTable containing reconstructed HTML, 2D text grid, and cell metadata.
        """
        if table_crop.size == 0:
            return ParsedTable(num_rows=0, num_cols=0, html="<table></table>")

        rgb_image = Image.fromarray(cv2.cvtColor(table_crop, cv2.COLOR_BGR2RGB))
        inputs = self.processor(images=rgb_image, return_tensors="pt")
        inputs = {
            k: v.to(self.device, dtype=self.dtype) if v.is_floating_point() else v.to(self.device)
            for k, v in inputs.items()
        }

        with torch.no_grad():
            outputs = self.model(**inputs)

        target_sizes = torch.tensor([rgb_image.size[::-1]], device=self.device)
        results = self.processor.post_process_object_detection(
            outputs, threshold=self.conf_threshold, target_sizes=target_sizes
        )[0]

        rows_scored: list[tuple[float, tuple[int, int, int, int]]] = []
        cols_scored: list[tuple[float, tuple[int, int, int, int]]] = []
        header_rows: list[tuple[int, int, int, int]] = []
        spanning_cells: list[tuple[int, int, int, int]] = []

        for score, label_id, box in zip(results["scores"], results["labels"], results["boxes"]):
            label_name = self.model.config.id2label[int(label_id.item())]
            coords = tuple(map(int, box.tolist()))  # (x1, y1, x2, y2)
            conf = float(score.item())

            if label_name == "table row":
                rows_scored.append((conf, coords))
            elif label_name == "table column":
                cols_scored.append((conf, coords))
            elif label_name == "table column header":
                header_rows.append(coords)
            elif label_name in {"table spanning cell", "table projected row header"}:
                spanning_cells.append(coords)

        rows = self._deduplicate_1d_boxes(rows_scored, axis="y", iou_threshold=0.6)
        cols = self._deduplicate_1d_boxes(cols_scored, axis="x", iou_threshold=0.6)

        # Fallback if structure model detects no grid lines
        if not rows or not cols:
            fallback_text = " ".join(
                t.text for t in sorted(word_tokens, key=lambda w: (w.bbox[1], w.bbox[0]))
            )
            escaped = html.escape(fallback_text)
            return ParsedTable(
                num_rows=1 if fallback_text else 0,
                num_cols=1 if fallback_text else 0,
                html=f"<table><tr><td>{escaped}</td></tr></table>" if fallback_text else "<table></table>",
                grid=[[fallback_text]] if fallback_text else [],
            )

        rows.sort(key=lambda b: b[1])
        cols.sort(key=lambda b: b[0])

        return self._assemble_grid(rows, cols, header_rows, spanning_cells, word_tokens)

    def _assemble_grid(
        self,
        rows: list[tuple[int, int, int, int]],
        cols: list[tuple[int, int, int, int]],
        header_rows: list[tuple[int, int, int, int]],
        spanning_cells: list[tuple[int, int, int, int]],
        word_tokens: list[WordToken],
    ) -> ParsedTable:
        """Constructs logical grid cells, resolves merged spans, and serializes to HTML."""
        num_rows = len(rows)
        num_cols = len(cols)

        # Identify which row indices overlap with a detected table column header
        header_row_indices: set[int] = set()
        for r_idx, r_box in enumerate(rows):
            for h_box in header_rows:
                if self._vertical_iou(r_box, h_box) > 0.5:
                    header_row_indices.add(r_idx)

        # Build base atomic cell bounding boxes from row/column intersections
        atomic_boxes: list[list[tuple[int, int, int, int]]] = []
        for r_box in rows:
            row_cells = []
            for c_box in cols:
                row_cells.append((c_box[0], r_box[1], c_box[2], r_box[3]))
            atomic_boxes.append(row_cells)

        # Track occupied grid slots for merged spans: (r, c) -> TableCell | None (covered by span)
        grid_map: dict[tuple[int, int], Optional[tuple[int, int, tuple[int, int, int, int]]]] = {}
        for r in range(num_rows):
            for c in range(num_cols):
                grid_map[(r, c)] = (1, 1, atomic_boxes[r][c])

        # Resolve spanning cells across overlapping atomic grid coordinates
        for span_box in spanning_cells:
            covered_r = [
                r for r in range(num_rows)
                if self._axis_overlap_ratio((rows[r][1], rows[r][3]), (span_box[1], span_box[3])) > 0.5
            ]
            covered_c = [
                c for c in range(num_cols)
                if self._axis_overlap_ratio((cols[c][0], cols[c][2]), (span_box[0], span_box[2])) > 0.5
            ]
            if len(covered_r) > 1 or len(covered_c) > 1:
                r0, r1 = min(covered_r), max(covered_r)
                c0, c1 = min(covered_c), max(covered_c)
                if grid_map.get((r0, c0)) is not None:
                    merged_box = (
                        atomic_boxes[r0][c0][0],
                        atomic_boxes[r0][c0][1],
                        atomic_boxes[r1][c1][2],
                        atomic_boxes[r1][c1][3],
                    )
                    for rr in range(r0, r1 + 1):
                        for cc in range(c0, c1 + 1):
                            grid_map[(rr, cc)] = None
                    grid_map[(r0, c0)] = (r1 - r0 + 1, c1 - c0 + 1, merged_box)

        # Collect active cell descriptors and assign OCR word tokens via Intersection-over-Word-Area
        active_cells: dict[tuple[int, int], tuple[int, int, tuple[int, int, int, int]]] = {
            pos: spec for pos, spec in grid_map.items() if spec is not None
        }
        cell_tokens: dict[tuple[int, int], list[WordToken]] = {pos: [] for pos in active_cells}

        for token in word_tokens:
            best_pos: Optional[tuple[int, int]] = None
            best_ratio = 0.0
            for pos, (_, _, cell_box) in active_cells.items():
                ratio = self._intersection_over_word_area(token.bbox, cell_box)
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_pos = pos

            if best_pos is not None and best_ratio >= self.word_overlap_threshold:
                cell_tokens[best_pos].append(token)

        # Build TableCell objects, 2D matrix, and HTML DOM tree
        parsed_cells: list[TableCell] = []
        dense_grid: list[list[str]] = [["" for _ in range(num_cols)] for _ in range(num_rows)]
        html_rows: list[str] = ["<table>"]
        in_thead = False
        in_tbody = False

        for r in range(num_rows):
            is_hdr = r in header_row_indices
            if is_hdr and not in_thead:
                if in_tbody:
                    html_rows.append("</tbody>")
                    in_tbody = False
                html_rows.append("<thead>")
                in_thead = True
            elif not is_hdr and not in_tbody:
                if in_thead:
                    html_rows.append("</thead>")
                    in_thead = False
                html_rows.append("<tbody>")
                in_tbody = True

            html_rows.append("<tr>")

            for c in range(num_cols):
                spec = grid_map.get((r, c))
                if spec is None:
                    continue  # Covered by an earlier rowspan or colspan

                r_span, c_span, c_box = spec
                tokens = sorted(cell_tokens[(r, c)], key=lambda w: (w.bbox[1] // 10, w.bbox[0]))
                cell_text = " ".join(t.text for t in tokens).strip()

                for rr in range(r, min(num_rows, r + r_span)):
                    for cc in range(c, min(num_cols, c + c_span)):
                        dense_grid[rr][cc] = cell_text

                parsed_cells.append(
                    TableCell(
                        row_start=r,
                        col_start=c,
                        row_span=r_span,
                        col_span=c_span,
                        text=cell_text,
                        is_header=is_hdr,
                        bbox=c_box,
                    )
                )

                tag = "th" if is_hdr else "td"
                attrs = ""
                if r_span > 1:
                    attrs += f' rowspan="{r_span}"'
                if c_span > 1:
                    attrs += f' colspan="{c_span}"'
                html_rows.append(f"<{tag}{attrs}>{html.escape(cell_text)}</{tag}>")

            html_rows.append("</tr>")

        if in_thead:
            html_rows.append("</thead>")
        if in_tbody:
            html_rows.append("</tbody>")
        html_rows.append("</table>")
        return ParsedTable(
            num_rows=num_rows,
            num_cols=num_cols,
            cells=parsed_cells,
            html="".join(html_rows),
            grid=dense_grid,
        )

    @staticmethod
    def _intersection_over_word_area(
        word_box: tuple[int, int, int, int], cell_box: tuple[int, int, int, int]
    ) -> float:
        """Computes Area(word ∩ cell) / Area(word) for geometric token assignment."""
        wx1, wy1, wx2, wy2 = word_box
        cx1, cy1, cx2, cy2 = cell_box

        word_area = max(0, wx2 - wx1) * max(0, wy2 - wy1)
        if word_area == 0:
            return 0.0

        inter_x1 = max(wx1, cx1)
        inter_y1 = max(wy1, cy1)
        inter_x2 = min(wx2, cx2)
        inter_y2 = min(wy2, cy2)

        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        return inter_area / word_area

    @staticmethod
    def _axis_overlap_ratio(seg_a: tuple[int, int], seg_b: tuple[int, int]) -> float:
        """Computes 1D intersection length divided by length of seg_a."""
        len_a = max(0, seg_a[1] - seg_a[0])
        if len_a == 0:
            return 0.0
        inter = max(0, min(seg_a[1], seg_b[1]) - max(seg_a[0], seg_b[0]))
        return inter / len_a

    @staticmethod
    def _deduplicate_1d_boxes(
        scored_boxes: list[tuple[float, tuple[int, int, int, int]]],
        axis: str,
        iou_threshold: float = 0.6,
    ) -> list[tuple[int, int, int, int]]:
        """Suppresses overlapping row ('y') or column ('x') detections via 1D IoU NMS."""
        if not scored_boxes:
            return []

        idx_start, idx_end = (1, 3) if axis == "y" else (0, 2)
        ordered = sorted(scored_boxes, key=lambda item: item[0], reverse=True)
        kept: list[tuple[int, int, int, int]] = []

        for _, candidate in ordered:
            c_a, c_b = candidate[idx_start], candidate[idx_end]
            duplicate = False
            for existing in kept:
                e_a, e_b = existing[idx_start], existing[idx_end]
                inter = max(0, min(c_b, e_b) - max(c_a, e_a))
                union = max(c_b, e_b) - min(c_a, e_a)
                if union > 0 and (inter / union) >= iou_threshold:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(candidate)

        return kept

    @staticmethod
    def _vertical_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
        """Computes 1D vertical Intersection-over-Union between two bounding boxes."""
        inter = max(0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
        union = max(box_a[3], box_b[3]) - min(box_a[1], box_b[1])
        return inter / union if union > 0 else 0.0

    def release(self) -> None:
        """Releases model references and clears cached device memory."""
        if hasattr(self, "model"):
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()