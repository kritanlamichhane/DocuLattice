from dataclasses import replace
import logging
from typing import Optional, Sequence

from src.layout.detector import LayoutBlock

logger = logging.getLogger(__name__)

HEADER_FOOTER_LABELS = frozenset({"Page-header", "Page-footer"})


class XYCutReadingOrderSorter:
    """Reconstructs human reading order from unordered 2D layout blocks.

    Implements recursive XY-Cut spatial partitioning over 1D bounding-box
    occupancy profiles, isolating running headers and footers from the main
    multi-column body flow.
    """

    def __init__(
        self,
        x_gap_threshold: int = 25,
        y_gap_threshold: int = 15,
        isolate_headers_footers: bool = True,
        reference_dpi: int = 200,
        scale_with_dpi: bool = True,
    ) -> None:
        """Initializes the reading-order sorter.

        Args:
            x_gap_threshold: Minimum horizontal whitespace valley width (in pixels
                at reference_dpi) required to trigger a vertical column split.
            y_gap_threshold: Minimum vertical whitespace valley height (in pixels
                at reference_dpi) required to trigger a horizontal band split.
            isolate_headers_footers: If True, places 'Page-header' blocks at the
                beginning and 'Page-footer' blocks at the end of the page sequence.
            reference_dpi: Baseline DPI for which gap thresholds are calibrated.
            scale_with_dpi: Whether to scale gap thresholds when page_dpi differs
                from reference_dpi.
        """
        if x_gap_threshold < 0 or y_gap_threshold < 0:
            raise ValueError("Gap thresholds must be non-negative integers.")
        if reference_dpi <= 0:
            raise ValueError("reference_dpi must be a positive integer.")

        self.x_gap_threshold = x_gap_threshold
        self.y_gap_threshold = y_gap_threshold
        self.isolate_headers_footers = isolate_headers_footers
        self.reference_dpi = reference_dpi
        self.scale_with_dpi = scale_with_dpi

    def _effective_thresholds(self, page_dpi: Optional[int]) -> tuple[int, int]:
        """Returns (x_gap, y_gap) scaled to page_dpi when enabled."""
        if not self.scale_with_dpi or page_dpi is None or page_dpi == self.reference_dpi:
            return self.x_gap_threshold, self.y_gap_threshold
        if page_dpi <= 0:
            raise ValueError("page_dpi must be a positive integer.")
        scale = page_dpi / self.reference_dpi
        return int(round(self.x_gap_threshold * scale)), int(round(self.y_gap_threshold * scale))

    def sort_page(
        self, blocks: Sequence[LayoutBlock], page_dpi: Optional[int] = None
    ) -> list[LayoutBlock]:
        """Orders layout blocks on a single page into natural reading sequence.

        Args:
            blocks: Unordered sequence of LayoutBlock detections for one page.
            page_dpi: Optional rendering DPI of the page for threshold scaling.

        Returns:
            Ordered list of LayoutBlock instances with updated sequential block_ids.
        """
        if page_dpi is not None and page_dpi <= 0:
            raise ValueError("page_dpi must be a positive integer.")
        if not blocks:
            return []

        x_gap, y_gap = self._effective_thresholds(page_dpi)

        if self.isolate_headers_footers:
            headers = sorted(
                [b for b in blocks if b.label == "Page-header"],
                key=lambda b: (b.bbox[1], b.bbox[0]),
            )
            footers = sorted(
                [b for b in blocks if b.label == "Page-footer"],
                key=lambda b: (b.bbox[1], b.bbox[0]),
            )
            body = [b for b in blocks if b.label not in HEADER_FOOTER_LABELS]
            ordered_body = self._recursive_xy_cut(body, x_gap=x_gap, y_gap=y_gap)
            combined = headers + ordered_body + footers
        else:
            combined = self._recursive_xy_cut(list(blocks), x_gap=x_gap, y_gap=y_gap)

        # Re-index block_id to reflect deterministic reading order (0 .. N-1)
        return [replace(block, block_id=idx) for idx, block in enumerate(combined)]

    def sort_document(
        self,
        document_blocks: dict[int, Sequence[LayoutBlock]],
        page_dpis: Optional[dict[int, int]] = None,
    ) -> dict[int, list[LayoutBlock]]:
        """Applies reading-order reconstruction across all pages of a document.

        Args:
            document_blocks: Mapping of 1-indexed page numbers to page blocks.
            page_dpis: Optional mapping of page numbers to their rendering DPIs.

        Returns:
            Mapping of 1-indexed page numbers to reading-ordered LayoutBlocks.
        """
        return {
            page_num: self.sort_page(
                blocks, page_dpi=page_dpis.get(page_num) if page_dpis else None
            )
            for page_num, blocks in sorted(document_blocks.items())
        }

    def _recursive_xy_cut(
        self, blocks: list[LayoutBlock], x_gap: int, y_gap: int
    ) -> list[LayoutBlock]:
        """Recursively partitions blocks along horizontal and vertical whitespace valleys.

        Args:
            blocks: Subset of LayoutBlocks within the current spatial partition.
            x_gap: Active horizontal gutter threshold in pixels.
            y_gap: Active vertical band threshold in pixels.

        Returns:
            Pre-order depth-first traversal of partitioned blocks.
        """
        if len(blocks) <= 1:
            return blocks

        # Step 1: Attempt horizontal partitioning (Y-Cut) into top-to-bottom bands
        y_partitions = self._partition_along_y(blocks, y_gap=y_gap)
        if len(y_partitions) > 1:
            ordered: list[LayoutBlock] = []
            for partition in y_partitions:
                ordered.extend(self._recursive_xy_cut(partition, x_gap=x_gap, y_gap=y_gap))
            return ordered

        # Step 2: Attempt vertical partitioning (X-Cut) into left-to-right columns
        x_partitions = self._partition_along_x(blocks, x_gap=x_gap)
        if len(x_partitions) > 1:
            ordered = []
            for partition in x_partitions:
                ordered.extend(self._recursive_xy_cut(partition, x_gap=x_gap, y_gap=y_gap))
            return ordered

        # Step 3: Base case (indivisible cluster) -> lexicographical top-to-bottom, left-to-right
        return sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0]))

    def _partition_along_y(
        self, blocks: list[LayoutBlock], y_gap: int
    ) -> list[list[LayoutBlock]]:
        """Splits blocks into horizontal bands separated by vertical gaps > y_gap."""
        y_sorted = sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0]))
        partitions: list[list[LayoutBlock]] = [[y_sorted[0]]]
        current_max_y2 = y_sorted[0].bbox[3]

        for block in y_sorted[1:]:
            if block.bbox[1] - current_max_y2 > y_gap:
                partitions.append([block])
            else:
                partitions[-1].append(block)
            current_max_y2 = max(current_max_y2, block.bbox[3])

        return partitions

    def _partition_along_x(
        self, blocks: list[LayoutBlock], x_gap: int
    ) -> list[list[LayoutBlock]]:
        """Splits blocks into vertical columns separated by horizontal gaps > x_gap."""
        x_sorted = sorted(blocks, key=lambda b: (b.bbox[0], b.bbox[1]))
        partitions: list[list[LayoutBlock]] = [[x_sorted[0]]]
        current_max_x2 = x_sorted[0].bbox[2]

        for block in x_sorted[1:]:
            if block.bbox[0] - current_max_x2 > x_gap:
                partitions.append([block])
            else:
                partitions[-1].append(block)
            current_max_x2 = max(current_max_x2, block.bbox[2])

        return partitions