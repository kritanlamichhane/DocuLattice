from dataclasses import replace
import logging
from typing import Sequence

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
    ) -> None:
        """Initializes the reading-order sorter.

        Args:
            x_gap_threshold: Minimum horizontal whitespace valley width (in pixels)
                required to trigger a vertical column split.
            y_gap_threshold: Minimum vertical whitespace valley height (in pixels)
                required to trigger a horizontal band split.
            isolate_headers_footers: If True, places 'Page-header' blocks at the
                beginning and 'Page-footer' blocks at the end of the page sequence.
        """
        if x_gap_threshold < 0 or y_gap_threshold < 0:
            raise ValueError("Gap thresholds must be non-negative integers.")

        self.x_gap_threshold = x_gap_threshold
        self.y_gap_threshold = y_gap_threshold
        self.isolate_headers_footers = isolate_headers_footers

    def sort_page(self, blocks: Sequence[LayoutBlock]) -> list[LayoutBlock]:
        """Orders layout blocks on a single page into natural reading sequence.

        Args:
            blocks: Unordered sequence of LayoutBlock detections for one page.

        Returns:
            Ordered list of LayoutBlock instances with updated sequential block_ids.
        """
        if not blocks:
            return []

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
            ordered_body = self._recursive_xy_cut(body)
            combined = headers + ordered_body + footers
        else:
            combined = self._recursive_xy_cut(list(blocks))

        # Re-index block_id to reflect deterministic reading order (0 .. N-1)
        return [replace(block, block_id=idx) for idx, block in enumerate(combined)]

    def sort_document(
        self, document_blocks: dict[int, Sequence[LayoutBlock]]
    ) -> dict[int, list[LayoutBlock]]:
        """Applies reading-order reconstruction across all pages of a document.

        Args:
            document_blocks: Mapping of 1-indexed page numbers to page blocks.

        Returns:
            Mapping of 1-indexed page numbers to reading-ordered LayoutBlocks.
        """
        return {
            page_num: self.sort_page(blocks)
            for page_num, blocks in sorted(document_blocks.items())
        }

    def _recursive_xy_cut(self, blocks: list[LayoutBlock]) -> list[LayoutBlock]:
        """Recursively partitions blocks along horizontal and vertical whitespace valleys.

        Args:
            blocks: Subset of LayoutBlocks within the current spatial partition.

        Returns:
            Pre-order depth-first traversal of partitioned blocks.
        """
        if len(blocks) <= 1:
            return blocks

        # Step 1: Attempt horizontal partitioning (Y-Cut) into top-to-bottom bands
        y_partitions = self._partition_along_y(blocks)
        if len(y_partitions) > 1:
            ordered: list[LayoutBlock] = []
            for partition in y_partitions:
                ordered.extend(self._recursive_xy_cut(partition))
            return ordered

        # Step 2: Attempt vertical partitioning (X-Cut) into left-to-right columns
        x_partitions = self._partition_along_x(blocks)
        if len(x_partitions) > 1:
            ordered = []
            for partition in x_partitions:
                ordered.extend(self._recursive_xy_cut(partition))
            return ordered

        # Step 3: Base case (indivisible cluster) -> lexicographical top-to-bottom, left-to-right
        return sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0]))

    def _partition_along_y(self, blocks: list[LayoutBlock]) -> list[list[LayoutBlock]]:
        """Splits blocks into horizontal bands separated by vertical gaps > y_gap_threshold."""
        y_sorted = sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0]))
        partitions: list[list[LayoutBlock]] = [[y_sorted[0]]]
        current_max_y2 = y_sorted[0].bbox[3]

        for block in y_sorted[1:]:
            if block.bbox[1] - current_max_y2 > self.y_gap_threshold:
                partitions.append([block])
            else:
                partitions[-1].append(block)
            current_max_y2 = max(current_max_y2, block.bbox[3])

        return partitions

    def _partition_along_x(self, blocks: list[LayoutBlock]) -> list[list[LayoutBlock]]:
        """Splits blocks into vertical columns separated by horizontal gaps > x_gap_threshold."""
        x_sorted = sorted(blocks, key=lambda b: (b.bbox[0], b.bbox[1]))
        partitions: list[list[LayoutBlock]] = [[x_sorted[0]]]
        current_max_x2 = x_sorted[0].bbox[2]

        for block in x_sorted[1:]:
            if block.bbox[0] - current_max_x2 > self.x_gap_threshold:
                partitions.append([block])
            else:
                partitions[-1].append(block)
            current_max_x2 = max(current_max_x2, block.bbox[2])

        return partitions