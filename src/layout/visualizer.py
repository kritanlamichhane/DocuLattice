import cv2
import numpy as np

from src.layout.detector import LayoutBlock
from src.layout.pdf_loader import PageImage

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "Title": (0, 140, 255),
    "Section-header": (0, 200, 255),
    "Text": (60, 180, 75),
    "List-item": (180, 130, 70),
    "Table": (230, 50, 240),
    "Picture": (255, 120, 0),
    "Caption": (200, 200, 0),
    "Formula": (0, 0, 230),
    "Footnote": (150, 150, 150),
    "Page-header": (180, 180, 180),
    "Page-footer": (180, 180, 180),
}


def draw_layout_boxes(
    page: PageImage, blocks: list[LayoutBlock]
) -> np.ndarray:
  """Renders semantic bounding boxes and class annotations onto a page image.

  Args:
      page: Source PageImage instance.
      blocks: Detected LayoutBlock predictions to overlay.

  Returns:
      Annotated BGR image array.
  """
  canvas = page.image.copy()

  for block in blocks:
    x1, y1, x2, y2 = block.bbox
    color = CLASS_COLORS.get(block.label, (0, 220, 0))

    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    tag = f"#{block.block_id} {block.label} ({block.confidence:.2f})"
    (text_w, text_h), _ = cv2.getTextSize(
        tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    )

    label_y = max(y1, text_h + 6)
    cv2.rectangle(
        canvas, (x1, label_y - text_h - 6), (x1 + text_w + 6, label_y), color, -1
    )
    cv2.putText(
        canvas,
        tag,
        (x1 + 3, label_y - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

  return canvas