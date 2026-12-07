from dataclasses import dataclass
import logging
from typing import Optional

from huggingface_hub import hf_hub_download
import numpy as np
import torch
from ultralytics import YOLO

from src.layout.pdf_loader import PageImage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LayoutBlock:
  """Represents a localized semantic region within a document page.

  Attributes:
      block_id: Unique sequential identifier within the page.
      page_num: 1-indexed page number from the source document.
      label: Predicted semantic class name (e.g., 'Text', 'Table', 'Formula').
      confidence: Model detection confidence score in [0.0, 1.0].
      bbox: Absolute pixel bounding box coordinates (x1, y1, x2, y2).
      norm_bbox: Resolution-independent coordinates normalized to [0.0, 1.0]^2.
  """

  block_id: int
  page_num: int
  label: str
  confidence: float
  bbox: tuple[int, int, int, int]
  norm_bbox: tuple[float, float, float, float]

  @property
  def area(self) -> int:
    """Computes the bounding box area in square pixels."""
    return max(0, self.bbox[2] - self.bbox[0]) * max(
        0, self.bbox[3] - self.bbox[1]
    )

  def crop(self, page_image: np.ndarray, padding: int = 0) -> np.ndarray:
    """Extracts the region of interest (ROI) from the source page image.

    Args:
        page_image: Full page BGR image array of shape (H, W, 3).
        padding: Optional pixel margin added around each bounding edge.

    Returns:
        A contiguous BGR image crop corresponding to the bounding box.
    """
    height, width = page_image.shape[:2]
    x1 = max(0, self.bbox[0] - padding)
    y1 = max(0, self.bbox[1] - padding)
    x2 = min(width, self.bbox[2] + padding)
    y2 = min(height, self.bbox[3] + padding)
    return page_image[y1:y2, x1:x2].copy()


class DocumentLayoutDetector:
  """Performs document layout segmentation using object detection backbones.

  Supports automatic device resolution, half-precision (FP16) acceleration on
  CUDA devices, and deterministic bounding-box clamping and normalization.
  """

  def __init__(
      self,
      repo_id: str = "Armaggheddon/yolo11-document-layout",
      filename: str = "yolo11n_doc_layout.pt",
      conf_threshold: float = 0.35,
      iou_threshold: float = 0.45,
      imgsz: int = 1280,
      device: Optional[str] = None,
      cache_dir: str = "models",
  ) -> None:
    """Initializes the layout detector and loads model weights.

    Args:
        repo_id: Hugging Face Hub repository identifier containing model
          weights.
        filename: Checkpoint filename within the repository.
        conf_threshold: Minimum confidence threshold for retaining detections.
        iou_threshold: Intersection-over-Union threshold for Non-Maximum
          Suppression.
        imgsz: Inference input resolution (longest edge in pixels).
        device: Target compute device (e.g., 'cuda:0', 'cpu'). Defaults to
          auto-detection.
        cache_dir: Local directory for caching downloaded model artifacts.
    """
    self.conf_threshold = conf_threshold
    self.iou_threshold = iou_threshold
    self.imgsz = imgsz
    self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    self.use_half = self.device.startswith("cuda")

    logger.info(
        "Loading layout detection weights '%s/%s' on device='%s' (fp16=%s)",
        repo_id,
        filename,
        self.device,
        self.use_half,
    )
    model_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        cache_dir=cache_dir,
    )
    self.model = YOLO(model_path)

  def detect_page(self, page: PageImage) -> list[LayoutBlock]:
    """Detects and classifies semantic layout regions on a single page.

    Args:
        page: Normalized PageImage instance produced by the ingestion stage.

    Returns:
        List of localized LayoutBlock instances for the given page.
    """
    results = self.model.predict(
        source=page.image,
        imgsz=self.imgsz,
        conf=self.conf_threshold,
        iou=self.iou_threshold,
        agnostic_nms=True,
        device=self.device,
        half=self.use_half,
        verbose=False,
    )[0]

    if results.boxes is None:
      return []

    return self._extract_blocks(results, page)

  def _extract_blocks(self, results, page: PageImage) -> list[LayoutBlock]:
    """Converts raw Ultralytics prediction boxes into clamped LayoutBlock objects."""
    if results.boxes is None:
      return []

    blocks: list[LayoutBlock] = []
    for idx, box in enumerate(results.boxes):
      raw_x1, raw_y1, raw_x2, raw_y2 = map(int, box.xyxy[0].tolist())
      cls_id = int(box.cls[0].item())
      label = str(self.model.names[cls_id])
      conf = float(box.conf[0].item())

      x1 = max(0, min(raw_x1, page.width))
      y1 = max(0, min(raw_y1, page.height))
      x2 = max(0, min(raw_x2, page.width))
      y2 = max(0, min(raw_y2, page.height))

      norm_bbox = (
          round(x1 / page.width, 6),
          round(y1 / page.height, 6),
          round(x2 / page.width, 6),
          round(y2 / page.height, 6),
      )

      blocks.append(
          LayoutBlock(
              block_id=idx,
              page_num=page.page_num,
              label=label,
              confidence=conf,
              bbox=(x1, y1, x2, y2),
              norm_bbox=norm_bbox,
          )
      )

    return blocks

  def detect_document(
      self, pages: list[PageImage], batch_size: int = 4
  ) -> dict[int, list[LayoutBlock]]:
    """Runs batched layout detection across all pages of a document.

    Pages sharing identical (height, width) dimensions are grouped into
    mini-batches for higher GPU throughput.

    Args:
        pages: Ordered list of PageImage objects.
        batch_size: Maximum number of same-sized pages per inference batch.

    Returns:
        Dictionary mapping 1-indexed page numbers to their detected
        LayoutBlocks.
    """
    if not pages:
      return {}

    detected: dict[int, list[LayoutBlock]] = {}
    grouped: dict[tuple[int, int], list[PageImage]] = {}
    for page in pages:
      grouped.setdefault((page.height, page.width), []).append(page)

    step = max(1, batch_size)
    for group_pages in grouped.values():
      for i in range(0, len(group_pages), step):
        batch = group_pages[i : i + step]
        if len(batch) == 1:
          detected[batch[0].page_num] = self.detect_page(batch[0])
          continue

        results_list = self.model.predict(
            source=[p.image for p in batch],
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            agnostic_nms=True,
            device=self.device,
            half=self.use_half,
            verbose=False,
        )
        for page, res in zip(batch, results_list):
          detected[page.page_num] = self._extract_blocks(res, page)

    return {page.page_num: detected[page.page_num] for page in pages}

  def release(self) -> None:
    """Releases model references and clears cached device memory."""
    if hasattr(self, "model"):
      del self.model
    if torch.cuda.is_available():
      torch.cuda.empty_cache()