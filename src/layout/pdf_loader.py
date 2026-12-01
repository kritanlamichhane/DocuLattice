from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
import pymupdf  # PyMuPDF (fitz)


@dataclass
class PageImage:
  page_num: int  # 1-indexed page number
  image: np.ndarray  # BGR OpenCV image (H, W, 3)
  width: int
  height: int
  dpi: int


SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}


def load_document(file_path: str | Path, dpi: int = 200) -> list[PageImage]:
  """Ingests a PDF or standalone image file and returns a list of normalized PageImage objects.

  Args:
      file_path: Path to a .pdf or raster image file.
      dpi: Target rendering resolution for PDF pages (200 DPI balances)
  """
  path = Path(file_path)
  if not path.exists():
    raise FileNotFoundError(f"Document not found: {path}")

  ext = path.suffix.lower()

  if ext == ".pdf":
    return _load_pdf(path, dpi=dpi)
  elif ext in SUPPORTED_IMAGE_EXTS:
    return _load_single_image(path, dpi=dpi)
  else:
    raise ValueError(
        f"Unsupported file format '{ext}'. Expected PDF or"
        f" {SUPPORTED_IMAGE_EXTS}."
    )


def _load_pdf(pdf_path: Path, dpi: int) -> list[PageImage]:
  doc = pymupdf.open(str(pdf_path))
  pages: list[PageImage] = []
  zoom = dpi / 72.0  # PyMuPDF base resolution is 72 DPI
  matrix = pymupdf.Matrix(zoom, zoom)

  for idx, page in enumerate(doc, start=1):
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    img_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, 3
    )
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    pages.append(
        PageImage(
            page_num=idx,
            image=img_bgr,
            width=pix.width,
            height=pix.height,
            dpi=dpi,
        )
    )

  doc.close()
  return pages


def _load_single_image(image_path: Path, dpi: int) -> list[PageImage]:
  img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
  if img_bgr is None:
    raise ValueError(f"Failed to decode image: {image_path}")

  h, w = img_bgr.shape[:2]
  return [PageImage(page_num=1, image=img_bgr, width=w, height=h, dpi=dpi)]