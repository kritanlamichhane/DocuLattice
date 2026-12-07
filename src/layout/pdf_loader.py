from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np
import pymupdf  # PyMuPDF (fitz)


@dataclass(frozen=True)
class NativeWord:
  """Word token extracted directly from a born-digital PDF text layer."""

  text: str
  bbox: tuple[int, int, int, int]
  block_no: int = 0
  line_no: int = 0


@dataclass
class PageImage:
  page_num: int  # 1-indexed page number
  image: np.ndarray  # BGR OpenCV image (H, W, 3)
  width: int
  height: int
  dpi: int
  native_words: list[NativeWord] = field(default_factory=list)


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
    native_words: list[NativeWord] = []
    for raw_word in page.get_text("words"):
      wx0, wy0, wx1, wy1, word_text, block_no, line_no, _ = raw_word
      cleaned = str(word_text).strip()
      if not cleaned:
        continue
      px1 = max(0, min(int(round(wx0 * zoom)), pix.width))
      py1 = max(0, min(int(round(wy0 * zoom)), pix.height))
      px2 = max(px1 + 1, min(int(round(wx1 * zoom)), pix.width))
      py2 = max(py1 + 1, min(int(round(wy1 * zoom)), pix.height))
      native_words.append(
          NativeWord(
              text=cleaned,
              bbox=(px1, py1, px2, py2),
              block_no=int(block_no),
              line_no=int(line_no),
          )
      )

    pages.append(
        PageImage(
            page_num=idx,
            image=img_bgr,
            width=pix.width,
            height=pix.height,
            dpi=dpi,
            native_words=native_words,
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