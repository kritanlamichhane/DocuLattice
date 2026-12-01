import cv2
from src.layout.pdf_loader import load_document
from src.layout.detector import DocumentLayoutDetector
from src.layout.visualizer import draw_layout_boxes

if __name__ == "__main__":
    pages = load_document("data/sample.pdf", dpi=200)
    detector = DocumentLayoutDetector(conf_threshold=0.35)
    print(f"Running Stage 1 inference on device: {detector.device} (FP16={detector.use_half})")

    blocks = detector.detect_page(pages[0])
    print(f"Page 1: Detected {len(blocks)} layout regions.")
    for b in blocks:
        print(f"  [{b.block_id:02d}] {b.label:<15} conf={b.confidence:.2f} bbox={b.bbox}")

    annotated = draw_layout_boxes(pages[0], blocks)
    cv2.imwrite("data/stage1_output.png", annotated)
    detector.release()
    print("Saved visual result to data/stage1_output.png")