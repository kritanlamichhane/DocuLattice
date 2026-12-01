from src.layout.pdf_loader import load_document

if __name__ == "__main__":
  pages = load_document("data/sample.pdf", dpi=200)
  print(f"Loaded {len(pages)} pages successfully.")
  for p in pages:
    print(f"  Page {p.page_num}: {p.width}x{p.height} px @ {p.dpi} DPI")