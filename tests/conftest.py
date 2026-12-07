import os
from pathlib import Path
import tempfile

# Ensure Ultralytics writes settings to a writable temp directory during tests
if "YOLO_CONFIG_DIR" not in os.environ:
    yolo_tmp = Path(tempfile.gettempdir()) / "doculattice_ultralytics_test"
    yolo_tmp.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(yolo_tmp)
