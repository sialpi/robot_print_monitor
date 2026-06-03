#!/usr/bin/env bash
set -euo pipefail
mkdir -p models
python - <<'PY'
from ultralytics import YOLO
for name in ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11n-seg.pt", "yolo11s-seg.pt", "yolo11m-seg.pt"]:
    print("downloading/loading", name)
    YOLO(name)
PY
mv -f yolo11*.pt models/ 2>/dev/null || true
