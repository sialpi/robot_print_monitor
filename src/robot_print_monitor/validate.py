from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional

import cv2

from .config import load_config
from .engine import PrintMonitorEngine

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def validate_video(path: Path, cfg_path: str, output_dir: Path):
    cfg = load_config(cfg_path)
    cfg.video_path = str(path)
    cfg.log_ok_frames = False
    cfg.log_alerts_only = True
    cfg.history_csv_path = str(output_dir / f"{path.stem}_history.csv")
    cfg.log_path = str(output_dir / f"{path.stem}_events.jsonl")
    cfg.alert_frames_dir = str(output_dir / "frames" / path.stem)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"video": str(path), "status": "ERROR", "first_alert_sec": "", "max_risk": 0.0, "message": "cannot open"}

    engine = PrintMonitorEngine(cfg)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(fps / max(0.2, cfg.analysis_fps)))
    frame_i = 0
    max_risk = 0.0
    first_alert_sec = ""
    first_message = ""

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_i % step != 0:
            frame_i += 1
            continue
        res, _ = engine.analyze(frame)
        max_risk = max(max_risk, res.global_risk)
        if res.status == "ALERT" and first_alert_sec == "":
            first_alert_sec = f"{frame_i / fps:.2f}"
            first_message = res.message
        frame_i += 1
    cap.release()
    return {
        "video": str(path),
        "status": "DETECTED" if first_alert_sec else "NO_ALERT",
        "first_alert_sec": first_alert_sec,
        "max_risk": f"{max_risk:.3f}",
        "message": first_message,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate monitor on recorded videos")
    parser.add_argument("--videos", required=True, help="Directory or single video file")
    parser.add_argument("--config", default="config/default_config.json")
    parser.add_argument("--output", default="logs/validation")
    args = parser.parse_args(argv)

    inp = Path(args.videos)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    videos = [inp] if inp.is_file() else sorted(p for p in inp.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    rows = []
    for video in videos:
        row = validate_video(video, args.config, out)
        rows.append(row)
        print(f"{Path(row['video']).name:35} {row['status']:10} first={row['first_alert_sec'] or '-':>8} max_risk={row['max_risk']} {row['message']}")

    report = out / "report.csv"
    with report.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["video", "status", "first_alert_sec", "max_risk", "message"])
        writer.writeheader(); writer.writerows(rows)
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
