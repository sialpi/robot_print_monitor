from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class MonitorConfig:
    # Video source
    camera_index: int = 0
    video_path: str = ""
    analysis_fps: float = 3.0
    analysis_width: int = 960

    # ROI and bed calibration on resized analysis frame
    roi_x: int = 0
    roi_y: int = 0
    roi_w: int = 0
    roi_h: int = 0
    bed_y: int = 0

    # UI / visualization
    show_overlay: bool = True
    show_hud: bool = True
    overlay_alpha: float = 0.32
    compact_hud: bool = True

    # Defect thresholds
    spaghetti_threshold: float = 0.42
    detachment_threshold: float = 0.35
    void_threshold: float = 0.25
    collision_threshold: float = 0.55
    stripes_threshold: float = 0.45
    vibration_threshold: float = 0.50
    global_alert_threshold: float = 0.70
    global_warning_threshold: float = 0.45

    # Hysteresis / anti-flicker
    consecutive_frames_to_alert: int = 3
    warning_enter_frames: int = 2
    ok_exit_frames: int = 5
    alert_exit_frames: int = 4

    # Classical vision
    motion_occlusion_threshold: int = 22
    head_ignore_dilate: int = 35
    stable_learning_rate: float = 0.03
    stable_min_area: int = 1500

    # Ignore non-print clutter in a real workshop.
    ignore_person_and_common_objects: bool = True
    object_ignore_dilate: int = 18

    # YOLO optional. Supports detection or segmentation .pt models.
    use_yolo: bool = False
    yolo_model_path: str = "models/yolo11n.pt"
    yolo_imgsz: int = 512
    yolo_conf: float = 0.35
    yolo_device: str = "cpu"  # cpu, 0, cuda:0
    yolo_every_n_frames: int = 3
    yolo_use_segmentation_masks: bool = True

    # Logging / history
    log_ok_frames: bool = False
    log_alerts_only: bool = True
    log_path: str = "logs/events.jsonl"
    history_csv_path: str = "logs/history.csv"
    save_alert_frames: bool = True
    alert_frames_dir: str = "logs/alert_frames"
    min_seconds_between_alert_frames: float = 5.0
    save_every_n_seconds: float = 0.0

    # Camera robustness
    camera_reconnect: bool = True
    camera_reconnect_seconds: float = 2.0

    # Automatic actions. Keep disabled until integrated with printer safety layer.
    sound_alarm: bool = False
    webhook_enabled: bool = False
    webhook_url: str = ""
    mqtt_enabled: bool = False
    mqtt_host: str = "localhost"
    mqtt_port: int = 1883
    mqtt_topic: str = "robot_printer/alerts"
    pause_command_enabled: bool = False
    pause_command: str = ""
    min_seconds_between_actions: float = 20.0


def load_config(path: str | Path) -> MonitorConfig:
    p = Path(path)
    if not p.exists():
        return MonitorConfig()
    data = json.loads(p.read_text(encoding="utf-8"))
    valid = {f.name for f in MonitorConfig.__dataclass_fields__.values()}
    clean = {k: v for k, v in data.items() if k in valid}
    return MonitorConfig(**clean)


def save_config(cfg: MonitorConfig, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
