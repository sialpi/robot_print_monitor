from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton,
    QSizePolicy, QSpinBox, QTextEdit, QVBoxLayout, QWidget, QComboBox
)

from .config import MonitorConfig, load_config, save_config
from .engine import PrintMonitorEngine
from .results import DetectionResult


def bgr_to_pixmap(frame: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class VideoWorker(QThread):
    frame_ready = Signal(np.ndarray, object)
    error = Signal(str)
    stopped = Signal()

    def __init__(self, cfg: MonitorConfig):
        super().__init__()
        self.cfg = cfg
        self.running = False
        self.engine: Optional[PrintMonitorEngine] = None

    def stop(self) -> None:
        self.running = False

    def run(self) -> None:
        self.running = True
        cap = None
        try:
            source = self.cfg.video_path.strip() if self.cfg.video_path.strip() else self.cfg.camera_index
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                self.error.emit(f"Impossibile aprire sorgente video: {source}")
                return
            self.engine = PrintMonitorEngine(self.cfg)
            interval = 1.0 / max(0.2, self.cfg.analysis_fps)
            last = 0.0
            while self.running:
                ok, frame = cap.read()
                if not ok:
                    if self.cfg.video_path:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    self.error.emit("Frame non disponibile dalla camera.")
                    break
                now = time.time()
                if now - last < interval:
                    self.msleep(5)
                    continue
                last = now
                result, vis = self.engine.analyze(frame)
                self.frame_ready.emit(vis, result)
        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            if cap is not None:
                cap.release()
            self.running = False
            self.stopped.emit()


class MainWindow(QMainWindow):
    def __init__(self, cfg_path: str):
        super().__init__()
        self.cfg_path = cfg_path
        self.cfg = load_config(cfg_path)
        self.worker: Optional[VideoWorker] = None
        self.latest_frame: Optional[np.ndarray] = None
        self.history: List[DetectionResult] = []
        self.setWindowTitle("Robot Print Monitor - AI/CV")
        self.resize(1460, 900)
        self._build_ui()
        self._load_cfg_into_widgets()

    def _build_ui(self) -> None:
        root = QWidget(); self.setCentralWidget(root)
        main = QHBoxLayout(root)
        main.setContentsMargins(10, 10, 10, 10)
        main.setSpacing(12)
        left = QVBoxLayout()
        right_panel = QWidget()
        right_panel.setMinimumWidth(340)
        right_panel.setMaximumWidth(430)
        right = QVBoxLayout(right_panel)
        right.setContentsMargins(0, 0, 0, 0)
        main.addLayout(left, stretch=1)
        main.addWidget(right_panel)

        self.video_label = QLabel("Video non avviato")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 360)
        self.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.video_label.setStyleSheet("background:#111;color:#ddd;border:1px solid #444;")
        left.addWidget(self.video_label, stretch=4)

        self.chart_label = QLabel("Storico punteggi")
        self.chart_label.setAlignment(Qt.AlignCenter)
        self.chart_label.setMinimumHeight(170)
        self.chart_label.setMaximumHeight(220)
        self.chart_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.chart_label.setStyleSheet("background:#151515;color:#ddd;border:1px solid #444;")
        left.addWidget(self.chart_label, stretch=1)

        self.log = QTextEdit(); self.log.setReadOnly(True); self.log.setMaximumHeight(120)
        left.addWidget(self.log)

        source_box = QGroupBox("Sorgente")
        source_layout = QGridLayout(source_box)
        self.camera_index = QSpinBox(); self.camera_index.setRange(0, 20)
        self.video_path = QLineEdit()
        self.browse_btn = QPushButton("Video..."); self.browse_btn.clicked.connect(self._browse_video)
        source_layout.addWidget(QLabel("Camera index"), 0, 0); source_layout.addWidget(self.camera_index, 0, 1)
        source_layout.addWidget(QLabel("Video file"), 1, 0); source_layout.addWidget(self.video_path, 1, 1); source_layout.addWidget(self.browse_btn, 1, 2)
        right.addWidget(source_box)

        perf_box = QGroupBox("Performance / calibrazione")
        perf = QGridLayout(perf_box)
        self.analysis_fps = QDoubleSpinBox(); self.analysis_fps.setRange(0.2, 30); self.analysis_fps.setSingleStep(0.5)
        self.analysis_width = QSpinBox(); self.analysis_width.setRange(240, 3840); self.analysis_width.setSingleStep(80)
        self.roi_x = QSpinBox(); self.roi_x.setRange(0, 9999)
        self.roi_y = QSpinBox(); self.roi_y.setRange(0, 9999)
        self.roi_w = QSpinBox(); self.roi_w.setRange(0, 9999)
        self.roi_h = QSpinBox(); self.roi_h.setRange(0, 9999)
        self.bed_y = QSpinBox(); self.bed_y.setRange(0, 9999)
        for i, (name, widget) in enumerate([
            ("FPS analisi", self.analysis_fps), ("Larghezza", self.analysis_width),
            ("ROI x", self.roi_x), ("ROI y", self.roi_y), ("ROI w", self.roi_w), ("ROI h", self.roi_h), ("bed_y", self.bed_y),
        ]):
            perf.addWidget(QLabel(name), i, 0); perf.addWidget(widget, i, 1)
        self.calib_btn = QPushButton("Calibra ROI/bed da frame")
        self.calib_btn.clicked.connect(self._calibrate_from_current_frame)
        perf.addWidget(self.calib_btn, 7, 0, 1, 2)
        right.addWidget(perf_box)

        model_box = QGroupBox("AI YOLO opzionale")
        model = QGridLayout(model_box)
        self.use_yolo = QCheckBox("Usa YOLO/fine-tuned")
        self.yolo_model_path = QLineEdit()
        self.yolo_browse = QPushButton("Modello..."); self.yolo_browse.clicked.connect(self._browse_model)
        self.yolo_preset = QComboBox()
        self.yolo_preset.addItems(["custom", "yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11n-seg.pt", "yolo11s-seg.pt"])
        self.yolo_preset.currentTextChanged.connect(self._apply_yolo_preset)
        self.yolo_conf = QDoubleSpinBox(); self.yolo_conf.setRange(0.05, 0.95); self.yolo_conf.setSingleStep(0.05)
        self.yolo_imgsz = QSpinBox(); self.yolo_imgsz.setRange(160, 1536); self.yolo_imgsz.setSingleStep(32)
        self.yolo_every = QSpinBox(); self.yolo_every.setRange(1, 60)
        self.yolo_device = QLineEdit()
        self.yolo_masks = QCheckBox("Usa maschere segmentation se presenti")
        model.addWidget(self.use_yolo, 0, 0, 1, 2)
        model.addWidget(QLabel("Preset"), 1, 0); model.addWidget(self.yolo_preset, 1, 1)
        model.addWidget(QLabel("Path"), 2, 0); model.addWidget(self.yolo_model_path, 2, 1); model.addWidget(self.yolo_browse, 2, 2)
        for i, (name, widget) in enumerate([("Conf", self.yolo_conf), ("imgsz", self.yolo_imgsz), ("ogni N frame", self.yolo_every), ("device", self.yolo_device)], start=3):
            model.addWidget(QLabel(name), i, 0); model.addWidget(widget, i, 1)
        model.addWidget(self.yolo_masks, 7, 0, 1, 2)
        right.addWidget(model_box)

        thresholds_box = QGroupBox("Soglie")
        th = QGridLayout(thresholds_box)
        self.spaghetti_th = self._score_spin(); self.detachment_th = self._score_spin(); self.void_th = self._score_spin()
        self.collision_th = self._score_spin(); self.stripes_th = self._score_spin(); self.vibration_th = self._score_spin(); self.global_th = self._score_spin()
        for i, (name, widget) in enumerate([
            ("Spaghetti", self.spaghetti_th), ("Distacco", self.detachment_th), ("Vuoti", self.void_th),
            ("Collisione", self.collision_th), ("Righe", self.stripes_th), ("Vibrazioni", self.vibration_th), ("Globale", self.global_th),
        ]):
            th.addWidget(QLabel(name), i, 0); th.addWidget(widget, i, 1)
        right.addWidget(thresholds_box)

        logging_box = QGroupBox("Log / azioni")
        lg = QGridLayout(logging_box)
        self.log_ok = QCheckBox("Logga anche OK")
        self.alert_only = QCheckBox("Eventi solo alert/warning")
        self.save_frames = QCheckBox("Salva frame alert")
        self.webhook_enabled = QCheckBox("Webhook")
        self.webhook_url = QLineEdit()
        self.mqtt_enabled = QCheckBox("MQTT")
        self.mqtt_host = QLineEdit()
        self.mqtt_topic = QLineEdit()
        self.pause_enabled = QCheckBox("Comando pausa")
        self.pause_command = QLineEdit()
        for i, w in enumerate([self.log_ok, self.alert_only, self.save_frames, self.webhook_enabled, self.mqtt_enabled, self.pause_enabled]):
            lg.addWidget(w, i, 0)
        lg.addWidget(QLabel("Webhook URL"), 3, 1); lg.addWidget(self.webhook_url, 3, 2)
        lg.addWidget(QLabel("MQTT host"), 4, 1); lg.addWidget(self.mqtt_host, 4, 2)
        lg.addWidget(QLabel("MQTT topic"), 5, 1); lg.addWidget(self.mqtt_topic, 5, 2)
        lg.addWidget(QLabel("Pause cmd"), 6, 1); lg.addWidget(self.pause_command, 6, 2)
        right.addWidget(logging_box)

        controls = QHBoxLayout()
        self.start_btn = QPushButton("Avvia"); self.stop_btn = QPushButton("Stop"); self.save_btn = QPushButton("Salva config")
        self.start_btn.clicked.connect(self.start); self.stop_btn.clicked.connect(self.stop); self.save_btn.clicked.connect(self.save_config_from_ui)
        controls.addWidget(self.start_btn); controls.addWidget(self.stop_btn); controls.addWidget(self.save_btn)
        right.addLayout(controls); right.addStretch(1)

    def _score_spin(self) -> QDoubleSpinBox:
        s = QDoubleSpinBox(); s.setRange(0.0, 1.0); s.setSingleStep(0.05); s.setDecimals(2); return s

    def _load_cfg_into_widgets(self) -> None:
        c = self.cfg
        self.camera_index.setValue(c.camera_index); self.video_path.setText(c.video_path)
        self.analysis_fps.setValue(c.analysis_fps); self.analysis_width.setValue(c.analysis_width)
        self.roi_x.setValue(c.roi_x); self.roi_y.setValue(c.roi_y); self.roi_w.setValue(c.roi_w); self.roi_h.setValue(c.roi_h); self.bed_y.setValue(c.bed_y)
        self.use_yolo.setChecked(c.use_yolo); self.yolo_model_path.setText(c.yolo_model_path)
        self.yolo_conf.setValue(c.yolo_conf); self.yolo_imgsz.setValue(c.yolo_imgsz); self.yolo_every.setValue(c.yolo_every_n_frames)
        self.yolo_device.setText(c.yolo_device); self.yolo_masks.setChecked(c.yolo_use_segmentation_masks)
        self.spaghetti_th.setValue(c.spaghetti_threshold); self.detachment_th.setValue(c.detachment_threshold); self.void_th.setValue(c.void_threshold)
        self.collision_th.setValue(c.collision_threshold); self.stripes_th.setValue(c.stripes_threshold); self.vibration_th.setValue(c.vibration_threshold); self.global_th.setValue(c.global_alert_threshold)
        self.log_ok.setChecked(c.log_ok_frames); self.alert_only.setChecked(c.log_alerts_only); self.save_frames.setChecked(c.save_alert_frames)
        self.webhook_enabled.setChecked(c.webhook_enabled); self.webhook_url.setText(c.webhook_url)
        self.mqtt_enabled.setChecked(c.mqtt_enabled); self.mqtt_host.setText(c.mqtt_host); self.mqtt_topic.setText(c.mqtt_topic)
        self.pause_enabled.setChecked(c.pause_command_enabled); self.pause_command.setText(c.pause_command)

    def _cfg_from_ui(self) -> MonitorConfig:
        c = self.cfg
        c.camera_index = self.camera_index.value(); c.video_path = self.video_path.text().strip()
        c.analysis_fps = self.analysis_fps.value(); c.analysis_width = self.analysis_width.value()
        c.roi_x = self.roi_x.value(); c.roi_y = self.roi_y.value(); c.roi_w = self.roi_w.value(); c.roi_h = self.roi_h.value(); c.bed_y = self.bed_y.value()
        c.use_yolo = self.use_yolo.isChecked(); c.yolo_model_path = self.yolo_model_path.text().strip()
        c.yolo_conf = self.yolo_conf.value(); c.yolo_imgsz = self.yolo_imgsz.value(); c.yolo_every_n_frames = self.yolo_every.value()
        c.yolo_device = self.yolo_device.text().strip() or "cpu"; c.yolo_use_segmentation_masks = self.yolo_masks.isChecked()
        c.spaghetti_threshold = self.spaghetti_th.value(); c.detachment_threshold = self.detachment_th.value(); c.void_threshold = self.void_th.value()
        c.collision_threshold = self.collision_th.value(); c.stripes_threshold = self.stripes_th.value(); c.vibration_threshold = self.vibration_th.value(); c.global_alert_threshold = self.global_th.value()
        c.log_ok_frames = self.log_ok.isChecked(); c.log_alerts_only = self.alert_only.isChecked(); c.save_alert_frames = self.save_frames.isChecked()
        c.webhook_enabled = self.webhook_enabled.isChecked(); c.webhook_url = self.webhook_url.text().strip()
        c.mqtt_enabled = self.mqtt_enabled.isChecked(); c.mqtt_host = self.mqtt_host.text().strip() or "localhost"; c.mqtt_topic = self.mqtt_topic.text().strip() or "robot_printer/alerts"
        c.pause_command_enabled = self.pause_enabled.isChecked(); c.pause_command = self.pause_command.text().strip()
        return c

    @Slot()
    def start(self) -> None:
        if self.worker and self.worker.running:
            return
        self.cfg = self._cfg_from_ui()
        self.history.clear()
        self.worker = VideoWorker(self.cfg)
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.error.connect(self.on_error)
        self.worker.stopped.connect(lambda: self.log.append("Monitor fermato."))
        self.worker.start()
        self.log.append("Monitor avviato. Le modifiche al config richiedono riavvio monitor.")

    @Slot()
    def stop(self) -> None:
        if self.worker:
            self.worker.stop(); self.worker.wait(1500)

    @Slot()
    def save_config_from_ui(self) -> None:
        self.cfg = self._cfg_from_ui()
        save_config(self.cfg, self.cfg_path)
        self.log.append(f"Config salvata in {self.cfg_path}")

    @Slot(np.ndarray, object)
    def on_frame(self, frame: np.ndarray, result: DetectionResult) -> None:
        self.latest_frame = frame.copy()
        self._show_video_frame(frame)
        self.history.append(result)
        if len(self.history) > 240:
            self.history = self.history[-240:]
        self._update_chart()
        if result.status != "OK":
            self.log.append(f"{time.strftime('%H:%M:%S')} {result.status}: {result.message}")

    def _show_video_frame(self, frame: np.ndarray) -> None:
        size = self.video_label.contentsRect().size()
        if size.width() <= 1 or size.height() <= 1:
            return
        pix = bgr_to_pixmap(frame).scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)

    @Slot(str)
    def on_error(self, msg: str) -> None:
        QMessageBox.warning(self, "Errore", msg)
        self.log.append(f"ERRORE: {msg}")

    def _update_chart(self) -> None:
        w, h = 900, 170
        img = np.zeros((h, w, 3), dtype=np.uint8); img[:] = (20, 20, 20)
        cv2.rectangle(img, (45, 15), (w - 10, h - 28), (70, 70, 70), 1)
        if len(self.history) < 2:
            self._show_chart_image(img)
            return
        series = [
            ("spag", [r.spaghetti for r in self.history], (0, 180, 255)),
            ("det", [r.detachment for r in self.history], (255, 160, 0)),
            ("void", [r.voids for r in self.history], (180, 180, 255)),
            ("coll", [r.collision for r in self.history], (0, 0, 255)),
            ("line", [r.stripes for r in self.history], (0, 255, 0)),
            ("vib", [r.vibration for r in self.history], (255, 0, 255)),
            ("risk", [r.global_risk for r in self.history], (255, 255, 255)),
        ]
        n = len(self.history)
        def pt(i, val):
            x = int(45 + i * (w - 55) / max(1, n - 1))
            y = int((h - 28) - val * (h - 43))
            return x, y
        for name, vals, color in series:
            pts = np.array([pt(i, float(v)) for i, v in enumerate(vals)], np.int32)
            cv2.polylines(img, [pts], False, color, 1)
        for j, yv in enumerate([0.25, 0.5, 0.75]):
            y = int((h - 28) - yv * (h - 43)); cv2.line(img, (45, y), (w - 10, y), (45, 45, 45), 1); cv2.putText(img, str(yv), (8, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (170, 170, 170), 1)
        x0 = 55
        for name, _, color in series:
            cv2.putText(img, name, (x0, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1); x0 += 58
        self._show_chart_image(img)

    def _show_chart_image(self, img: np.ndarray) -> None:
        size = self.chart_label.contentsRect().size()
        if size.width() > 1 and size.height() > 1:
            self.chart_label.setPixmap(bgr_to_pixmap(img).scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.latest_frame is not None:
            self._show_video_frame(self.latest_frame)
        if self.history:
            self._update_chart()

    def _browse_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Scegli video", "", "Video (*.mp4 *.avi *.mov *.mkv);;Tutti (*)")
        if path: self.video_path.setText(path)

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Scegli modello YOLO", "models", "Modelli (*.pt *.onnx);;Tutti (*)")
        if path: self.yolo_model_path.setText(path)

    def _apply_yolo_preset(self, text: str) -> None:
        if text != "custom":
            self.yolo_model_path.setText(f"models/{text}")
            if "m" in text:
                self.yolo_imgsz.setValue(max(self.yolo_imgsz.value(), 640))
            if "seg" in text:
                self.yolo_masks.setChecked(True)

    def _calibrate_from_current_frame(self) -> None:
        frame = self.latest_frame
        if frame is None:
            QMessageBox.information(self, "Calibrazione", "Avvia prima il monitor per ottenere un frame.")
            return
        tmp = frame.copy()
        QMessageBox.information(self, "Calibrazione", "Seleziona ROI nella finestra OpenCV, poi premi INVIO. Premi C per annullare.")
        rect = cv2.selectROI("Seleziona area stampa", tmp, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow("Seleziona area stampa")
        x, y, w, h = [int(v) for v in rect]
        if w > 0 and h > 0:
            self.roi_x.setValue(x); self.roi_y.setValue(y); self.roi_w.setValue(w); self.roi_h.setValue(h)
            self.bed_y.setValue(max(0, h - 10))
            self.log.append("ROI impostata. Regola bed_y se la linea gialla non coincide col piano.")

    def closeEvent(self, event):
        self.stop(); super().closeEvent(event)


def run_headless(cfg: MonitorConfig) -> int:
    source = cfg.video_path.strip() if cfg.video_path.strip() else cfg.camera_index
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Impossibile aprire sorgente video: {source}", file=sys.stderr)
        return 2
    engine = PrintMonitorEngine(cfg)
    interval = 1.0 / max(0.2, cfg.analysis_fps)
    last = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if cfg.video_path:
                    break
                time.sleep(0.1); continue
            now = time.time()
            if now - last < interval:
                continue
            last = now
            res, _ = engine.analyze(frame)
            if res.status != "OK" or cfg.log_ok_frames:
                print(f"{time.strftime('%H:%M:%S')} {res.status} risk={res.global_risk:.2f} {res.message}")
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default_config.json")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.headless:
        return run_headless(cfg)
    app = QApplication(sys.argv)
    win = MainWindow(args.config)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
