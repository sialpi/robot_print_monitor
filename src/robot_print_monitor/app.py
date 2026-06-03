from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, Slot, QPoint, QRect
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton,
    QSpinBox, QTextEdit, QVBoxLayout, QWidget, QComboBox, QTabWidget, QSlider
)

from .config import MonitorConfig, load_config, save_config
from .engine import PrintMonitorEngine
from .results import DetectionResult


def bgr_to_qimage(frame: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()


def bgr_to_pixmap(frame: np.ndarray) -> QPixmap:
    return QPixmap.fromImage(bgr_to_qimage(frame))


class VideoView(QLabel):
    """Video widget with fit/1x/2x zoom, pan, ROI drag and bed-line click.

    Coordinates are in the currently displayed analysis frame, i.e. the same
    coordinate system used by config ROI/bed_y.
    """

    roi_selected = Signal(int, int, int, int)
    bed_selected = Signal(int)

    def __init__(self):
        super().__init__("Video non avviato")
        self.setAlignment(Qt.AlignCenter)
        self.setMouseTracking(True)
        self.setMinimumSize(640, 420)
        self.setStyleSheet("background:#101010;color:#ddd;border:1px solid #333;")
        self._qimg: Optional[QImage] = None
        self._zoom_mode = "fit"  # fit, 1x, 2x, custom
        self._zoom = 1.0
        self._pan = QPoint(0, 0)
        self._drag_pan = False
        self._calib_roi = False
        self._calib_bed = False
        self._drag_start: Optional[QPoint] = None
        self._drag_now: Optional[QPoint] = None
        self._last_rect = QRect()

    def set_frame(self, frame: np.ndarray) -> None:
        self._qimg = bgr_to_qimage(frame)
        self.update()

    def set_zoom_mode(self, mode: str) -> None:
        self._zoom_mode = mode
        if mode == "fit":
            self._pan = QPoint(0, 0)
        elif mode == "1x":
            self._zoom = 1.0
        elif mode == "2x":
            self._zoom = 2.0
        self.update()

    def reset_view(self) -> None:
        self._zoom_mode = "fit"
        self._zoom = 1.0
        self._pan = QPoint(0, 0)
        self.update()

    def nudge(self, dx: int, dy: int) -> None:
        self._pan += QPoint(dx, dy)
        self.update()

    def enable_roi_calibration(self) -> None:
        self._calib_roi = True
        self._calib_bed = False
        self.setCursor(Qt.CrossCursor)

    def enable_bed_calibration(self) -> None:
        self._calib_bed = True
        self._calib_roi = False
        self.setCursor(Qt.CrossCursor)

    def _display_rect(self) -> QRect:
        if self._qimg is None:
            return QRect(0, 0, self.width(), self.height())
        iw, ih = self._qimg.width(), self._qimg.height()
        if self._zoom_mode == "fit":
            scale = min(self.width() / max(1, iw), self.height() / max(1, ih))
        else:
            scale = self._zoom
        dw, dh = int(iw * scale), int(ih * scale)
        x = (self.width() - dw) // 2 + self._pan.x()
        y = (self.height() - dh) // 2 + self._pan.y()
        return QRect(x, y, dw, dh)

    def _widget_to_image(self, p: QPoint) -> Optional[Tuple[int, int]]:
        if self._qimg is None:
            return None
        r = self._display_rect()
        if not r.contains(p):
            return None
        x = int((p.x() - r.x()) * self._qimg.width() / max(1, r.width()))
        y = int((p.y() - r.y()) * self._qimg.height() / max(1, r.height()))
        return max(0, min(x, self._qimg.width() - 1)), max(0, min(y, self._qimg.height() - 1))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(16, 16, 16))
        if self._qimg is None:
            painter.setPen(QColor(220, 220, 220))
            painter.drawText(self.rect(), Qt.AlignCenter, self.text())
            painter.end()
            return
        r = self._display_rect()
        self._last_rect = r
        painter.drawImage(r, self._qimg)
        painter.setPen(QPen(QColor(90, 90, 90), 1))
        painter.drawRect(r)
        if self._calib_roi and self._drag_start and self._drag_now:
            rr = QRect(self._drag_start, self._drag_now).normalized()
            painter.setPen(QPen(QColor(255, 220, 0), 2))
            painter.drawRect(rr)
        if self._calib_bed and self._drag_now:
            painter.setPen(QPen(QColor(255, 220, 0), 2))
            painter.drawLine(r.x(), self._drag_now.y(), r.x() + r.width(), self._drag_now.y())
        painter.end()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton and self._calib_roi:
            self._drag_start = ev.position().toPoint()
            self._drag_now = self._drag_start
            self.update()
        elif ev.button() == Qt.LeftButton and self._calib_bed:
            self._drag_now = ev.position().toPoint()
            img = self._widget_to_image(self._drag_now)
            if img:
                self.bed_selected.emit(img[1])
            self._calib_bed = False
            self.setCursor(Qt.ArrowCursor)
            self.update()
        elif ev.button() == Qt.MiddleButton or (ev.button() == Qt.LeftButton and ev.modifiers() & Qt.AltModifier):
            self._drag_pan = True
            self._drag_start = ev.position().toPoint()

    def mouseMoveEvent(self, ev):
        p = ev.position().toPoint()
        if self._calib_roi and self._drag_start:
            self._drag_now = p
            self.update()
        elif self._calib_bed:
            self._drag_now = p
            self.update()
        elif self._drag_pan and self._drag_start:
            delta = p - self._drag_start
            self._pan += delta
            self._drag_start = p
            self.update()

    def mouseReleaseEvent(self, ev):
        if self._calib_roi and self._drag_start and ev.button() == Qt.LeftButton:
            self._drag_now = ev.position().toPoint()
            p1 = self._widget_to_image(self._drag_start)
            p2 = self._widget_to_image(self._drag_now)
            if p1 and p2:
                x1, y1 = p1; x2, y2 = p2
                x, y = min(x1, x2), min(y1, y2)
                w, h = abs(x2 - x1), abs(y2 - y1)
                if w > 10 and h > 10:
                    self.roi_selected.emit(x, y, w, h)
            self._calib_roi = False
            self._drag_start = None
            self._drag_now = None
            self.setCursor(Qt.ArrowCursor)
            self.update()
        self._drag_pan = False

    def wheelEvent(self, ev):
        self._zoom_mode = "custom"
        factor = 1.15 if ev.angleDelta().y() > 0 else 1 / 1.15
        self._zoom = max(0.25, min(6.0, self._zoom * factor))
        self.update()


class VideoWorker(QThread):
    frame_ready = Signal(np.ndarray, object, float)
    error = Signal(str)
    info = Signal(str)
    stopped = Signal()

    def __init__(self, cfg: MonitorConfig):
        super().__init__()
        self.cfg = cfg
        self.running = False
        self.engine: Optional[PrintMonitorEngine] = None

    def stop(self) -> None:
        self.running = False

    def _open_capture(self):
        source = self.cfg.video_path.strip() if self.cfg.video_path.strip() else self.cfg.camera_index
        cap = cv2.VideoCapture(source)
        return source, cap

    def run(self) -> None:
        self.running = True
        cap = None
        frames = 0
        fps_real = 0.0
        fps_t0 = time.time()
        try:
            source, cap = self._open_capture()
            if not cap.isOpened():
                self.error.emit(f"Impossibile aprire sorgente video: {source}")
                return
            self.info.emit(f"Sorgente video aperta: {source}")
            self.engine = PrintMonitorEngine(self.cfg)
            interval = 1.0 / max(0.2, self.cfg.analysis_fps)
            last = 0.0
            while self.running:
                ok, frame = cap.read()
                if not ok:
                    if self.cfg.video_path:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.msleep(80)
                        continue
                    msg = "Frame non disponibile dalla camera."
                    if not self.cfg.camera_reconnect:
                        self.error.emit(msg)
                        break
                    self.info.emit(msg + " Tento reconnect...")
                    cap.release()
                    self.sleep(max(1, int(self.cfg.camera_reconnect_seconds)))
                    source, cap = self._open_capture()
                    if not cap.isOpened():
                        continue
                    self.info.emit("Camera riconnessa.")
                    continue
                now = time.time()
                if now - last < interval:
                    self.msleep(5)
                    continue
                last = now
                result, vis = self.engine.analyze(frame)
                frames += 1
                if now - fps_t0 >= 1.0:
                    fps_real = frames / (now - fps_t0)
                    fps_t0 = now
                    frames = 0
                self.frame_ready.emit(vis, result, fps_real)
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
        self.setWindowTitle("Robot Print Monitor v0.3 - AI/CV")
        self.resize(1540, 930)
        self._build_ui()
        self._load_cfg_into_widgets()

    def _build_ui(self) -> None:
        root = QWidget(); self.setCentralWidget(root)
        main = QHBoxLayout(root)
        left = QVBoxLayout(); right = QVBoxLayout()
        main.addLayout(left, stretch=6); main.addLayout(right, stretch=2)

        self.status_label = QLabel("OK · rischio 0.00")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setMinimumHeight(64)
        self.status_label.setStyleSheet("font-size:28px;font-weight:700;border-radius:10px;background:#173a1b;color:#e9ffe9;padding:8px;")
        left.addWidget(self.status_label)

        self.video_view = VideoView()
        self.video_view.roi_selected.connect(self._roi_from_view)
        self.video_view.bed_selected.connect(self._bed_from_view)
        left.addWidget(self.video_view, stretch=6)

        view_controls = QHBoxLayout()
        for text, cb in [
            ("Fit", lambda: self.video_view.set_zoom_mode("fit")),
            ("1x", lambda: self.video_view.set_zoom_mode("1x")),
            ("2x", lambda: self.video_view.set_zoom_mode("2x")),
            ("Reset vista", self.video_view.reset_view),
            ("←", lambda: self.video_view.nudge(40, 0)),
            ("→", lambda: self.video_view.nudge(-40, 0)),
            ("↑", lambda: self.video_view.nudge(0, 40)),
            ("↓", lambda: self.video_view.nudge(0, -40)),
        ]:
            b = QPushButton(text); b.clicked.connect(cb); view_controls.addWidget(b)
        left.addLayout(view_controls)

        self.chart_label = QLabel("Storico punteggi")
        self.chart_label.setAlignment(Qt.AlignCenter)
        self.chart_label.setMinimumHeight(170)
        self.chart_label.setStyleSheet("background:#151515;color:#ddd;border:1px solid #333;")
        left.addWidget(self.chart_label, stretch=1)

        self.log = QTextEdit(); self.log.setReadOnly(True); self.log.setMaximumHeight(125)
        left.addWidget(self.log)

        self.tabs = QTabWidget()
        right.addWidget(self.tabs, stretch=1)
        self._build_monitor_tab()
        self._build_ai_tab()
        self._build_thresholds_tab()
        self._build_actions_tab()
        self._build_presets_tab()

        buttons = QHBoxLayout()
        self.start_btn = QPushButton("Avvia"); self.start_btn.clicked.connect(self.start)
        self.stop_btn = QPushButton("Stop"); self.stop_btn.clicked.connect(self.stop)
        self.save_btn = QPushButton("Salva config"); self.save_btn.clicked.connect(self.save_config_from_ui)
        buttons.addWidget(self.start_btn); buttons.addWidget(self.stop_btn); buttons.addWidget(self.save_btn)
        right.addLayout(buttons)

    def _build_monitor_tab(self):
        tab = QWidget(); lay = QVBoxLayout(tab); self.tabs.addTab(tab, "Monitor")
        source_box = QGroupBox("Sorgente")
        source = QGridLayout(source_box)
        self.camera_index = QSpinBox(); self.camera_index.setRange(0, 20)
        self.video_path = QLineEdit()
        self.browse_btn = QPushButton("Video..."); self.browse_btn.clicked.connect(self._browse_video)
        self.test_camera_btn = QPushButton("Test preview"); self.test_camera_btn.clicked.connect(self._test_camera)
        source.addWidget(QLabel("Camera"), 0, 0); source.addWidget(self.camera_index, 0, 1); source.addWidget(self.test_camera_btn, 0, 2)
        source.addWidget(QLabel("Video file"), 1, 0); source.addWidget(self.video_path, 1, 1); source.addWidget(self.browse_btn, 1, 2)
        lay.addWidget(source_box)

        perf_box = QGroupBox("Performance / camera")
        perf = QGridLayout(perf_box)
        self.analysis_fps = QDoubleSpinBox(); self.analysis_fps.setRange(0.2, 30); self.analysis_fps.setSingleStep(0.5)
        self.analysis_width = QSpinBox(); self.analysis_width.setRange(240, 3840); self.analysis_width.setSingleStep(80)
        self.reconnect = QCheckBox("Reconnect automatico camera")
        self.real_fps_label = QLabel("FPS reale: --")
        perf.addWidget(QLabel("FPS analisi"), 0, 0); perf.addWidget(self.analysis_fps, 0, 1)
        perf.addWidget(QLabel("Larghezza analisi"), 1, 0); perf.addWidget(self.analysis_width, 1, 1)
        perf.addWidget(self.reconnect, 2, 0, 1, 2)
        perf.addWidget(self.real_fps_label, 3, 0, 1, 2)
        lay.addWidget(perf_box)

        calib_box = QGroupBox("Calibrazione dentro UI")
        calib = QGridLayout(calib_box)
        self.roi_x = QSpinBox(); self.roi_x.setRange(0, 9999)
        self.roi_y = QSpinBox(); self.roi_y.setRange(0, 9999)
        self.roi_w = QSpinBox(); self.roi_w.setRange(0, 9999)
        self.roi_h = QSpinBox(); self.roi_h.setRange(0, 9999)
        self.bed_y = QSpinBox(); self.bed_y.setRange(0, 9999)
        for i, (name, widget) in enumerate([("ROI x", self.roi_x), ("ROI y", self.roi_y), ("ROI w", self.roi_w), ("ROI h", self.roi_h), ("bed_y", self.bed_y)]):
            calib.addWidget(QLabel(name), i, 0); calib.addWidget(widget, i, 1)
        self.calib_roi_btn = QPushButton("Disegna ROI sul video")
        self.calib_bed_btn = QPushButton("Clicca linea piano/bed")
        self.clear_roi_btn = QPushButton("Reset ROI")
        self.calib_roi_btn.clicked.connect(lambda: self.video_view.enable_roi_calibration())
        self.calib_bed_btn.clicked.connect(lambda: self.video_view.enable_bed_calibration())
        self.clear_roi_btn.clicked.connect(self._clear_roi)
        calib.addWidget(self.calib_roi_btn, 5, 0, 1, 2)
        calib.addWidget(self.calib_bed_btn, 6, 0, 1, 2)
        calib.addWidget(self.clear_roi_btn, 7, 0, 1, 2)
        lay.addWidget(calib_box)

        vis_box = QGroupBox("Overlay")
        vis = QGridLayout(vis_box)
        self.show_overlay = QCheckBox("Mostra maschere")
        self.show_hud = QCheckBox("Mostra HUD nel video")
        self.compact_hud = QCheckBox("HUD compatto")
        self.overlay_alpha = QDoubleSpinBox(); self.overlay_alpha.setRange(0.0, 0.9); self.overlay_alpha.setSingleStep(0.05); self.overlay_alpha.setDecimals(2)
        vis.addWidget(self.show_overlay, 0, 0, 1, 2)
        vis.addWidget(self.show_hud, 1, 0, 1, 2)
        vis.addWidget(self.compact_hud, 2, 0, 1, 2)
        vis.addWidget(QLabel("Opacità"), 3, 0); vis.addWidget(self.overlay_alpha, 3, 1)
        lay.addWidget(vis_box)
        lay.addStretch(1)

    def _build_ai_tab(self):
        tab = QWidget(); lay = QVBoxLayout(tab); self.tabs.addTab(tab, "AI")
        model_box = QGroupBox("YOLO / segmentation")
        model = QGridLayout(model_box)
        self.use_yolo = QCheckBox("Usa YOLO/fine-tuned")
        self.yolo_model_path = QLineEdit()
        self.yolo_browse = QPushButton("Modello..."); self.yolo_browse.clicked.connect(self._browse_model)
        self.yolo_preset = QComboBox()
        self.yolo_preset.addItems(["custom", "yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11n-seg.pt", "yolo11s-seg.pt", "yolo11m-seg.pt"])
        self.yolo_preset.currentTextChanged.connect(self._apply_yolo_preset)
        self.yolo_conf = QDoubleSpinBox(); self.yolo_conf.setRange(0.05, 0.95); self.yolo_conf.setSingleStep(0.05)
        self.yolo_imgsz = QSpinBox(); self.yolo_imgsz.setRange(160, 1536); self.yolo_imgsz.setSingleStep(32)
        self.yolo_every = QSpinBox(); self.yolo_every.setRange(1, 60)
        self.yolo_device = QLineEdit()
        self.yolo_masks = QCheckBox("Usa maschere segmentation se presenti")
        self.ignore_objects = QCheckBox("Ignora persone/oggetti circostanti")
        self.object_ignore_dilate = QSpinBox(); self.object_ignore_dilate.setRange(0, 100)
        model.addWidget(self.use_yolo, 0, 0, 1, 2)
        model.addWidget(QLabel("Preset"), 1, 0); model.addWidget(self.yolo_preset, 1, 1)
        model.addWidget(QLabel("Path"), 2, 0); model.addWidget(self.yolo_model_path, 2, 1); model.addWidget(self.yolo_browse, 2, 2)
        for i, (name, widget) in enumerate([("Conf", self.yolo_conf), ("imgsz", self.yolo_imgsz), ("ogni N frame", self.yolo_every), ("device", self.yolo_device)], start=3):
            model.addWidget(QLabel(name), i, 0); model.addWidget(widget, i, 1)
        model.addWidget(self.yolo_masks, 7, 0, 1, 2)
        model.addWidget(self.ignore_objects, 8, 0, 1, 2)
        model.addWidget(QLabel("Dilata ignore"), 9, 0); model.addWidget(self.object_ignore_dilate, 9, 1)
        lay.addWidget(model_box)
        note = QLabel("Per ambienti non vuoti: usa almeno YOLO11n/s o un modello fine-tuned con classi robot_arm, print_head, printed_part. Persone e oggetti COCO vengono mascherati come occlusioni, non come difetti.")
        note.setWordWrap(True)
        lay.addWidget(note)
        lay.addStretch(1)

    def _build_thresholds_tab(self):
        tab = QWidget(); lay = QVBoxLayout(tab); self.tabs.addTab(tab, "Soglie")
        thresholds_box = QGroupBox("Soglie difetti")
        th = QGridLayout(thresholds_box)
        self.spaghetti_th = self._score_spin(); self.detachment_th = self._score_spin(); self.void_th = self._score_spin(); self.collision_th = self._score_spin(); self.stripes_th = self._score_spin(); self.vibration_th = self._score_spin(); self.global_th = self._score_spin(); self.warning_th = self._score_spin()
        for i, (name, widget) in enumerate([("Spaghetti", self.spaghetti_th), ("Distacco", self.detachment_th), ("Vuoti", self.void_th), ("Collisione", self.collision_th), ("Righe", self.stripes_th), ("Vibrazioni", self.vibration_th), ("Warning globale", self.warning_th), ("Alert globale", self.global_th)]):
            th.addWidget(QLabel(name), i, 0); th.addWidget(widget, i, 1)
        lay.addWidget(thresholds_box)
        hys_box = QGroupBox("Isteresi / falsi allarmi")
        hys = QGridLayout(hys_box)
        self.consecutive_frames = QSpinBox(); self.consecutive_frames.setRange(1, 30)
        self.warning_enter = QSpinBox(); self.warning_enter.setRange(1, 30)
        self.ok_exit = QSpinBox(); self.ok_exit.setRange(1, 60)
        self.alert_exit = QSpinBox(); self.alert_exit.setRange(1, 60)
        for i, (name, widget) in enumerate([("Frame consecutivi alert", self.consecutive_frames), ("Frame ingresso warning", self.warning_enter), ("Frame uscita OK", self.ok_exit), ("Frame uscita alert", self.alert_exit)]):
            hys.addWidget(QLabel(name), i, 0); hys.addWidget(widget, i, 1)
        lay.addWidget(hys_box)
        lay.addStretch(1)

    def _build_actions_tab(self):
        tab = QWidget(); lay = QVBoxLayout(tab); self.tabs.addTab(tab, "Azioni")
        log_box = QGroupBox("Log / salvataggi")
        logl = QGridLayout(log_box)
        self.log_ok = QCheckBox("Logga anche frame OK")
        self.alert_only = QCheckBox("events.jsonl solo alert/warning")
        self.save_frames = QCheckBox("Salva frame in alert")
        self.save_every = QDoubleSpinBox(); self.save_every.setRange(0, 3600); self.save_every.setSingleStep(10)
        logl.addWidget(self.log_ok, 0, 0, 1, 2); logl.addWidget(self.alert_only, 1, 0, 1, 2); logl.addWidget(self.save_frames, 2, 0, 1, 2)
        logl.addWidget(QLabel("Salva periodico sec, 0=off"), 3, 0); logl.addWidget(self.save_every, 3, 1)
        lay.addWidget(log_box)
        actions_box = QGroupBox("Azioni automatiche")
        act = QGridLayout(actions_box)
        self.webhook_enabled = QCheckBox("Webhook")
        self.webhook_url = QLineEdit()
        self.mqtt_enabled = QCheckBox("MQTT")
        self.mqtt_host = QLineEdit(); self.mqtt_topic = QLineEdit()
        self.pause_enabled = QCheckBox("Comando pausa esterno")
        self.pause_command = QLineEdit()
        act.addWidget(self.webhook_enabled, 0, 0); act.addWidget(self.webhook_url, 0, 1)
        act.addWidget(self.mqtt_enabled, 1, 0); act.addWidget(self.mqtt_host, 1, 1)
        act.addWidget(QLabel("Topic"), 2, 0); act.addWidget(self.mqtt_topic, 2, 1)
        act.addWidget(self.pause_enabled, 3, 0); act.addWidget(self.pause_command, 3, 1)
        lay.addWidget(actions_box)
        lay.addStretch(1)

    def _build_presets_tab(self):
        tab = QWidget(); lay = QVBoxLayout(tab); self.tabs.addTab(tab, "Preset")
        for name, key, desc in [
            ("PC lento", "slow", "2 FPS, 720px, YOLO ogni 8 frame, modello nano"),
            ("Alta precisione", "precise", "5 FPS, 1280px, YOLO/seg più frequente"),
            ("Solo monitoraggio leggero", "light", "OpenCV continuo, YOLO disattivato"),
            ("YOLO attivo", "yolo", "YOLO11s/seg se disponibile, maschere e oggetti ignorati"),
        ]:
            b = QPushButton(name); b.clicked.connect(lambda _, k=key: self._apply_preset(k))
            lay.addWidget(b)
            lab = QLabel(desc); lab.setWordWrap(True); lay.addWidget(lab)
        lay.addStretch(1)

    def _score_spin(self) -> QDoubleSpinBox:
        s = QDoubleSpinBox(); s.setRange(0.0, 1.0); s.setSingleStep(0.05); s.setDecimals(2); return s

    def _load_cfg_into_widgets(self) -> None:
        c = self.cfg
        self.camera_index.setValue(c.camera_index); self.video_path.setText(c.video_path)
        self.analysis_fps.setValue(c.analysis_fps); self.analysis_width.setValue(c.analysis_width); self.reconnect.setChecked(c.camera_reconnect)
        self.roi_x.setValue(c.roi_x); self.roi_y.setValue(c.roi_y); self.roi_w.setValue(c.roi_w); self.roi_h.setValue(c.roi_h); self.bed_y.setValue(c.bed_y)
        self.show_overlay.setChecked(c.show_overlay); self.show_hud.setChecked(c.show_hud); self.compact_hud.setChecked(c.compact_hud); self.overlay_alpha.setValue(c.overlay_alpha)
        self.use_yolo.setChecked(c.use_yolo); self.yolo_model_path.setText(c.yolo_model_path)
        self.yolo_conf.setValue(c.yolo_conf); self.yolo_imgsz.setValue(c.yolo_imgsz); self.yolo_every.setValue(c.yolo_every_n_frames)
        self.yolo_device.setText(c.yolo_device); self.yolo_masks.setChecked(c.yolo_use_segmentation_masks)
        self.ignore_objects.setChecked(c.ignore_person_and_common_objects); self.object_ignore_dilate.setValue(c.object_ignore_dilate)
        self.spaghetti_th.setValue(c.spaghetti_threshold); self.detachment_th.setValue(c.detachment_threshold); self.void_th.setValue(c.void_threshold)
        self.collision_th.setValue(c.collision_threshold); self.stripes_th.setValue(c.stripes_threshold); self.vibration_th.setValue(c.vibration_threshold); self.global_th.setValue(c.global_alert_threshold); self.warning_th.setValue(c.global_warning_threshold)
        self.consecutive_frames.setValue(c.consecutive_frames_to_alert); self.warning_enter.setValue(c.warning_enter_frames); self.ok_exit.setValue(c.ok_exit_frames); self.alert_exit.setValue(c.alert_exit_frames)
        self.log_ok.setChecked(c.log_ok_frames); self.alert_only.setChecked(c.log_alerts_only); self.save_frames.setChecked(c.save_alert_frames); self.save_every.setValue(c.save_every_n_seconds)
        self.webhook_enabled.setChecked(c.webhook_enabled); self.webhook_url.setText(c.webhook_url)
        self.mqtt_enabled.setChecked(c.mqtt_enabled); self.mqtt_host.setText(c.mqtt_host); self.mqtt_topic.setText(c.mqtt_topic)
        self.pause_enabled.setChecked(c.pause_command_enabled); self.pause_command.setText(c.pause_command)

    def _cfg_from_ui(self) -> MonitorConfig:
        c = self.cfg
        c.camera_index = self.camera_index.value(); c.video_path = self.video_path.text().strip()
        c.analysis_fps = self.analysis_fps.value(); c.analysis_width = self.analysis_width.value(); c.camera_reconnect = self.reconnect.isChecked()
        c.roi_x = self.roi_x.value(); c.roi_y = self.roi_y.value(); c.roi_w = self.roi_w.value(); c.roi_h = self.roi_h.value(); c.bed_y = self.bed_y.value()
        c.show_overlay = self.show_overlay.isChecked(); c.show_hud = self.show_hud.isChecked(); c.compact_hud = self.compact_hud.isChecked(); c.overlay_alpha = self.overlay_alpha.value()
        c.use_yolo = self.use_yolo.isChecked(); c.yolo_model_path = self.yolo_model_path.text().strip()
        c.yolo_conf = self.yolo_conf.value(); c.yolo_imgsz = self.yolo_imgsz.value(); c.yolo_every_n_frames = self.yolo_every.value()
        c.yolo_device = self.yolo_device.text().strip() or "cpu"; c.yolo_use_segmentation_masks = self.yolo_masks.isChecked()
        c.ignore_person_and_common_objects = self.ignore_objects.isChecked(); c.object_ignore_dilate = self.object_ignore_dilate.value()
        c.spaghetti_threshold = self.spaghetti_th.value(); c.detachment_threshold = self.detachment_th.value(); c.void_threshold = self.void_th.value()
        c.collision_threshold = self.collision_th.value(); c.stripes_threshold = self.stripes_th.value(); c.vibration_threshold = self.vibration_th.value(); c.global_alert_threshold = self.global_th.value(); c.global_warning_threshold = self.warning_th.value()
        c.consecutive_frames_to_alert = self.consecutive_frames.value(); c.warning_enter_frames = self.warning_enter.value(); c.ok_exit_frames = self.ok_exit.value(); c.alert_exit_frames = self.alert_exit.value()
        c.log_ok_frames = self.log_ok.isChecked(); c.log_alerts_only = self.alert_only.isChecked(); c.save_alert_frames = self.save_frames.isChecked(); c.save_every_n_seconds = self.save_every.value()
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
        self.worker.info.connect(lambda m: self.log.append(m))
        self.worker.stopped.connect(lambda: self.log.append("Monitor fermato."))
        self.worker.start()
        self.log.append("Monitor avviato. Le modifiche richiedono riavvio monitor.")

    @Slot()
    def stop(self) -> None:
        if self.worker:
            self.worker.stop(); self.worker.wait(1500)

    @Slot()
    def save_config_from_ui(self) -> None:
        self.cfg = self._cfg_from_ui()
        save_config(self.cfg, self.cfg_path)
        self.log.append(f"Config salvata in {self.cfg_path}")

    @Slot(np.ndarray, object, float)
    def on_frame(self, frame: np.ndarray, result: DetectionResult, fps_real: float) -> None:
        self.latest_frame = frame.copy()
        self.video_view.set_frame(frame)
        self.real_fps_label.setText(f"FPS reale: {fps_real:.1f}")
        self.history.append(result)
        if len(self.history) > 240:
            self.history = self.history[-240:]
        self._update_chart()
        self._update_status_card(result)
        if result.status != "OK":
            self.log.append(f"{time.strftime('%H:%M:%S')} {result.status}: {result.message}")

    def _update_status_card(self, result: DetectionResult) -> None:
        main = max(result.scores().items(), key=lambda kv: kv[1])
        txt = f"{result.status} · rischio {result.global_risk:.2f} · {main[0]} {main[1]:.2f}"
        self.status_label.setText(txt)
        if result.status == "OK":
            css = "background:#173a1b;color:#e9ffe9;"
        elif result.status == "WARNING":
            css = "background:#5a430c;color:#fff1c4;"
        else:
            css = "background:#631818;color:#ffe8e8;"
        self.status_label.setStyleSheet(f"font-size:28px;font-weight:700;border-radius:10px;{css}padding:8px;")

    @Slot(str)
    def on_error(self, msg: str) -> None:
        QMessageBox.warning(self, "Errore", msg)
        self.log.append(f"ERRORE: {msg}")

    def _update_chart(self) -> None:
        w, h = 900, 170
        img = np.zeros((h, w, 3), dtype=np.uint8); img[:] = (20, 20, 20)
        cv2.rectangle(img, (45, 15), (w - 10, h - 28), (70, 70, 70), 1)
        if len(self.history) < 2:
            self.chart_label.setPixmap(bgr_to_pixmap(img)); return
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
        for yv in [0.25, 0.5, 0.75]:
            y = int((h - 28) - yv * (h - 43)); cv2.line(img, (45, y), (w - 10, y), (45, 45, 45), 1); cv2.putText(img, str(yv), (8, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (170, 170, 170), 1)
        x0 = 55
        for name, _, color in series:
            cv2.putText(img, name, (x0, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1); x0 += 58
        self.chart_label.setPixmap(bgr_to_pixmap(img).scaled(self.chart_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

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
                self.yolo_every.setValue(max(self.yolo_every.value(), 5))
            elif "s" in text:
                self.yolo_imgsz.setValue(max(self.yolo_imgsz.value(), 512))
            if "seg" in text:
                self.yolo_masks.setChecked(True)

    def _apply_preset(self, key: str) -> None:
        if key == "slow":
            self.analysis_fps.setValue(2.0); self.analysis_width.setValue(720); self.use_yolo.setChecked(True); self.yolo_model_path.setText("models/yolo11n.pt"); self.yolo_imgsz.setValue(416); self.yolo_every.setValue(8)
        elif key == "precise":
            self.analysis_fps.setValue(5.0); self.analysis_width.setValue(1280); self.use_yolo.setChecked(True); self.yolo_model_path.setText("models/yolo11s-seg.pt"); self.yolo_imgsz.setValue(640); self.yolo_every.setValue(2); self.yolo_masks.setChecked(True)
        elif key == "light":
            self.analysis_fps.setValue(4.0); self.analysis_width.setValue(960); self.use_yolo.setChecked(False); self.yolo_every.setValue(10)
        elif key == "yolo":
            self.use_yolo.setChecked(True); self.yolo_model_path.setText("models/yolo11s-seg.pt"); self.yolo_imgsz.setValue(512); self.yolo_every.setValue(3); self.yolo_masks.setChecked(True); self.ignore_objects.setChecked(True)
        self.log.append(f"Preset applicato: {key}. Salva config se vuoi mantenerlo.")

    def _roi_from_view(self, x: int, y: int, w: int, h: int) -> None:
        self.roi_x.setValue(x); self.roi_y.setValue(y); self.roi_w.setValue(w); self.roi_h.setValue(h)
        self.bed_y.setValue(max(0, h - 10))
        self.log.append(f"ROI impostata dalla UI: x={x}, y={y}, w={w}, h={h}")

    def _bed_from_view(self, y_abs: int) -> None:
        # bed_y is relative to ROI when ROI exists.
        rel = y_abs - self.roi_y.value() if self.roi_h.value() > 0 else y_abs
        self.bed_y.setValue(max(0, rel))
        self.log.append(f"bed_y impostato: {max(0, rel)}")

    def _clear_roi(self) -> None:
        self.roi_x.setValue(0); self.roi_y.setValue(0); self.roi_w.setValue(0); self.roi_h.setValue(0); self.bed_y.setValue(0)

    def _test_camera(self) -> None:
        idx = self.camera_index.value()
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            QMessageBox.warning(self, "Camera", f"Camera {idx} non disponibile")
            return
        ok, frame = cap.read(); cap.release()
        if not ok:
            QMessageBox.warning(self, "Camera", f"Camera {idx} aperta ma nessun frame ricevuto")
            return
        frame = cv2.resize(frame, (min(frame.shape[1], 1280), int(frame.shape[0] * min(frame.shape[1], 1280) / frame.shape[1]))) if frame.shape[1] > 1280 else frame
        self.video_view.set_frame(frame)
        self.latest_frame = frame
        self.log.append(f"Preview camera {idx} OK: {frame.shape[1]}x{frame.shape[0]}")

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
