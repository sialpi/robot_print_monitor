from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict
from typing import Optional

from .config import MonitorConfig
from .results import DetectionResult


class ActionManager:
    """Webhook/MQTT/sound/external-command action runner.

    The printer/robot should still have a real safety layer. Treat this as a
    notification/soft-pause integration point, not as the only emergency stop.
    """

    def __init__(self, cfg: MonitorConfig):
        self.cfg = cfg
        self.last_action_ts = 0.0

    def maybe_run(self, result: DetectionResult, frame_path: Optional[str] = None) -> None:
        if result.status != "ALERT":
            return
        now = time.time()
        if now - self.last_action_ts < self.cfg.min_seconds_between_actions:
            return
        self.last_action_ts = now

        payload = result.to_dict()
        payload["timestamp"] = now
        if frame_path:
            payload["frame_path"] = frame_path

        if self.cfg.sound_alarm:
            self._sound()
        if self.cfg.webhook_enabled and self.cfg.webhook_url:
            self._webhook(payload)
        if self.cfg.mqtt_enabled:
            self._mqtt(payload)
        if self.cfg.pause_command_enabled and self.cfg.pause_command.strip():
            self._command(payload)

    def _sound(self) -> None:
        print("\a", end="", flush=True)

    def _webhook(self, payload: dict) -> None:
        try:
            import requests
            requests.post(self.cfg.webhook_url, json=payload, timeout=2.5)
        except Exception as exc:
            print(f"[webhook error] {exc}")

    def _mqtt(self, payload: dict) -> None:
        try:
            import paho.mqtt.client as mqtt
            client = mqtt.Client()
            client.connect(self.cfg.mqtt_host, self.cfg.mqtt_port, keepalive=10)
            client.publish(self.cfg.mqtt_topic, json.dumps(payload), qos=1)
            client.disconnect()
        except Exception as exc:
            print(f"[mqtt error] {exc}")

    def _command(self, payload: dict) -> None:
        try:
            subprocess.Popen(
                [self.cfg.pause_command],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
            ).communicate(json.dumps(payload), timeout=2.0)
        except Exception as exc:
            print(f"[command error] {exc}")
