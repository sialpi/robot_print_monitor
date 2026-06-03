from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict


@dataclass
class DetectionResult:
    spaghetti: float = 0.0
    detachment: float = 0.0
    voids: float = 0.0
    collision: float = 0.0
    stripes: float = 0.0
    vibration: float = 0.0
    global_risk: float = 0.0
    status: str = "OK"
    message: str = ""
    yolo_used: bool = False
    yolo_labels: str = ""

    def scores(self) -> Dict[str, float]:
        return {
            "spaghetti": self.spaghetti,
            "detachment": self.detachment,
            "voids": self.voids,
            "collision": self.collision,
            "stripes": self.stripes,
            "vibration": self.vibration,
            "global_risk": self.global_risk,
        }

    def to_dict(self):
        return asdict(self)
