from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


BBox = Tuple[int, int, int, int, float]


@dataclass
class ClipTask:
    movie: str
    clip_path: str


@dataclass
class QualityMetrics:
    duration: float
    fps: float
    frame_count: int
    blur_score: float
    brightness_mean: float
    contrast_std: float
    black_ratio: float
    quality_ok: bool
    reject_reasons: List[str]
    quality_penalty_count: int


@dataclass
class PersonMetrics:
    person_detected_frames: int
    max_person_area_ratio: float
    mean_person_area_ratio: float
    person_related: bool


@dataclass
class MotionMetrics:
    motion_score: float


@dataclass
class ClipResult:
    movie: str
    clip_path: str
    clip_key: str
    duration: float
    fps: float
    frame_count: int
    sample_frame_indices: List[int]
    blur_score: float
    brightness_mean: float
    contrast_std: float
    black_ratio: float
    quality_ok: bool
    reject_reasons: List[str]
    quality_penalty_count: int
    person_detected: bool
    person_detected_frames: int
    max_person_area_ratio: float
    mean_person_area_ratio: float
    motion_score: float
    scene_label: str
    confidence: float
    reason: List[str]
    clip_scores: Dict[str, float] = field(default_factory=dict)
