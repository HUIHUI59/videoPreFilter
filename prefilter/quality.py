from __future__ import annotations

from typing import List

import cv2
import numpy as np

from .config import ThresholdsConfig
from .types import QualityMetrics


def laplacian_variance(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def black_pixel_ratio(gray: np.ndarray, threshold: int = 16) -> float:
    return float((gray <= threshold).mean())


def evaluate_quality(frames: List[np.ndarray], duration: float, fps: float, frame_count: int, cfg: ThresholdsConfig) -> QualityMetrics:
    if not frames:
        return QualityMetrics(duration, fps, frame_count, 0.0, 0.0, 0.0, 1.0, False, ["read_failed"], 99)

    blur_scores = []
    brightness = []
    contrast = []
    black_ratios = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur_scores.append(laplacian_variance(gray))
        brightness.append(float(gray.mean()))
        contrast.append(float(gray.std()))
        black_ratios.append(black_pixel_ratio(gray, cfg.black_frame_pixel_threshold))

    blur_score = float(np.median(blur_scores))
    brightness_mean = float(np.mean(brightness))
    contrast_std = float(np.mean(contrast))
    black_ratio = float(np.mean(black_ratios))

    reject_reasons: List[str] = []
    if duration < cfg.min_duration_sec:
        reject_reasons.append("too_short")
    if blur_score < cfg.blur_threshold:
        reject_reasons.append("too_blurry")
    if brightness_mean < cfg.dark_threshold:
        reject_reasons.append("too_dark")
    if brightness_mean > cfg.bright_threshold:
        reject_reasons.append("too_bright")
    if contrast_std < cfg.contrast_threshold:
        reject_reasons.append("low_contrast")
    if black_ratio > cfg.black_ratio_threshold:
        reject_reasons.append("too_black")

    hard_reject = "too_short" in reject_reasons or "read_failed" in reject_reasons
    penalty_count = len([r for r in reject_reasons if r not in {"too_short", "read_failed"}])
    quality_ok = not hard_reject and penalty_count < cfg.reject_min_reasons

    return QualityMetrics(
        duration=duration,
        fps=fps,
        frame_count=frame_count,
        blur_score=blur_score,
        brightness_mean=brightness_mean,
        contrast_std=contrast_std,
        black_ratio=black_ratio,
        quality_ok=quality_ok,
        reject_reasons=reject_reasons,
        quality_penalty_count=penalty_count,
    )
