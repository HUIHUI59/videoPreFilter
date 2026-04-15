from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def scan_clips(clips_root: Path) -> List[Tuple[str, Path]]:
    items: List[Tuple[str, Path]] = []
    for movie_dir in sorted([p for p in clips_root.iterdir() if p.is_dir()]):
        movie = movie_dir.name
        for path in sorted(movie_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
                items.append((movie, path))
    return items


def get_video_meta(path: Path) -> Tuple[float, float, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0.0, 0.0, 0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frame_count / fps if fps > 0 else 0.0
    cap.release()
    return duration, fps, frame_count


def compute_sample_indices(frame_count: int, sample_count: int) -> List[int]:
    if frame_count <= 0:
        return []
    if sample_count <= 1:
        return [max(0, frame_count // 2)]
    positions = np.linspace(0.1, 0.9, sample_count)
    return sorted(list({min(frame_count - 1, max(0, int(frame_count * p))) for p in positions}))


def read_frames(path: Path, indices: List[int]) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    if not indices:
        return frames
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return frames
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    cap.release()
    return frames
