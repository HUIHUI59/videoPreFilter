from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np

from .config import RuntimeConfig, ThresholdsConfig, SceneLabelsConfig
from .runtime_utils import resolve_torch_device
from .types import BBox, MotionMetrics, PersonMetrics


class PersonDetector:
    def __init__(self, runtime_cfg: RuntimeConfig):
        self.enabled = runtime_cfg.enable_yolo
        self.model_name = runtime_cfg.yolo_model
        self.batch_size = max(1, runtime_cfg.yolo_batch_size)
        self.imgsz = max(32, runtime_cfg.yolo_imgsz)
        self.model = None
        self.device, self.device_message = resolve_torch_device(runtime_cfg.yolo_device)
        self.use_half = runtime_cfg.yolo_half and self.device.startswith("cuda")
        if self.enabled:
            try:
                from ultralytics import YOLO
                self.model = YOLO(self.model_name)
                self.model.to(self.device)
            except Exception as e:
                print(f"[WARN] YOLO init failed, fallback to disabled detector: {e}")
                self.enabled = False

    def detect(self, frames: List[np.ndarray]) -> List[List[BBox]]:
        if not self.enabled or self.model is None or not frames:
            return [[] for _ in frames]

        results = []
        for start in range(0, len(frames), self.batch_size):
            chunk = frames[start : start + self.batch_size]
            results.extend(
                self.model.predict(
                    chunk,
                    verbose=False,
                    device=self.device,
                    batch=min(len(chunk), self.batch_size),
                    imgsz=self.imgsz,
                    half=self.use_half,
                )
            )
        packed: List[List[BBox]] = []
        for r in results:
            persons: List[BBox] = []
            if r.boxes is not None:
                for box in r.boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    if cls_id != 0:
                        continue
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    persons.append((x1, y1, x2, y2, conf))
            packed.append(persons)
        return packed


def summarize_person_detection(detections: List[List[BBox]], frames: List[np.ndarray], cfg: ThresholdsConfig) -> PersonMetrics:
    detected_frames = 0
    area_ratios: List[float] = []
    for persons, frame in zip(detections, frames):
        h, w = frame.shape[:2]
        frame_area = max(1, h * w)
        if persons:
            detected_frames += 1
            largest = 0.0
            for x1, y1, x2, y2, _ in persons:
                area = max(0, x2 - x1) * max(0, y2 - y1)
                largest = max(largest, area / frame_area)
            area_ratios.append(largest)
        else:
            area_ratios.append(0.0)

    max_ratio = float(max(area_ratios) if area_ratios else 0.0)
    mean_ratio = float(np.mean(area_ratios) if area_ratios else 0.0)
    person_related = detected_frames >= 2 and (
        max_ratio >= cfg.person_major_area_ratio or mean_ratio >= cfg.min_person_area_ratio
    )
    return PersonMetrics(detected_frames, max_ratio, mean_ratio, person_related)


def frame_difference_score(frames: List[np.ndarray]) -> MotionMetrics:
    if len(frames) < 2:
        return MotionMetrics(0.0)
    diffs = []
    prev_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    for frame in frames[1:]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(prev_gray, gray)
        diffs.append(float(diff.mean() / 255.0))
        prev_gray = gray
    return MotionMetrics(float(np.mean(diffs)))


class SceneScorer:
    def __init__(self, runtime_cfg: RuntimeConfig, labels_cfg: SceneLabelsConfig):
        self.enabled = runtime_cfg.enable_clip
        self.model_name = runtime_cfg.clip_model
        self.labels = labels_cfg.text_prompts
        self.batch_size = max(1, runtime_cfg.clip_batch_size)
        self.model = None
        self.processor = None
        self.device, self.device_message = resolve_torch_device(runtime_cfg.clip_device)
        self.use_half = runtime_cfg.clip_half and self.device.startswith("cuda")
        if self.enabled:
            try:
                import torch
                from PIL import Image
                from transformers import CLIPModel, CLIPProcessor
                self.torch = torch
                self.Image = Image
                self.model = CLIPModel.from_pretrained(self.model_name)
                self.processor = CLIPProcessor.from_pretrained(self.model_name)
                self.model.to(self.device)
                if self.use_half:
                    self.model.half()
                self.model.eval()
            except Exception as e:
                print(f"[WARN] CLIP init failed, fallback to disabled scorer: {e}")
                self.enabled = False

    def score(self, frames: List[np.ndarray]) -> Dict[str, float]:
        if not self.enabled or self.model is None or not frames:
            return {}
        probs = self.score_frames(frames)
        if probs.size == 0:
            return {}
        avg = probs.mean(axis=0)
        return {label: float(score) for label, score in zip(self.labels, avg)}

    def score_frames(self, frames: List[np.ndarray]) -> np.ndarray:
        if not self.enabled or self.model is None or not frames:
            return np.empty((0, len(self.labels)), dtype=np.float32)

        chunks: List[np.ndarray] = []
        for start in range(0, len(frames), self.batch_size):
            chunk = frames[start : start + self.batch_size]
            pil_frames = [self.Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in chunk]
            inputs = self.processor(text=self.labels, images=pil_frames, return_tensors="pt", padding=True)
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with self.torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits_per_image
                chunks.append(logits.softmax(dim=1).cpu().numpy())

        if not chunks:
            return np.empty((0, len(self.labels)), dtype=np.float32)
        return np.concatenate(chunks, axis=0)
