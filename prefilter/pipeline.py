from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

from .classifier import decide_scene_label
from .config import AppConfig
from .detectors import PersonDetector, SceneScorer, frame_difference_score, summarize_person_detection
from .exporter import ResultWriter
from .quality import evaluate_quality
from .types import ClipResult, PersonMetrics
from .video_io import compute_sample_indices, get_video_meta, read_frames, scan_clips


class PrefilterPipeline:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.detector = PersonDetector(cfg.runtime)
        self.scene_scorer = SceneScorer(cfg.runtime, cfg.scene_labels)
        self.writer = ResultWriter(cfg.output_root, flush_interval=cfg.runtime.write_flush_interval)
        self.writer.ensure_dirs()
        if cfg.runtime.skip_processed:
            self.writer.load_processed_paths()
        if cfg.runtime.log_runtime_info:
            self._log_runtime_info()

    def _log_runtime_info(self) -> None:
        print(
            "[INFO] runtime: "
            f"workers={self.cfg.runtime.workers}, "
            f"sample_count={self.cfg.runtime.sample_count}, "
            f"skip_processed={self.cfg.runtime.skip_processed}"
        )
        print(
            "[INFO] yolo: "
            f"enabled={self.detector.enabled}, "
            f"model={self.cfg.runtime.yolo_model}, "
            f"device={self.detector.device}, "
            f"half={self.detector.use_half}, "
            f"batch={self.detector.batch_size}, "
            f"imgsz={self.detector.imgsz}"
        )
        print(f"[INFO] yolo device detail: {self.detector.device_message}")
        print(
            "[INFO] clip: "
            f"enabled={self.scene_scorer.enabled}, "
            f"model={self.cfg.runtime.clip_model}, "
            f"device={self.scene_scorer.device}, "
            f"half={self.scene_scorer.use_half}, "
            f"batch={self.scene_scorer.batch_size}"
        )
        print(f"[INFO] clip device detail: {self.scene_scorer.device_message}")

    def list_tasks(self) -> List[Tuple[str, Path]]:
        items = scan_clips(self.cfg.clips_root)
        if not self.cfg.runtime.skip_processed:
            return items
        return [(movie, path) for movie, path in items if self.clip_key(path) not in self.writer.processed_paths]

    def clip_key(self, clip_path: Path) -> str:
        try:
            return clip_path.relative_to(self.cfg.clips_root).as_posix()
        except ValueError:
            return clip_path.as_posix()

    def process_one_clip(self, movie: str, clip_path: Path) -> Tuple[ClipResult, List]:
        duration, fps, frame_count = get_video_meta(clip_path)
        sample_indices = compute_sample_indices(frame_count, self.cfg.runtime.sample_count)
        frames = read_frames(clip_path, sample_indices)

        quality = evaluate_quality(frames, duration, fps, frame_count, self.cfg.thresholds)
        detections = self.detector.detect(frames) if quality.quality_ok else [[] for _ in frames]
        person = summarize_person_detection(detections, frames, self.cfg.thresholds) if frames else PersonMetrics(0, 0.0, 0.0, False)
        motion = frame_difference_score(frames) if person.person_related else frame_difference_score([])
        clip_scores = self.scene_scorer.score(frames) if (frames and not person.person_related) else {}

        scene_label, confidence, reasons = decide_scene_label(quality, person, motion, clip_scores, self.cfg.thresholds)

        result = ClipResult(
            movie=movie,
            clip_path=self.clip_key(clip_path),
            clip_key=self.clip_key(clip_path),
            duration=duration,
            fps=fps,
            frame_count=frame_count,
            sample_frame_indices=sample_indices,
            blur_score=quality.blur_score,
            brightness_mean=quality.brightness_mean,
            contrast_std=quality.contrast_std,
            black_ratio=quality.black_ratio,
            quality_ok=quality.quality_ok,
            reject_reasons=quality.reject_reasons,
            quality_penalty_count=quality.quality_penalty_count,
            person_detected=person.person_related,
            person_detected_frames=person.person_detected_frames,
            max_person_area_ratio=person.max_person_area_ratio,
            mean_person_area_ratio=person.mean_person_area_ratio,
            motion_score=motion.motion_score,
            scene_label=scene_label,
            confidence=confidence,
            reason=reasons,
            clip_scores=clip_scores,
        )
        return result, frames

    def process_batch(self, tasks: List[Tuple[str, Path]]) -> List[Tuple[ClipResult, List]]:
        if not tasks:
            return []

        contexts = []
        for movie, clip_path in tasks:
            duration, fps, frame_count = get_video_meta(clip_path)
            sample_indices = compute_sample_indices(frame_count, self.cfg.runtime.sample_count)
            frames = read_frames(clip_path, sample_indices)
            quality = evaluate_quality(frames, duration, fps, frame_count, self.cfg.thresholds)
            contexts.append(
                {
                    "movie": movie,
                    "clip_path": clip_path,
                    "clip_key": self.clip_key(clip_path),
                    "duration": duration,
                    "fps": fps,
                    "frame_count": frame_count,
                    "sample_indices": sample_indices,
                    "frames": frames,
                    "quality": quality,
                }
            )

        yolo_frames = []
        yolo_mapping = []
        for idx, ctx in enumerate(contexts):
            if ctx["quality"].quality_ok and ctx["frames"]:
                for frame_idx, frame in enumerate(ctx["frames"]):
                    yolo_mapping.append((idx, frame_idx))
                    yolo_frames.append(frame)

        detections_by_clip = [[[] for _ in ctx["frames"]] for ctx in contexts]
        if yolo_frames:
            flat_detections = self.detector.detect(yolo_frames)
            for (clip_idx, frame_idx), detections in zip(yolo_mapping, flat_detections):
                detections_by_clip[clip_idx][frame_idx] = detections

        clip_frames_for_scoring = []
        clip_score_indices = []
        person_metrics = []
        motion_metrics = []
        for idx, ctx in enumerate(contexts):
            frames = ctx["frames"]
            person = (
                summarize_person_detection(detections_by_clip[idx], frames, self.cfg.thresholds)
                if frames
                else PersonMetrics(0, 0.0, 0.0, False)
            )
            motion = frame_difference_score(frames) if person.person_related else frame_difference_score([])
            person_metrics.append(person)
            motion_metrics.append(motion)
            if frames and not person.person_related:
                clip_score_indices.append(idx)
                clip_frames_for_scoring.extend(frames)

        clip_scores_by_index: Dict[int, Dict[str, float]] = {}
        if clip_frames_for_scoring and self.scene_scorer.enabled:
            flat_scores = self.scene_scorer.score_frames(clip_frames_for_scoring)
            cursor = 0
            for idx in clip_score_indices:
                frame_count = len(contexts[idx]["frames"])
                group_scores = flat_scores[cursor : cursor + frame_count]
                cursor += frame_count
                if len(group_scores) > 0:
                    avg = group_scores.mean(axis=0)
                    clip_scores_by_index[idx] = {
                        label: float(score) for label, score in zip(self.scene_scorer.labels, avg)
                    }

        results: List[Tuple[ClipResult, List]] = []
        for idx, ctx in enumerate(contexts):
            quality = ctx["quality"]
            person = person_metrics[idx]
            motion = motion_metrics[idx]
            clip_scores = clip_scores_by_index.get(idx, {})
            scene_label, confidence, reasons = decide_scene_label(
                quality, person, motion, clip_scores, self.cfg.thresholds
            )
            result = ClipResult(
                movie=ctx["movie"],
                clip_path=ctx["clip_key"],
                clip_key=ctx["clip_key"],
                duration=ctx["duration"],
                fps=ctx["fps"],
                frame_count=ctx["frame_count"],
                sample_frame_indices=ctx["sample_indices"],
                blur_score=quality.blur_score,
                brightness_mean=quality.brightness_mean,
                contrast_std=quality.contrast_std,
                black_ratio=quality.black_ratio,
                quality_ok=quality.quality_ok,
                reject_reasons=quality.reject_reasons,
                quality_penalty_count=quality.quality_penalty_count,
                person_detected=person.person_related,
                person_detected_frames=person.person_detected_frames,
                max_person_area_ratio=person.max_person_area_ratio,
                mean_person_area_ratio=person.mean_person_area_ratio,
                motion_score=motion.motion_score,
                scene_label=scene_label,
                confidence=confidence,
                reason=reasons,
                clip_scores=clip_scores,
            )
            results.append((result, ctx["frames"]))
        return results
