from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Set

import cv2
import numpy as np

from .types import ClipResult


class ResultWriter:
    def __init__(self, output_root: Path, flush_interval: int = 50):
        self.output_root = output_root
        self.manifests_dir = output_root / "manifests"
        self.logs_dir = output_root / "logs"
        self.debug_dir = output_root / "debug_frames"
        self.sorted_dir = output_root / "sorted"
        self.flush_interval = flush_interval
        self.pending_rows: List[Dict] = []
        self.processed_paths: Set[str] = set()
        self.total_written = 0

    def ensure_dirs(self) -> None:
        self.manifests_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        self.sorted_dir.mkdir(parents=True, exist_ok=True)

    @property
    def all_results_path(self) -> Path:
        return self.manifests_dir / "all_results.jsonl"

    def load_processed_paths(self) -> Set[str]:
        if not self.all_results_path.exists():
            return set()
        with self.all_results_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                clip_key = row.get("clip_key") or row.get("clip_path")
                if clip_key:
                    self.processed_paths.add(clip_key)
        return self.processed_paths

    def append_result(self, result: ClipResult) -> None:
        row = asdict(result)
        self.pending_rows.append(row)
        self.processed_paths.add(result.clip_key)
        if len(self.pending_rows) >= self.flush_interval:
            self.flush()

    def flush(self) -> None:
        if not self.pending_rows:
            return
        with self.all_results_path.open("a", encoding="utf-8") as f:
            for row in self.pending_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.total_written += len(self.pending_rows)
        self.pending_rows = []

    def write_debug_frames(self, clip_path: Path, indices: List[int], frames: List[np.ndarray]) -> None:
        safe_name = clip_path.as_posix().replace("/", "__")
        clip_dir = self.debug_dir / safe_name
        clip_dir.mkdir(parents=True, exist_ok=True)
        for idx, frame in zip(indices, frames):
            cv2.imwrite(str(clip_dir / f"frame_{idx}.jpg"), frame)

    def copy_sorted_file(self, clip_path: Path, label: str) -> None:
        dst_dir = self.sorted_dir / label
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / clip_path.name
        if not dst.exists():
            shutil.copy2(clip_path, dst)

    def finalize_reports(self) -> None:
        self.flush()
        rows = []
        if self.all_results_path.exists():
            with self.all_results_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))

        buckets = defaultdict(list)
        label_counter = Counter()
        reject_reason_counter = Counter()
        reject_combo_counter = Counter()

        for row in rows:
            label = row.get("scene_label", "unknown")
            buckets[label].append(row)
            label_counter[label] += 1
            if label == "reject_quality":
                reasons = row.get("reject_reasons", [])
                for reason in reasons:
                    reject_reason_counter[reason] += 1
                reject_combo_counter[" + ".join(sorted(reasons))] += 1

        for label, label_rows in buckets.items():
            path = self.manifests_dir / f"{label}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for row in label_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        summary = {
            "total": len(rows),
            "by_label": dict(label_counter),
            "reject_quality_reason_counts": dict(reject_reason_counter),
            "reject_quality_reason_combinations": dict(reject_combo_counter),
        }
        with (self.manifests_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
