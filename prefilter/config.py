from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Any

import yaml


@dataclass
class PathsConfig:
    clips_root: str
    output_root: str


@dataclass
class RuntimeConfig:
    workers: int = 2
    sample_count: int = 3
    save_debug_frames: bool = False
    copy_sorted_files: bool = False
    enable_yolo: bool = True
    enable_clip: bool = False
    yolo_model: str = "yolov8n.pt"
    clip_model: str = "openai/clip-vit-base-patch32"
    yolo_device: str = "auto"
    clip_device: str = "auto"
    yolo_batch_size: int = 16
    clip_batch_size: int = 16
    yolo_half: bool = True
    clip_half: bool = False
    yolo_imgsz: int = 640
    log_runtime_info: bool = True
    write_flush_interval: int = 50
    skip_processed: bool = True


@dataclass
class ThresholdsConfig:
    min_duration_sec: float = 0.6
    blur_threshold: float = 35.0
    dark_threshold: float = 15.0
    bright_threshold: float = 240.0
    contrast_threshold: float = 12.0
    black_ratio_threshold: float = 0.85
    min_person_area_ratio: float = 0.03
    person_major_area_ratio: float = 0.05
    action_motion_threshold: float = 0.08
    reject_min_reasons: int = 2
    black_frame_pixel_threshold: int = 16


@dataclass
class SceneLabelsConfig:
    text_prompts: List[str] = field(default_factory=list)


@dataclass
class RemoteWorkerConfig:
    name: str
    base_url: str
    enabled: bool = True
    concurrency: int = 1
    batch_size: int = 8
    timeout_sec: int = 300


@dataclass
class DistributedConfig:
    role: str = "standalone"
    worker_name: str = "worker"
    worker_host: str = "0.0.0.0"
    worker_port: int = 8765
    worker_max_concurrency: int = 1
    controller_poll_interval_sec: float = 2.0
    progress_flush_interval: int = 10
    local_worker_enabled: bool = True
    local_batch_size: int = 8
    remote_workers: List[RemoteWorkerConfig] = field(default_factory=list)


@dataclass
class AppConfig:
    paths: PathsConfig
    runtime: RuntimeConfig
    thresholds: ThresholdsConfig
    scene_labels: SceneLabelsConfig
    distributed: DistributedConfig = field(default_factory=DistributedConfig)

    @property
    def clips_root(self) -> Path:
        return Path(self.paths.clips_root)

    @property
    def output_root(self) -> Path:
        return Path(self.paths.output_root)


DEFAULT_CONFIG_PATH = "config.yaml"


def _merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge_dict(result[key], value)
        else:
            result[key] = value
    return result


def load_config(config_path: str, cli_overrides: Dict[str, Any] | None = None) -> AppConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if cli_overrides:
        data = _merge_dict(data, cli_overrides)

    return AppConfig(
        paths=PathsConfig(**data.get("paths", {})),
        runtime=RuntimeConfig(**data.get("runtime", {})),
        thresholds=ThresholdsConfig(**data.get("thresholds", {})),
        scene_labels=SceneLabelsConfig(**data.get("scene_labels", {})),
        distributed=DistributedConfig(
            **{
                **{k: v for k, v in data.get("distributed", {}).items() if k != "remote_workers"},
                "remote_workers": [
                    RemoteWorkerConfig(**item) for item in data.get("distributed", {}).get("remote_workers", [])
                ],
            }
        ),
    )
