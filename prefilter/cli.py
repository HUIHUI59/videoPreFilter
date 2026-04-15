from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict

from .config import DEFAULT_CONFIG_PATH, load_config
from .pipeline import PrefilterPipeline


def build_cli_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {"paths": {}, "runtime": {}, "thresholds": {}}

    if args.clips_root:
        overrides["paths"]["clips_root"] = args.clips_root
    if args.output_root:
        overrides["paths"]["output_root"] = args.output_root
    if args.workers is not None:
        overrides["runtime"]["workers"] = args.workers
    if args.sample_count is not None:
        overrides["runtime"]["sample_count"] = args.sample_count
    if args.save_debug_frames:
        overrides["runtime"]["save_debug_frames"] = True
    if args.copy_sorted_files:
        overrides["runtime"]["copy_sorted_files"] = True
    if args.disable_yolo:
        overrides["runtime"]["enable_yolo"] = False
    if args.enable_clip:
        overrides["runtime"]["enable_clip"] = True
    if args.no_skip_processed:
        overrides["runtime"]["skip_processed"] = False
    if args.yolo_device:
        overrides["runtime"]["yolo_device"] = args.yolo_device
    if args.clip_device:
        overrides["runtime"]["clip_device"] = args.clip_device
    if args.yolo_batch_size is not None:
        overrides["runtime"]["yolo_batch_size"] = args.yolo_batch_size
    if args.clip_batch_size is not None:
        overrides["runtime"]["clip_batch_size"] = args.clip_batch_size
    if args.yolo_imgsz is not None:
        overrides["runtime"]["yolo_imgsz"] = args.yolo_imgsz
    if args.disable_yolo_half:
        overrides["runtime"]["yolo_half"] = False
    if args.enable_clip_half:
        overrides["runtime"]["clip_half"] = True
    if args.no_runtime_log:
        overrides["runtime"]["log_runtime_info"] = False

    for key in [
        "min_duration_sec",
        "blur_threshold",
        "dark_threshold",
        "bright_threshold",
        "contrast_threshold",
        "black_ratio_threshold",
        "min_person_area_ratio",
        "person_major_area_ratio",
        "action_motion_threshold",
        "reject_min_reasons",
    ]:
        value = getattr(args, key, None)
        if value is not None:
            overrides["thresholds"][key] = value

    return {k: v for k, v in overrides.items() if v}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Video clip pre-filter pipeline v2")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--clips-root")
    parser.add_argument("--output-root")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--sample-count", type=int)
    parser.add_argument("--save-debug-frames", action="store_true")
    parser.add_argument("--copy-sorted-files", action="store_true")
    parser.add_argument("--disable-yolo", action="store_true")
    parser.add_argument("--enable-clip", action="store_true")
    parser.add_argument("--no-skip-processed", action="store_true")
    parser.add_argument("--yolo-device")
    parser.add_argument("--clip-device")
    parser.add_argument("--yolo-batch-size", type=int)
    parser.add_argument("--clip-batch-size", type=int)
    parser.add_argument("--yolo-imgsz", type=int)
    parser.add_argument("--disable-yolo-half", action="store_true")
    parser.add_argument("--enable-clip-half", action="store_true")
    parser.add_argument("--no-runtime-log", action="store_true")

    parser.add_argument("--min-duration-sec", type=float)
    parser.add_argument("--blur-threshold", type=float)
    parser.add_argument("--dark-threshold", type=float)
    parser.add_argument("--bright-threshold", type=float)
    parser.add_argument("--contrast-threshold", type=float)
    parser.add_argument("--black-ratio-threshold", type=float)
    parser.add_argument("--min-person-area-ratio", type=float)
    parser.add_argument("--person-major-area-ratio", type=float)
    parser.add_argument("--action-motion-threshold", type=float)
    parser.add_argument("--reject-min-reasons", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, build_cli_overrides(args))
    pipeline = PrefilterPipeline(cfg)
    tasks = pipeline.list_tasks()
    print(f"[INFO] found {len(tasks)} clips to process")

    with ThreadPoolExecutor(max_workers=cfg.runtime.workers) as ex:
        future_map = {ex.submit(pipeline.process_one_clip, movie, path): (movie, path) for movie, path in tasks}
        for i, future in enumerate(as_completed(future_map), start=1):
            movie, path = future_map[future]
            try:
                result, frames = future.result()
                pipeline.writer.append_result(result)
                if cfg.runtime.save_debug_frames and frames:
                    pipeline.writer.write_debug_frames(path, result.sample_frame_indices, frames)
                if cfg.runtime.copy_sorted_files:
                    pipeline.writer.copy_sorted_file(path, result.scene_label)
                if i % 100 == 0:
                    print(f"[INFO] processed {i}/{len(tasks)}")
            except Exception as e:
                print(f"[ERROR] failed: {path} :: {e}")

    pipeline.writer.finalize_reports()
    print(f"[INFO] done, results saved to: {cfg.output_root}")


if __name__ == "__main__":
    main()
