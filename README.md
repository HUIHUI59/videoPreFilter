# Video Prefilter v2

## Project structure

```text
video_prefilter_v2/
  config.yaml
  requirements.txt
  run_prefilter.py
  README.md
  prefilter/
    __init__.py
    cli.py
    config.py
    types.py
    video_io.py
    quality.py
    detectors.py
    classifier.py
    exporter.py
    pipeline.py
```

## Improvements in v2

- modularized into multiple files
- all tunable thresholds moved to `config.yaml`
- `reject_quality` reason counts are summarized in `summary.json`
- streaming result writing to `manifests/all_results.jsonl`
- optional skip of already processed clips for resume support
- less aggressive quality rejection: except for `too_short` and `read_failed`, a clip is rejected only when the number of penalty reasons reaches `reject_min_reasons`

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python run_prefilter.py --config config.yaml
```

## Distributed run

Worker node:

```bash
python run_prefilter_worker.py --config config.yaml
```

Controller node:

```bash
python run_prefilter_controller.py --config config.yaml
```

Controller progress is checkpointed in `output_v2/logs/controller_progress.json`.
Completed clips are still tracked by `manifests/all_results.jsonl`, so restarting the controller will skip already finished work when `skip_processed: true`.

## Useful overrides

```bash
python run_prefilter.py --config config.yaml --workers 4 --save-debug-frames
python run_prefilter.py --config config.yaml --blur-threshold 30 --dark-threshold 12 --reject-min-reasons 3
python run_prefilter.py --config config.yaml --no-skip-processed
python run_prefilter.py --config config.yaml --yolo-device cuda:0 --yolo-batch-size 32 --yolo-imgsz 640
```

## GPU notes

- current detection/scoring modules now support explicit device selection via `yolo_device` and `clip_device`
- if `torch` is CPU-only, the pipeline will log a fallback to `cpu`
- for NVIDIA machines, install a CUDA-enabled `torch`; otherwise YOLO/CLIP cannot actually use the GPU even if the machine has one
- the distributed worker processes clips in batches, which gives YOLO/CLIP a better chance to use the GPU than one-clip-at-a-time execution

## Output

- `manifests/all_results.jsonl`
- `manifests/person_static.jsonl`
- `manifests/person_action.jsonl`
- `manifests/scenery.jsonl`
- `manifests/reject_quality.jsonl`
- `manifests/uncertain.jsonl`
- `manifests/summary.json`

`summary.json` now includes:

- `by_label`
- `reject_quality_reason_counts`
- `reject_quality_reason_combinations`

## Recommended tuning order

1. inspect `reject_quality_reason_counts`
2. lower `blur_threshold`, `dark_threshold`, `contrast_threshold` if over-rejecting
3. increase `reject_min_reasons` to 3 if you still see too many false rejects
4. only enable CLIP after the quality filter becomes stable
