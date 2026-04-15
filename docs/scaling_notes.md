# Scaling Notes

## Why the current version does not saturate GPU

- `torch` in the current environment is CPU-only, so YOLO/CLIP cannot move to CUDA.
- The pipeline processes one clip at a time and each clip usually contains only a few sampled frames, so GPU kernels are small and bursty.
- Video decode, frame sampling, and quality checks are still CPU work, so a single-threaded or lightly threaded decode path can become the bottleneck before GPU inference fills the card.

## Recommended LAN architecture

Use a controller-worker design.

### Controller node

- runs on the 4090 host
- scans clip inventory
- writes tasks into a shared queue
- receives result rows from workers
- merges rows into `all_results.jsonl` and final manifests

### Worker nodes

- one worker service per machine: 4090, A6000, A8000
- each worker loads YOLO/CLIP once at startup
- each worker pulls clip tasks from the controller
- each worker writes only temporary local debug files, not shared manifests
- each worker returns `ClipResult` payloads to the controller

## Minimal code split to support that design

1. Extract pure clip processing into a stateless worker entrypoint.
2. Keep result writing only on the controller.
3. Replace `ThreadPoolExecutor` over local paths with a task queue.
4. Add per-worker config for device, batch size, and model paths.

This repository now includes the first implementation of that split:

- `run_prefilter_controller.py`
- `run_prefilter_worker.py`
- `prefilter/distributed.py`

The controller checkpoints progress by continuously appending to `all_results.jsonl`.
If the controller restarts, `skip_processed: true` prevents reprocessing completed clips.

## Suggested module additions

- `prefilter/worker_service.py`
  - starts models once
  - exposes `/health` and `/process`
- `prefilter/controller.py`
  - scans tasks
  - assigns tasks to workers
  - collects results and calls `ResultWriter`
- `prefilter/schemas.py`
  - JSON request/response payloads for remote processing

## Recommended transport choices

- simplest: HTTP with FastAPI
- more scalable: Redis queue or ZeroMQ

HTTP is enough for a small three-machine LAN cluster.

## Batch strategy

- group multiple clips into one request per worker
- inside a worker, flatten sampled frames from several clips into a larger YOLO batch
- map detections back to their source clips before classification

This is the biggest code change if your goal is to keep A8000/A6000 busy.
