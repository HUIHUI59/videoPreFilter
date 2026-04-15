from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Deque, Dict, List, Tuple
from urllib import error, request

from .config import AppConfig, RemoteWorkerConfig
from .pipeline import PrefilterPipeline


def _json_request(url: str, payload: Dict, timeout_sec: int) -> Dict:
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


class PrefilterController:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.pipeline = PrefilterPipeline(cfg)
        self.tasks: Deque[Tuple[str, Path]] = deque(self.pipeline.list_tasks())
        self.task_lock = threading.Lock()
        self.results_lock = threading.Lock()
        self.progress_path = self.cfg.output_root / "logs" / "controller_progress.json"
        self.stats = {
            "total": len(self.tasks),
            "completed": 0,
            "failed": 0,
            "started_at": time.time(),
        }
        self._progress_since_flush = 0

    def run(self) -> None:
        print(f"[INFO] controller found {self.stats['total']} clips to process")
        workers = []

        if self.cfg.distributed.local_worker_enabled:
            for idx in range(max(1, self.cfg.runtime.workers)):
                name = f"local-{idx + 1}"
                thread = threading.Thread(
                    target=self._local_worker_loop,
                    args=(name, max(1, self.cfg.distributed.local_batch_size)),
                    daemon=True,
                )
                workers.append(thread)

        for remote in self.cfg.distributed.remote_workers:
            if not remote.enabled:
                continue
            for idx in range(max(1, remote.concurrency)):
                name = f"{remote.name}-{idx + 1}"
                thread = threading.Thread(target=self._remote_worker_loop, args=(remote, name), daemon=True)
                workers.append(thread)

        if not workers:
            raise RuntimeError("No controller workers configured. Enable local_worker_enabled or remote_workers.")

        for thread in workers:
            thread.start()
        for thread in workers:
            thread.join()

        self.pipeline.writer.finalize_reports()
        self._flush_progress(force=True)
        print(f"[INFO] controller done, results saved to: {self.cfg.output_root}")

    def _take_batch(self, batch_size: int) -> List[Tuple[str, Path]]:
        with self.task_lock:
            batch = []
            for _ in range(batch_size):
                if not self.tasks:
                    break
                batch.append(self.tasks.popleft())
            return batch

    def _return_batch(self, batch: List[Tuple[str, Path]]) -> None:
        if not batch:
            return
        with self.task_lock:
            for item in reversed(batch):
                self.tasks.appendleft(item)

    def _local_worker_loop(self, worker_name: str, batch_size: int) -> None:
        while True:
            batch = self._take_batch(batch_size)
            if not batch:
                return
            try:
                results = self.pipeline.process_batch(batch)
                self._handle_results(results, worker_name)
            except Exception as e:
                print(f"[WARN] local worker {worker_name} failed: {e}")
                self._return_batch(batch)
                time.sleep(self.cfg.distributed.controller_poll_interval_sec)

    def _remote_worker_loop(self, remote: RemoteWorkerConfig, worker_name: str) -> None:
        health_url = remote.base_url.rstrip("/") + "/health"
        process_url = remote.base_url.rstrip("/") + "/process_batch"

        while True:
            batch = self._take_batch(max(1, remote.batch_size))
            if not batch:
                return

            payload = {
                "tasks": [{"movie": movie, "clip_key": self.pipeline.clip_key(path)} for movie, path in batch]
            }
            try:
                response = _json_request(process_url, payload, remote.timeout_sec)
                rows = response.get("results", [])
                results = [(row, []) for row in rows]
                self._handle_remote_rows(results, worker_name)
            except error.URLError as e:
                print(f"[WARN] remote worker {worker_name} unreachable: {e}. health={health_url}")
                self._return_batch(batch)
                time.sleep(self.cfg.distributed.controller_poll_interval_sec)
            except Exception as e:
                print(f"[WARN] remote worker {worker_name} failed: {e}")
                self._return_batch(batch)
                time.sleep(self.cfg.distributed.controller_poll_interval_sec)

    def _handle_results(self, results: List[Tuple], worker_name: str) -> None:
        with self.results_lock:
            for result, frames in results:
                self.pipeline.writer.append_result(result)
                if self.cfg.runtime.save_debug_frames and frames:
                    clip_path = self.cfg.clips_root / result.clip_key
                    self.pipeline.writer.write_debug_frames(clip_path, result.sample_frame_indices, frames)
                if self.cfg.runtime.copy_sorted_files:
                    clip_path = self.cfg.clips_root / result.clip_key
                    self.pipeline.writer.copy_sorted_file(clip_path, result.scene_label)
                self.stats["completed"] += 1
                self._progress_since_flush += 1
            self._flush_progress()
            if self.stats["completed"] % 100 == 0:
                print(f"[INFO] processed {self.stats['completed']}/{self.stats['total']} via {worker_name}")

    def _handle_remote_rows(self, results: List[Tuple[Dict, List]], worker_name: str) -> None:
        with self.results_lock:
            for row, _ in results:
                self.pipeline.writer.pending_rows.append(row)
                clip_key = row.get("clip_key") or row.get("clip_path")
                if clip_key:
                    self.pipeline.writer.processed_paths.add(clip_key)
                self.stats["completed"] += 1
                self._progress_since_flush += 1
            if len(self.pipeline.writer.pending_rows) >= self.pipeline.writer.flush_interval:
                self.pipeline.writer.flush()
            self._flush_progress()
            if self.stats["completed"] % 100 == 0:
                print(f"[INFO] processed {self.stats['completed']}/{self.stats['total']} via {worker_name}")

    def _flush_progress(self, force: bool = False) -> None:
        if not force and self._progress_since_flush < max(1, self.cfg.distributed.progress_flush_interval):
            return
        elapsed = max(1e-6, time.time() - self.stats["started_at"])
        payload = {
            "total": self.stats["total"],
            "completed": self.stats["completed"],
            "failed": self.stats["failed"],
            "remaining": max(0, self.stats["total"] - self.stats["completed"]),
            "clips_per_sec": round(self.stats["completed"] / elapsed, 4),
            "updated_at": time.time(),
        }
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        self.progress_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self._progress_since_flush = 0


class PrefilterWorkerService:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.pipeline = PrefilterPipeline(cfg)
        self.semaphore = threading.Semaphore(max(1, cfg.distributed.worker_max_concurrency))

    def run(self) -> None:
        service = self

        class Handler(BaseHTTPRequestHandler):
            def _send_json(self, payload: Dict, status: int = 200) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path != "/health":
                    self._send_json({"error": "not_found"}, status=404)
                    return
                self._send_json(
                    {
                        "ok": True,
                        "worker_name": service.cfg.distributed.worker_name,
                        "clips_root": service.cfg.clips_root.as_posix(),
                        "yolo_device": service.pipeline.detector.device,
                        "clip_device": service.pipeline.scene_scorer.device,
                    }
                )

            def do_POST(self) -> None:
                if self.path != "/process_batch":
                    self._send_json({"error": "not_found"}, status=404)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                payload = json.loads(body)
                tasks = payload.get("tasks", [])
                parsed_tasks = []
                for item in tasks:
                    clip_key = item["clip_key"]
                    movie = item.get("movie") or Path(clip_key).parts[0]
                    parsed_tasks.append((movie, service.cfg.clips_root / clip_key))

                with service.semaphore:
                    results = service.pipeline.process_batch(parsed_tasks)
                rows = [asdict(result) for result, _ in results]
                self._send_json({"results": rows})

            def log_message(self, format: str, *args) -> None:
                return

        server = ThreadingHTTPServer((self.cfg.distributed.worker_host, self.cfg.distributed.worker_port), Handler)
        print(
            f"[INFO] worker service listening on "
            f"{self.cfg.distributed.worker_host}:{self.cfg.distributed.worker_port}"
        )
        server.serve_forever()
