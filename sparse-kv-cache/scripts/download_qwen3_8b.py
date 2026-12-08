#!/usr/bin/env python3
"""Resumable downloader for Qwen/Qwen3-8B with progress monitoring and manifest verification."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ID = "Qwen/Qwen3-8B"
LOCAL_DIR = Path("/models/Qwen3-8B")
MANIFEST_PATHS = [
    LOCAL_DIR / ".download_manifest.json",
    Path("/workspace/logs/qwen3_8b_download_manifest.json"),
]
PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")
PROXY_URL = "http://127.0.0.1:29173"
REQUIRED_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
    "model-00001-of-00005.safetensors",
    "model-00002-of-00005.safetensors",
    "model-00003-of-00005.safetensors",
    "model-00004-of-00005.safetensors",
    "model-00005-of-00005.safetensors",
]


def dir_stats(target: Path) -> Tuple[int, int]:
    """Return total byte size (including incomplete cache files) and completed shard count."""
    total_bytes = 0
    shard_count = 0
    if not target.exists():
        return 0, 0
    for root, _, filenames in os.walk(target):
        root_path = Path(root)
        in_cache = ".cache" in root_path.parts
        for name in filenames:
            fpath = root_path / name
            try:
                total_bytes += fpath.stat().st_size
            except OSError:
                continue
            if not in_cache and name.endswith(".safetensors"):
                shard_count += 1
    return total_bytes, shard_count


def monitor_progress(target: Path, stop_event: threading.Event, interval_sec: float = 10.0) -> None:
    """Periodically emit timestamped download progress to stdout for docker logs."""
    prev_bytes, _ = dir_stats(target)
    prev_time = time.monotonic()
    while not stop_event.wait(interval_sec):
        now_bytes, shards = dir_stats(target)
        now_time = time.monotonic()
        dt = max(now_time - prev_time, 1e-6)
        rate_mb_s = (now_bytes - prev_bytes) / dt / (1024 * 1024)
        total_gib = now_bytes / (1024 ** 3)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(
            f"[{ts}] downloaded={total_gib:.3f} GiB | rate={rate_mb_s:.2f} MB/s | shards={shards}/5",
            flush=True,
        )
        prev_bytes = now_bytes
        prev_time = now_time


def configure_proxy(proxy_url: str | None) -> None:
    """Set or clear HTTP/HTTPS proxy environment variables."""
    for key in PROXY_VARS:
        if proxy_url is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = proxy_url


def run_download(endpoint: str, proxy_url: str | None) -> None:
    """Execute huggingface_hub.snapshot_download against the specified endpoint."""
    configure_proxy(proxy_url)
    os.environ["HF_ENDPOINT"] = endpoint
    from huggingface_hub import snapshot_download

    print(
        f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Starting download: "
        f"repo={REPO_ID}, endpoint={endpoint}, proxy={proxy_url or 'none'}, local_dir={LOCAL_DIR}",
        flush=True,
    )
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=str(LOCAL_DIR),
        endpoint=endpoint,
        max_workers=4,
        etag_timeout=30,
    )


def verify_and_collect_files(target: Path) -> Tuple[int, List[Dict[str, object]]]:
    """Validate required model files exist and are non-empty, returning total size and metadata."""
    missing_or_empty = []
    for rel in REQUIRED_FILES:
        fpath = target / rel
        if not fpath.is_file() or fpath.stat().st_size <= 0:
            missing_or_empty.append(rel)
    if missing_or_empty:
        raise RuntimeError(f"Missing or empty required model files: {missing_or_empty}")

    files: List[Dict[str, object]] = []
    total_bytes = 0
    for fpath in sorted(target.rglob("*")):
        if not fpath.is_file():
            continue
        rel_parts = fpath.relative_to(target).parts
        if ".cache" in rel_parts or fpath.name == ".download_manifest.json":
            continue
        size = fpath.stat().st_size
        total_bytes += size
        files.append({"path": str(fpath.relative_to(target)), "bytes": size})
    return total_bytes, files


def main() -> int:
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    stop_event = threading.Event()
    monitor_thread = threading.Thread(
        target=monitor_progress, args=(LOCAL_DIR, stop_event, 10.0), daemon=True
    )
    monitor_thread.start()

    attempts = [
        ("https://hf-mirror.com", None),
        ("https://huggingface.co", PROXY_URL),
    ]
    start_time = time.monotonic()
    endpoint_used = None
    last_error: Exception | None = None

    try:
        for endpoint, proxy_url in attempts:
            try:
                run_download(endpoint=endpoint, proxy_url=proxy_url)
                endpoint_used = endpoint
                break
            except Exception as exc:
                last_error = exc
                print(
                    f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                    f"Attempt failed for endpoint={endpoint}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
        if endpoint_used is None:
            raise RuntimeError(f"All download attempts failed: {last_error}")

        total_bytes, files = verify_and_collect_files(LOCAL_DIR)
        elapsed = time.monotonic() - start_time
        manifest = {
            "repo_id": REPO_ID,
            "local_dir": str(LOCAL_DIR),
            "endpoint_used": endpoint_used,
            "elapsed_seconds": round(elapsed, 2),
            "total_bytes": total_bytes,
            "total_gib": round(total_bytes / (1024 ** 3), 4),
            "file_count": len(files),
            "files": files,
            "status": "completed",
            "completed_at": datetime.now().isoformat(timespec="seconds"),
        }
        payload = json.dumps(manifest, indent=2) + "\n"
        for out_path in MANIFEST_PATHS:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(payload, encoding="utf-8")

        print(
            f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Download completed: "
            f"{manifest['total_gib']} GiB across {len(files)} files in {elapsed:.1f}s via {endpoint_used}",
            flush=True,
        )
        return 0
    finally:
        stop_event.set()
        monitor_thread.join(timeout=2.0)


if __name__ == "__main__":
    raise SystemExit(main())
