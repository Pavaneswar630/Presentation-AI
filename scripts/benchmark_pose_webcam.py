"""Measure real webcam capture and pose-pipeline performance for a fixed duration."""

import argparse
import json
import queue
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from video_pipeline.pose_worker import DualThreadedPosePipeline
from video_pipeline.types import PoseFrameResult


def percentile(values: List[float], percentile_value: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int((percentile_value / 100) * len(ordered) + 0.999) - 1))
    return round(ordered[index], 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--duration-seconds", type=float, default=60.0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--latency-budget-ms", type=float, default=22.0)
    parser.add_argument(
        "--model-asset-path",
        type=Path,
        help="Local .task file for MediaPipe Tasks Pose (also configurable via PRES_AI_POSE_MODEL_ASSET_PATH)"
    )
    parser.add_argument("--output", type=Path, help="Optional path to save the JSON measurement")
    args = parser.parse_args()

    if args.duration_seconds <= 0 or args.width <= 0 or args.height <= 0:
        parser.error("duration, width, and height must be positive")

    pipeline = DualThreadedPosePipeline(
        video_source=args.camera_index,
        max_latency_sla_ms=args.latency_budget_ms,
        capture_width=args.width,
        capture_height=args.height,
        model_asset_path=str(args.model_asset_path) if args.model_asset_path else None
    )
    results: List[PoseFrameResult] = []
    results_lock = threading.Lock()
    pipeline.register_callback(
        lambda result: _append_result(results, results_lock, result)
    )

    pipeline.start()
    try:
        startup_deadline = time.monotonic() + 10.0
        while not pipeline.capture_worker.source_opened and time.monotonic() < startup_deadline:
            time.sleep(0.05)
        if not pipeline.capture_worker.source_opened:
            raise RuntimeError(
                f"Could not open webcam index {args.camera_index}; "
                "check the device, permissions, and OpenCV installation."
            )

        while True:
            try:
                pipeline.capture_worker.frame_queue.get_nowait()
            except queue.Empty:
                break

        captured_before = pipeline.capture_worker.total_captured
        dropped_before = pipeline.capture_worker.dropped_frames
        started_at = time.perf_counter()
        deadline = started_at + args.duration_seconds
        time.sleep(max(0.0, deadline - time.perf_counter()))
        elapsed_seconds = args.duration_seconds
        captured_during_window = pipeline.capture_worker.total_captured - captured_before
        dropped_during_window = pipeline.capture_worker.dropped_frames - dropped_before
    finally:
        pipeline.stop()

    with results_lock:
        measured_results = [
            result for result in results
            if started_at <= result.timestamp <= deadline
        ]
    if not measured_results:
        raise RuntimeError(
            f"No webcam frames were processed during the {elapsed_seconds:.1f}s measurement."
        )

    latencies = [result.latency for result in measured_results]
    backend_counts = {}
    for latency in latencies:
        backend_counts[latency.pose_backend] = backend_counts.get(latency.pose_backend, 0) + 1

    report = {
        "measurement_type": "real_webcam",
        "duration_seconds": round(elapsed_seconds, 2),
        "camera_index": args.camera_index,
        "requested_resolution": [args.width, args.height],
        "actual_resolution": pipeline.capture_worker.actual_resolution,
        "captured_frames": captured_during_window,
        "processed_frames": len(measured_results),
        "end_to_end_fps": round(len(measured_results) / elapsed_seconds, 2) if elapsed_seconds else 0.0,
        "capture_ms": {
            "mean": round(statistics.fmean([latency.capture_ms for latency in latencies]), 2) if latencies else None,
            "p95": percentile([latency.capture_ms for latency in latencies], 95)
        },
        "mediapipe_ms": {
            "mean": round(statistics.fmean([latency.mediapipe_ms for latency in latencies]), 2) if latencies else None,
            "p95": percentile([latency.mediapipe_ms for latency in latencies], 95)
        },
        "queue_wait_ms": {
            "mean": round(statistics.fmean([latency.queue_wait_ms for latency in latencies]), 2) if latencies else None,
            "p95": percentile([latency.queue_wait_ms for latency in latencies], 95)
        },
        "total_latency_ms": {
            "mean": round(statistics.fmean([latency.total_latency_ms for latency in latencies]), 2) if latencies else None,
            "p95": percentile([latency.total_latency_ms for latency in latencies], 95)
        },
        "latency_budget_ms": args.latency_budget_ms,
        "frames_within_budget": sum(latency.sla_satisfied for latency in latencies),
        "drop_count": dropped_during_window,
        "pose_backend_frames": backend_counts,
        "mediapipe_pose_detected_frames": sum(
            count for backend, count in backend_counts.items()
            if backend.startswith("mediapipe_")
        )
    }

    output = json.dumps(report, indent=2)
    print(output)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")


def _append_result(
    results: List[PoseFrameResult],
    lock: threading.Lock,
    result: PoseFrameResult
) -> None:
    with lock:
        results.append(result)


if __name__ == "__main__":
    main()
