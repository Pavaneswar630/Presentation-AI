"""Dual-threaded OpenCV and MediaPipe pose worker with configurable latency-budget profiling."""

import logging
import queue
import threading
import time
from typing import Callable, Optional, List, Tuple
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import mediapipe as mp
except ImportError:
    mp = None

from .types import (
    LandmarkPoint,
    KeyLandmarks,
    PostureMetrics,
    LatencyBreakdown,
    PoseFrameResult,
    FramePacket
)
from .camera_stream import FrameCaptureWorker
from .posture_calculator import PostureStabilityCalculator

logger = logging.getLogger("presentation_ai.video_pipeline.pose_worker")


class DualThreadedPosePipeline:
    """Orchestrates multi-threaded video capture and MediaPipe pose estimation.
    
    Separates frame ingestion from pose inference and compares measured frame latency
    with a configurable target. Throughput and latency depend on the runtime hardware.
    """

    def __init__(
        self,
        video_source: int | str = 0,
        model_complexity: int = 1,
        smooth_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        max_latency_sla_ms: float = 22.0,
        drop_stale: bool = True,
        capture_width: Optional[int] = None,
        capture_height: Optional[int] = None,
        model_asset_path: Optional[str] = None
    ):
        self.max_latency_sla_ms = max_latency_sla_ms
        self.model_complexity = model_complexity
        self.smooth_landmarks = smooth_landmarks
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.model_asset_path = model_asset_path

        # Thread 1: Dedicated Capture Worker
        self.capture_worker = FrameCaptureWorker(
            source=video_source,
            queue_maxsize=2,
            drop_stale=drop_stale,
            capture_width=capture_width,
            capture_height=capture_height
        )

        # Posture geometry calculator
        self.posture_calc = PostureStabilityCalculator()

        # Thread 2: Inference Worker State
        self._stop_event = threading.Event()
        self._inference_thread: Optional[threading.Thread] = None
        self._pose_detector = None
        self._pose_api: Optional[str] = None
        self._last_task_timestamp_ms = 0

        # Result callbacks
        self._callbacks: List[Callable[[PoseFrameResult], None]] = []

        # FPS & Telemetry
        self._ema_fps: float = 0.0
        self._last_frame_finish_time: float = 0.0
        self._total_processed: int = 0
        self._sla_violations: int = 0

    @property
    def total_processed(self) -> int:
        return self._total_processed

    @property
    def sla_violations(self) -> int:
        return self._sla_violations

    @property
    def current_fps(self) -> float:
        return round(self._ema_fps, 1)

    def register_callback(self, callback: Callable[[PoseFrameResult], None]) -> None:
        """Registers a listener for processed frame results."""
        self._callbacks.append(callback)

    def start(self) -> None:
        """Starts both capture and inference threads."""
        logger.info("Initializing MediaPipe Pose detector...")
        self._init_mediapipe()

        self.capture_worker.start()

        self._stop_event.clear()
        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            name="PoseInferenceWorkerThread",
            daemon=True
        )
        self._inference_thread.start()
        logger.info("DualThreadedPosePipeline successfully started.")

    def stop(self, timeout: float = 2.0) -> None:
        """Gracefully halts both workers."""
        logger.info("Stopping DualThreadedPosePipeline...")
        self._stop_event.set()

        self.capture_worker.stop(timeout=timeout)

        if self._inference_thread is not None and self._inference_thread.is_alive():
            self._inference_thread.join(timeout=timeout)

        self._close_mediapipe()
        logger.info("DualThreadedPosePipeline stopped.")

    def push_external_frame(self, frame: np.ndarray) -> bool:
        """Helper to pipe external WebSocket frames into the capture worker."""
        return self.capture_worker.push_external_frame(frame)

    def _init_mediapipe(self) -> None:
        """Initializes the MediaPipe Pose graph."""
        if mp is not None and hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            self._pose_detector = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=self.model_complexity,
                smooth_landmarks=self.smooth_landmarks,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence
            )
            self._pose_api = "solutions"
        elif (
            mp is not None
            and hasattr(mp, "tasks")
            and hasattr(mp.tasks, "vision")
            and hasattr(mp.tasks.vision, "PoseLandmarker")
        ):
            if not self.model_asset_path:
                logger.warning(
                    "MediaPipe Tasks Pose is available but no model asset is configured. "
                    "Set PRES_AI_POSE_MODEL_ASSET_PATH or pass model_asset_path; "
                    "using synthetic landmark fallback."
                )
                self._pose_detector = None
                self._pose_api = None
                return

            options = mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=self.model_asset_path),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence
            )
            self._pose_detector = mp.tasks.vision.PoseLandmarker.create_from_options(options)
            self._pose_api = "tasks"
        else:
            logger.warning(
                "MediaPipe Pose solution not found or not installed. "
                "Using synthetic landmark fallback."
            )
            self._pose_detector = None
            self._pose_api = None

    def _close_mediapipe(self) -> None:
        """Releases native MediaPipe graph resources."""
        if self._pose_detector is not None:
            try:
                self._pose_detector.close()
            except Exception as e:
                logger.error(f"Error closing MediaPipe detector: {e}")
            finally:
                self._pose_detector = None
                self._pose_api = None

    def _inference_loop(self) -> None:
        """Continuous inference worker loop running on Thread 2."""
        while not self._stop_event.is_set():
            try:
                # Wait briefly for freshest frame from Thread 1
                packet: FramePacket = self.capture_worker.frame_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            result = self.process_frame(packet)
            self._total_processed += 1

            if not result.latency.sla_satisfied:
                self._sla_violations += 1
                logger.debug(
                    f"Latency budget exceeded on frame #{result.sequence_id}: "
                    f"{result.latency.total_latency_ms:.2f}ms > {self.max_latency_sla_ms}ms"
                )

            # Dispatch to subscribers
            for cb in self._callbacks:
                try:
                    cb(result)
                except Exception as ex:
                    logger.exception(f"Error in result callback: {ex}")

    def process_frame(self, packet: FramePacket) -> PoseFrameResult:
        """Performs high-efficiency inference and latency accounting on a single frame."""
        t_capture_pop = time.perf_counter()
        queued_at = packet.enqueued_at or packet.timestamp
        queue_wait_ms = max(0.0, (t_capture_pop - queued_at) * 1000.0)

        t_pre_infer = time.perf_counter()
        landmarks, color_convert_ms, mediapipe_ms, pose_backend = (
            self._extract_landmarks_with_timing(packet.frame, packet.timestamp)
        )
        t_post_infer = time.perf_counter()
        inference_latency_ms = (t_post_infer - t_pre_infer) * 1000.0

        t_pre_calc = time.perf_counter()
        posture = self.posture_calc.calculate(landmarks, packet.timestamp)
        t_post_calc = time.perf_counter()
        posture_calc_ms = (t_post_calc - t_pre_calc) * 1000.0

        capture_started_at = packet.timestamp - (packet.capture_ms / 1000.0)
        total_latency_ms = (t_post_calc - capture_started_at) * 1000.0
        sla_satisfied = total_latency_ms <= self.max_latency_sla_ms

        now = time.perf_counter()
        if self._last_frame_finish_time > 0:
            frame_dt = now - self._last_frame_finish_time
            if frame_dt > 0:
                inst_fps = 1.0 / frame_dt
                self._ema_fps = (
                    inst_fps if self._ema_fps == 0.0
                    else 0.1 * inst_fps + 0.9 * self._ema_fps
                )
        self._last_frame_finish_time = now

        latency = LatencyBreakdown(
            capture_ms=packet.capture_ms,
            inference_ms=inference_latency_ms,
            posture_calc_ms=posture_calc_ms,
            total_latency_ms=total_latency_ms,
            sla_satisfied=sla_satisfied,
            queue_wait_ms=queue_wait_ms,
            color_convert_ms=color_convert_ms,
            mediapipe_ms=mediapipe_ms,
            drop_count=self.capture_worker.dropped_frames,
            pose_backend=pose_backend
        )

        return PoseFrameResult(
            sequence_id=packet.sequence_id,
            timestamp=packet.timestamp,
            latency=latency,
            pipeline_fps=self._ema_fps,
            landmarks=landmarks,
            posture=posture
        )

    def _extract_landmarks(self, frame: np.ndarray) -> KeyLandmarks:
        """Extracts key landmarks from raw frame using MediaPipe or synthetic fallback."""
        landmarks, _, _, _ = self._extract_landmarks_with_timing(frame)
        return landmarks

    def _extract_landmarks_with_timing(
        self, frame: np.ndarray, timestamp: Optional[float] = None
    ) -> Tuple[KeyLandmarks, float, float, str]:
        """Returns landmarks with separately measured color-conversion and pose time."""
        color_convert_ms = 0.0
        mediapipe_ms = 0.0
        if self._pose_detector is not None:
            try:
                conversion_started_at = time.perf_counter()
                if cv2 is not None:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                else:
                    rgb_frame = frame
                color_convert_ms = (
                    time.perf_counter() - conversion_started_at
                ) * 1000.0

                inference_started_at = time.perf_counter()
                if self._pose_api == "tasks":
                    image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb_frame
                    )
                    timestamp_ms = max(
                        int((timestamp or time.perf_counter()) * 1000),
                        self._last_task_timestamp_ms + 1
                    )
                    results = self._pose_detector.detect_for_video(image, timestamp_ms)
                    self._last_task_timestamp_ms = timestamp_ms
                    raw_landmarks = (
                        results.pose_landmarks[0]
                        if results and results.pose_landmarks
                        else None
                    )
                else:
                    results = self._pose_detector.process(rgb_frame)
                    raw_landmarks = (
                        results.pose_landmarks.landmark
                        if results and results.pose_landmarks
                        else None
                    )
                mediapipe_ms = (
                    time.perf_counter() - inference_started_at
                ) * 1000.0

                if raw_landmarks:
                    return (
                        self._map_mediapipe_landmarks(raw_landmarks),
                        color_convert_ms,
                        mediapipe_ms,
                        f"mediapipe_{self._pose_api}"
                    )
            except Exception as e:
                logger.error(f"Inference error in MediaPipe Pose: {e}")

        return (
            self._create_simulated_landmarks(),
            color_convert_ms,
            mediapipe_ms,
            "synthetic_fallback"
        )

    def _map_mediapipe_landmarks(self, raw_landmarks) -> KeyLandmarks:
        """Maps MediaPipe 33-landmark schema into presentation posture geometry."""
        def pt(idx: int) -> Optional[LandmarkPoint]:
            if idx < len(raw_landmarks):
                lm = raw_landmarks[idx]
                return LandmarkPoint(x=lm.x, y=lm.y, z=lm.z, visibility=lm.visibility)
            return None

        left_sh = pt(11)
        right_sh = pt(12)
        left_hp = pt(23)
        right_hp = pt(24)

        # Midpoint of shoulders
        mid_sh = None
        if left_sh and right_sh:
            mid_sh = LandmarkPoint(
                x=(left_sh.x + right_sh.x) / 2.0,
                y=(left_sh.y + right_sh.y) / 2.0,
                z=(left_sh.z + right_sh.z) / 2.0,
                visibility=min(left_sh.visibility, right_sh.visibility)
            )

        # Midpoint of hips
        mid_hp = None
        if left_hp and right_hp:
            mid_hp = LandmarkPoint(
                x=(left_hp.x + right_hp.x) / 2.0,
                y=(left_hp.y + right_hp.y) / 2.0,
                z=(left_hp.z + right_hp.z) / 2.0,
                visibility=min(left_hp.visibility, right_hp.visibility)
            )

        return KeyLandmarks(
            left_shoulder=left_sh,
            right_shoulder=right_sh,
            mid_shoulder=mid_sh,
            mid_hip=mid_hp,
            left_wrist=pt(15),
            right_wrist=pt(16),
            left_elbow=pt(13),
            right_elbow=pt(14),
            nose=pt(0)
        )

    def _create_simulated_landmarks(self) -> KeyLandmarks:
        """Generates realistic baseline landmarks when running without camera/hardware."""
        return KeyLandmarks(
            left_shoulder=LandmarkPoint(x=0.38, y=0.40, z=-0.15, visibility=0.99),
            right_shoulder=LandmarkPoint(x=0.62, y=0.40, z=-0.15, visibility=0.99),
            mid_shoulder=LandmarkPoint(x=0.50, y=0.40, z=-0.15, visibility=0.99),
            mid_hip=LandmarkPoint(x=0.50, y=0.75, z=-0.10, visibility=0.95),
            left_wrist=LandmarkPoint(x=0.32, y=0.65, z=-0.05, visibility=0.92),
            right_wrist=LandmarkPoint(x=0.68, y=0.65, z=-0.05, visibility=0.92),
            left_elbow=LandmarkPoint(x=0.34, y=0.52, z=-0.10, visibility=0.95),
            right_elbow=LandmarkPoint(x=0.66, y=0.52, z=-0.10, visibility=0.95),
            nose=LandmarkPoint(x=0.50, y=0.25, z=-0.20, visibility=0.99)
        )
