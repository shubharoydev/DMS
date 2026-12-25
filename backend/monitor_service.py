"""
Single-instance real-time webcam monitoring service for FastAPI.

Reuses HeadPoseEstimator, DriverStateTracker, AlarmManager, and draw_detections
directly from src/webcam_demo.py so there is zero duplication of ML or alert logic,
and guarantees only ONE cv2.VideoCapture instance can be opened at a time.
"""

from __future__ import annotations

import base64
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from webcam_demo import (  # noqa: E402
    AlarmManager,
    DriverStateTracker,
    HeadPoseEstimator,
    HeadPoseResult,
    STATUS_COLORS,
    draw_detections,
)


COLOR_TO_STATE = {
    STATUS_COLORS["GREEN"]: "GREEN",
    STATUS_COLORS["YELLOW"]: "YELLOW",
    STATUS_COLORS["RED"]: "RED",
    STATUS_COLORS["GREY"]: "GREY",
}


class DMSMonitorService:
    """Thread-safe singleton managing the YOLO model and optional single webcam loop."""

    def __init__(self) -> None:
        self.model_path = PROJECT_ROOT / "best_dms_yolov8.pt"
        self.landmarker_path = PROJECT_ROOT / "models" / "face_landmarker.task"

        if not self.model_path.exists():
            raise FileNotFoundError(f"YOLO model not found: {self.model_path}")

        self._yolo_lock = threading.Lock()
        self.model = YOLO(str(self.model_path))
        self.names: Dict[int, str] = self.model.names

        # Monitoring state (single camera guard)
        self._state_lock = threading.Lock()
        self._running = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_error: Optional[str] = None

        # Configurable runtime parameters
        self.camera_index = 0
        self.conf = 0.35
        self.imgsz = 640
        self.drowsy_seconds = 1.5
        self.head_down_pitch = -15.0
        self.head_down_seconds = 1.5
        self.pose_smoothing = 0.35
        self.alarm_interval = 1.2
        self.alert_cooldown = 3.0

        self._alarm: Optional[AlarmManager] = None
        self._latest_jpeg: Optional[bytes] = None
        self._latest_telemetry: Dict[str, Any] = self._idle_telemetry()

    def _idle_telemetry(self) -> Dict[str, Any]:
        return {
            "monitoring": False,
            "status_code": "GREY",
            "status_label": "MONITORING STOPPED",
            "alerts": [],
            "detections": [],
            "detection_counts": {},
            "fps": 0.0,
            "conf": self.conf,
            "muted": self._alarm.muted if self._alarm else False,
            "pose": {"valid": False, "pitch": None, "yaw": None, "roll": None},
            "head_down_duration": 0.0,
            "head_down_seconds": self.head_down_seconds,
            "head_down_pitch": self.head_down_pitch,
            "closed_eye_duration": 0.0,
            "drowsy_seconds": self.drowsy_seconds,
            "error": self._last_error,
            "timestamp": time.time(),
        }

    @property
    def is_running(self) -> bool:
        with self._state_lock:
            return self._running

    def start(self, camera_index: int = 0) -> Dict[str, Any]:
        with self._state_lock:
            if self._running:
                return {"started": True, "already_running": True, "telemetry": self._latest_telemetry}
            self.camera_index = camera_index
            self._last_error = None
            self._stop_event.clear()
            self._running = True
            self._thread = threading.Thread(
                target=self._capture_loop, name="DMS-WebcamLoop", daemon=True
            )
            self._thread.start()
        return {"started": True, "already_running": False}

    def stop(self) -> Dict[str, Any]:
        thread_to_join: Optional[threading.Thread] = None
        with self._state_lock:
            if not self._running:
                return {"stopped": True, "already_stopped": True}
            self._stop_event.set()
            thread_to_join = self._thread

        if thread_to_join is not None and thread_to_join.is_alive():
            thread_to_join.join(timeout=3.0)

        with self._state_lock:
            self._running = False
            self._latest_jpeg = None
            self._latest_telemetry = self._idle_telemetry()
        return {"stopped": True, "already_stopped": False}

    def set_mute(self, muted: bool) -> Dict[str, Any]:
        with self._state_lock:
            if self._alarm is not None:
                self._alarm.muted = muted
            self._latest_telemetry["muted"] = muted
        return {"muted": muted}

    def update_config(
        self,
        conf: Optional[float] = None,
        head_down_pitch: Optional[float] = None,
        head_down_seconds: Optional[float] = None,
        drowsy_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._state_lock:
            if conf is not None:
                self.conf = float(np.clip(conf, 0.05, 0.95))
            if head_down_pitch is not None:
                self.head_down_pitch = float(np.clip(head_down_pitch, -45.0, -5.0))
            if head_down_seconds is not None:
                self.head_down_seconds = float(np.clip(head_down_seconds, 0.3, 10.0))
            if drowsy_seconds is not None:
                self.drowsy_seconds = float(np.clip(drowsy_seconds, 0.3, 10.0))
            self._latest_telemetry["conf"] = self.conf
            self._latest_telemetry["head_down_pitch"] = self.head_down_pitch
            self._latest_telemetry["head_down_seconds"] = self.head_down_seconds
            self._latest_telemetry["drowsy_seconds"] = self.drowsy_seconds
        return {
            "conf": self.conf,
            "head_down_pitch": self.head_down_pitch,
            "head_down_seconds": self.head_down_seconds,
            "drowsy_seconds": self.drowsy_seconds,
        }

    def get_telemetry(self) -> Dict[str, Any]:
        with self._state_lock:
            return dict(self._latest_telemetry)

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._state_lock:
            return self._latest_jpeg

    def analyze_image(self, image_bytes: bytes, conf: float = 0.35) -> Dict[str, Any]:
        """Run real YOLOv8 inference on an uploaded image (no mocks)."""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid or unsupported image file.")

        conf = float(np.clip(conf, 0.05, 0.95))
        t0 = time.perf_counter()
        with self._yolo_lock:
            results = self.model.predict(
                source=frame,
                conf=conf,
                imgsz=self.imgsz,
                verbose=False,
            )
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        annotated = frame.copy()
        draw_detections(annotated, results, self.names)

        detections: List[Dict[str, Any]] = []
        counts: Dict[str, int] = {}
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                cls_id = int(box.cls[0].item())
                score = float(box.conf[0].item())
                cls_name = self.names.get(cls_id, str(cls_id))
                x1, y1, x2, y2 = [round(v, 1) for v in box.xyxy[0].tolist()]
                detections.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(score, 4),
                    "bbox": [x1, y1, x2, y2],
                })
                counts[cls_name] = counts.get(cls_name, 0) + 1

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        ok, buf = cv2.imencode(".png", annotated)
        if not ok:
            raise RuntimeError("Failed to encode annotated image.")

        h, w = frame.shape[:2]
        return {
            "width": w,
            "height": h,
            "conf_threshold": conf,
            "inference_ms": inference_ms,
            "total_detections": len(detections),
            "class_counts": counts,
            "detections": detections,
            "annotated_image_base64": "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii"),
        }

    def _capture_loop(self) -> None:
        pose_estimator: Optional[HeadPoseEstimator] = None
        cap: Optional[cv2.VideoCapture] = None
        alarm = AlarmManager(
            repeat_interval_sec=self.alarm_interval,
            alert_cooldown_sec=self.alert_cooldown,
        )
        with self._state_lock:
            self._alarm = alarm

        try:
            pose_estimator = HeadPoseEstimator(
                model_path=self.landmarker_path,
                smoothing_alpha=self.pose_smoothing,
            )

            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(self.camera_index)
            if not cap.isOpened():
                raise RuntimeError(
                    f"Could not open laptop camera (index {self.camera_index}). "
                    "Close other apps using the webcam and try again."
                )

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            tracker = DriverStateTracker(
                drowsy_seconds=self.drowsy_seconds,
                head_down_pitch=self.head_down_pitch,
                head_down_seconds=self.head_down_seconds,
            )

            fps_smooth = 0.0
            prev_time = time.perf_counter()

            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.03)
                    continue

                frame = cv2.flip(frame, 1)

                # Sync live config updates
                with self._state_lock:
                    conf = self.conf
                    tracker.drowsy_seconds = self.drowsy_seconds
                    tracker.head_down_pitch = self.head_down_pitch
                    tracker.head_down_seconds = self.head_down_seconds

                pose: HeadPoseResult = pose_estimator.estimate(frame)

                with self._yolo_lock:
                    results = self.model.predict(
                        source=frame,
                        conf=conf,
                        imgsz=self.imgsz,
                        verbose=False,
                    )

                detected_classes, det_pairs = draw_detections(frame, results, self.names)

                now = time.monotonic()
                status_label, status_color, alerts, alarm_events = tracker.update(
                    detected_classes, pose, now
                )
                alarm.update(alarm_events)

                curr_time = time.perf_counter()
                inst_fps = 1.0 / max(curr_time - prev_time, 1e-6)
                prev_time = curr_time
                fps_smooth = inst_fps if fps_smooth == 0.0 else 0.85 * fps_smooth + 0.15 * inst_fps

                det_counts: Dict[str, int] = {}
                det_list: List[Dict[str, Any]] = []
                for cls_name, score in det_pairs:
                    det_counts[cls_name] = det_counts.get(cls_name, 0) + 1
                    det_list.append({"class_name": cls_name, "confidence": round(score, 3)})

                ok_jpg, jpg_buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                status_code = COLOR_TO_STATE.get(status_color, "GREY")

                telemetry = {
                    "monitoring": True,
                    "status_code": status_code,
                    "status_label": status_label,
                    "alerts": alerts,
                    "detections": det_list,
                    "detection_counts": det_counts,
                    "fps": round(fps_smooth, 1),
                    "conf": conf,
                    "muted": alarm.muted,
                    "pose": {
                        "valid": pose.valid,
                        "pitch": round(pose.pitch, 1) if pose.pitch is not None else None,
                        "yaw": round(pose.yaw, 1) if pose.yaw is not None else None,
                        "roll": round(pose.roll, 1) if pose.roll is not None else None,
                    },
                    "head_down_duration": round(tracker.head_down_duration, 2),
                    "head_down_seconds": tracker.head_down_seconds,
                    "head_down_pitch": tracker.head_down_pitch,
                    "closed_eye_duration": round(tracker.closed_duration, 2),
                    "drowsy_seconds": tracker.drowsy_seconds,
                    "error": None,
                    "timestamp": time.time(),
                }

                with self._state_lock:
                    if ok_jpg:
                        self._latest_jpeg = jpg_buf.tobytes()
                    self._latest_telemetry = telemetry

        except Exception as exc:
            with self._state_lock:
                self._last_error = str(exc)
                self._latest_telemetry = self._idle_telemetry()
        finally:
            alarm.stop()
            if pose_estimator is not None:
                pose_estimator.close()
            if cap is not None:
                cap.release()
            with self._state_lock:
                self._running = False
                self._alarm = None
                self._latest_jpeg = None
                self._latest_telemetry = self._idle_telemetry()
