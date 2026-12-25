"""
Real-Time Driver Monitoring System (DMS) — Laptop Webcam Demonstration
----------------------------------------------------------------------
Uses the trained YOLOv8 object detection model (best_dms_yolov8.pt) to detect:
  0: Open Eye
  1: Closed Eye
  2: Cigarette
  3: Phone
  4: Seatbelt

Displays bounding boxes, class labels, confidence scores, FPS, and real-time
driver safety alerts (drowsiness, phone distraction, smoking, seatbelt status).

Keyboard Controls:
  q / ESC : Quit
  + / =   : Increase confidence threshold (+0.05)
  - / _   : Decrease confidence threshold (-0.05)
  m       : Toggle audio alert mute
  s       : Save annotated screenshot to outputs/screenshots/
  r       : Toggle video recording to outputs/recordings/
"""

from __future__ import annotations

import argparse
import math
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from ultralytics import YOLO

try:
    import winsound
except ImportError:
    winsound = None


FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# BGR colors per YOLO class
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Open Eye": (60, 200, 60),      # Green
    "Closed Eye": (0, 60, 255),     # Red
    "Cigarette": (0, 140, 255),     # Orange
    "Phone": (0, 0, 255),           # Bright Red
    "Seatbelt": (255, 190, 0),      # Cyan-Blue
}

# BGR status banner colors
STATUS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "GREEN": (40, 165, 40),
    "YELLOW": (0, 185, 230),
    "RED": (0, 0, 220),
    "GREY": (115, 115, 115),
}


@dataclass
class HeadPoseResult:
    valid: bool
    pitch: Optional[float] = None  # degrees: negative = looking down, positive = looking up
    yaw: Optional[float] = None    # degrees: left/right turn
    roll: Optional[float] = None   # degrees: head tilt


def rotation_matrix_to_euler_deg(rot: np.ndarray) -> Tuple[float, float, float]:
    """
    Convert a 3x3 MediaPipe facial transformation rotation matrix (OpenGL
    right-handed camera coords: +X right, +Y up, +Z toward viewer) into
    (pitch, yaw, roll) in degrees.

    Sign convention:
      - pitch < 0 : looking DOWN
      - pitch > 0 : looking UP
      - yaw       : turning left/right
      - roll      : tilting head sideways
    """
    r = np.asarray(rot, dtype=np.float64)
    # Forward face normal in camera coordinates is R @ [0, 0, 1] = [r02, r12, r22]
    pitch = math.degrees(math.atan2(r[1, 2], r[2, 2]))
    yaw = math.degrees(math.atan2(r[0, 2], math.hypot(r[1, 2], r[2, 2])))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return pitch, yaw, roll


class HeadPoseEstimator:
    """MediaPipe FaceLandmarker head-pose estimator with EMA temporal smoothing."""

    def __init__(
        self,
        model_path: Path,
        smoothing_alpha: float = 0.35,
        min_detection_conf: float = 0.5,
    ) -> None:
        self.model_path = model_path
        self.alpha = float(np.clip(smoothing_alpha, 0.05, 1.0))
        self._smooth_pitch: Optional[float] = None
        self._smooth_yaw: Optional[float] = None
        self._smooth_roll: Optional[float] = None

        if not self.model_path.exists():
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"[DMS] Downloading MediaPipe FaceLandmarker model to {self.model_path}...")
            urllib.request.urlretrieve(FACE_LANDMARKER_URL, str(self.model_path))

        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=1,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=min_detection_conf,
            min_face_presence_confidence=min_detection_conf,
            min_tracking_confidence=min_detection_conf,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(opts)

    def estimate(self, frame_bgr: np.ndarray) -> HeadPoseResult:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        if not result.facial_transformation_matrixes:
            self._reset_smoothing()
            return HeadPoseResult(valid=False)

        mat = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
        if mat.shape != (4, 4):
            self._reset_smoothing()
            return HeadPoseResult(valid=False)

        raw_pitch, raw_yaw, raw_roll = rotation_matrix_to_euler_deg(mat[:3, :3])
        if self._smooth_pitch is None:
            self._smooth_pitch = raw_pitch
            self._smooth_yaw = raw_yaw
            self._smooth_roll = raw_roll
        else:
            a = self.alpha
            self._smooth_pitch = a * raw_pitch + (1.0 - a) * self._smooth_pitch
            self._smooth_yaw = a * raw_yaw + (1.0 - a) * self._smooth_yaw
            self._smooth_roll = a * raw_roll + (1.0 - a) * self._smooth_roll

        return HeadPoseResult(
            valid=True,
            pitch=self._smooth_pitch,
            yaw=self._smooth_yaw,
            roll=self._smooth_roll,
        )

    def _reset_smoothing(self) -> None:
        self._smooth_pitch = None
        self._smooth_yaw = None
        self._smooth_roll = None

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()


class AlarmManager:
    """
    Single-thread non-blocking Windows alarm controller.

    - Critical alerts (drowsiness, head-down) repeat audibly at `repeat_interval_sec`
      while the condition persists, and stop immediately when cleared or muted.
    - Non-critical alerts (phone, cigarette) use cooldown/rearming logic so they
      sound promptly without spamming every frame.
    - Never spawns multiple threads for the same event.
    """

    def __init__(
        self,
        repeat_interval_sec: float = 1.2,
        alert_cooldown_sec: float = 3.0,
    ) -> None:
        self.repeat_interval_sec = max(0.3, repeat_interval_sec)
        self.alert_cooldown_sec = max(0.5, alert_cooldown_sec)

        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop_event = threading.Event()

        self._muted = False
        self._active_alarm: Optional[str] = None
        self._last_played: Dict[str, float] = {}
        self._armed: Dict[str, bool] = {
            "drowsy_critical": True,
            "head_down_critical": True,
            "phone_alert": True,
            "cigarette_warning": True,
        }

        self._thread = threading.Thread(target=self._worker_loop, name="DMS-Alarm", daemon=True)
        self._thread.start()

    @property
    def muted(self) -> bool:
        with self._lock:
            return self._muted

    @muted.setter
    def muted(self, value: bool) -> None:
        with self._lock:
            self._muted = bool(value)
        self._wakeup.set()

    def update(self, active_events: set[str]) -> None:
        """
        Update active alarm state from the main frame loop.
        Priority: drowsy_critical > head_down_critical > phone_alert > cigarette_warning.
        """
        priority = (
            "drowsy_critical",
            "head_down_critical",
            "phone_alert",
            "cigarette_warning",
        )
        chosen: Optional[str] = None
        for ev in priority:
            if ev in active_events:
                chosen = ev
                break

        with self._lock:
            # Re-arm events once their condition clears
            for ev in self._armed:
                if ev not in active_events:
                    self._armed[ev] = True
            changed = chosen != self._active_alarm
            self._active_alarm = chosen

        if changed:
            self._wakeup.set()

    def stop(self) -> None:
        self._stop_event.set()
        self._wakeup.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                muted = self._muted
                alarm = self._active_alarm
                now = time.monotonic()

                should_play = False
                wait_time = 0.25

                if not muted and alarm is not None:
                    last = self._last_played.get(alarm, 0.0)
                    is_critical = alarm in ("drowsy_critical", "head_down_critical")
                    if is_critical:
                        elapsed = now - last
                        if self._armed.get(alarm, True) or elapsed >= self.repeat_interval_sec:
                            should_play = True
                            self._armed[alarm] = False
                            self._last_played[alarm] = now
                        else:
                            wait_time = max(0.05, self.repeat_interval_sec - elapsed)
                    else:
                        elapsed = now - last
                        if self._armed.get(alarm, True) and elapsed >= self.alert_cooldown_sec:
                            should_play = True
                            self._armed[alarm] = False
                            self._last_played[alarm] = now
                        elif elapsed >= self.alert_cooldown_sec:
                            # Allow periodic reminder if phone/cigarette remains continuously present
                            should_play = True
                            self._last_played[alarm] = now
                        else:
                            wait_time = max(0.05, self.alert_cooldown_sec - elapsed)

            if should_play and alarm is not None:
                self._play_pattern(alarm)
                continue

            self._wakeup.wait(timeout=wait_time)
            self._wakeup.clear()

    def _play_pattern(self, alarm: str) -> None:
        if winsound is None:
            return
        patterns: Dict[str, List[Tuple[int, int, float]]] = {
            # (freq_hz, duration_ms, pause_after_sec)
            "drowsy_critical": [(1400, 180, 0.07), (1100, 220, 0.0)],
            "head_down_critical": [(1200, 180, 0.07), (850, 220, 0.0)],
            "phone_alert": [(950, 220, 0.0)],
            "cigarette_warning": [(700, 150, 0.0)],
        }
        for freq, dur_ms, pause_s in patterns.get(alarm, []):
            if self._stop_event.is_set() or self.muted:
                break
            with self._lock:
                if self._active_alarm != alarm:
                    break
            try:
                winsound.Beep(freq, dur_ms)
            except RuntimeError:
                pass
            if pause_s > 0:
                time.sleep(pause_s)


class DriverStateTracker:
    """
    Tracks temporal driver state across frames, combining YOLOv8 detections
    and head-pose estimation without confusing eye closure with head-down posture.
    """

    def __init__(
        self,
        drowsy_seconds: float = 1.5,
        head_down_pitch: float = -15.0,
        head_down_seconds: float = 1.5,
    ) -> None:
        self.drowsy_seconds = drowsy_seconds
        self.head_down_pitch = head_down_pitch
        self.head_down_seconds = head_down_seconds

        self.closed_eye_start: Optional[float] = None
        self.closed_duration: float = 0.0

        self.head_down_start: Optional[float] = None
        self.head_down_duration: float = 0.0

    def update(
        self,
        detected_classes: set[str],
        pose: HeadPoseResult,
        now: float,
    ) -> Tuple[str, Tuple[int, int, int], List[str], set[str]]:
        """
        Returns:
            status_label: Overall status text
            status_color: BGR banner color (GREEN / YELLOW / RED / GREY)
            alerts: List of active alert reason strings
            alarm_events: Set of active alarm event keys for AlarmManager
        """
        has_closed = "Closed Eye" in detected_classes
        has_open = "Open Eye" in detected_classes
        has_phone = "Phone" in detected_classes
        has_cig = "Cigarette" in detected_classes
        has_belt = "Seatbelt" in detected_classes

        # 1. Eye-closure drowsiness timer (strictly separate from head-down)
        if has_closed and not has_open:
            if self.closed_eye_start is None:
                self.closed_eye_start = now
            self.closed_duration = now - self.closed_eye_start
        else:
            self.closed_eye_start = None
            self.closed_duration = 0.0

        # 2. Head-down posture timer (only from valid head-pose pitch)
        is_looking_down = pose.valid and pose.pitch is not None and pose.pitch <= self.head_down_pitch
        if is_looking_down:
            if self.head_down_start is None:
                self.head_down_start = now
            self.head_down_duration = now - self.head_down_start
        else:
            self.head_down_start = None
            self.head_down_duration = 0.0

        alerts: List[str] = []
        alarm_events: set[str] = set()
        critical = False
        warning = False

        if self.closed_duration >= self.drowsy_seconds:
            alerts.append(f"CRITICAL DROWSINESS: Eyes closed ({self.closed_duration:.1f}s)")
            alarm_events.add("drowsy_critical")
            critical = True
        elif has_closed and not has_open:
            alerts.append(f"Eyes closing ({self.closed_duration:.1f}s)")
            warning = True

        if self.head_down_duration >= self.head_down_seconds:
            alerts.append(f"CRITICAL HEAD-DOWN: Looking down ({self.head_down_duration:.1f}s)")
            alarm_events.add("head_down_critical")
            critical = True
        elif is_looking_down:
            alerts.append(f"Head tilting down ({self.head_down_duration:.1f}s)")
            warning = True

        if has_phone:
            alerts.append("DISTRACTION ALERT: Phone detected")
            alarm_events.add("phone_alert")
            warning = True

        if has_cig:
            alerts.append("SAFETY WARNING: Cigarette detected")
            alarm_events.add("cigarette_warning")
            warning = True

        # Determine 4-state safety status (RED > YELLOW > GREY > GREEN)
        if critical:
            status_label = "CRITICAL ALERT"
            status_color = STATUS_COLORS["RED"]
        elif warning:
            status_label = "WARNING"
            status_color = STATUS_COLORS["YELLOW"]
        elif not pose.valid:
            status_label = "UNKNOWN (NO FACE/POSE)"
            status_color = STATUS_COLORS["GREY"]
            alerts.append("Head pose unknown: face landmarks not detected")
        else:
            status_label = "SAFE (ATTENTIVE)"
            status_color = STATUS_COLORS["GREEN"]

        if not has_belt:
            alerts.append("Seatbelt not visible")

        return status_label, status_color, alerts, alarm_events


def draw_detections(frame: np.ndarray, results, names: Dict[int, str]) -> Tuple[set[str], List[Tuple[str, float]]]:
    """Draw bounding boxes and labels onto frame; return detected classes and (name, conf) list."""
    detected_classes: set[str] = set()
    detections: List[Tuple[str, float]] = []

    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return detected_classes, detections

    for box in boxes:
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        cls_name = names.get(cls_id, str(cls_id))
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        detected_classes.add(cls_name)
        detections.append((cls_name, conf))

        color = CLASS_COLORS.get(cls_name, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"{cls_name} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(y1 - 8, th + 6)
        cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 8, ty + baseline - 2), color, -1)
        cv2.putText(
            frame,
            label,
            (x1 + 4, ty - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return detected_classes, detections


def draw_hud(
    frame: np.ndarray,
    status_label: str,
    status_color: Tuple[int, int, int],
    alerts: List[str],
    pose: HeadPoseResult,
    head_down_duration: float,
    head_down_threshold_sec: float,
    fps: float,
    conf: float,
    muted: bool,
    recording: bool,
) -> None:
    """Render top status bar, head-pose telemetry, alert badges, and bottom controls."""
    h, w = frame.shape[:2]

    # Semi-transparent top banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 48), status_color, -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

    # Use dark text on bright YELLOW banner for better readability
    banner_text_color = (20, 20, 20) if status_color == STATUS_COLORS["YELLOW"] else (255, 255, 255)

    cv2.putText(
        frame,
        f"DMS | {status_label}",
        (14, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        banner_text_color,
        2,
        cv2.LINE_AA,
    )

    rec_tag = " [REC]" if recording else ""
    mute_tag = " | MUTED" if muted else ""
    right_text = f"FPS: {fps:4.1f} | Conf: {conf:.2f}{mute_tag}{rec_tag}"
    (rw, _), _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.putText(
        frame,
        right_text,
        (w - rw - 14, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        banner_text_color,
        2,
        cv2.LINE_AA,
    )

    # Head-pose telemetry panel (top-right below banner)
    if pose.valid and pose.pitch is not None and pose.yaw is not None and pose.roll is not None:
        pose_lines = [
            f"Pitch: {pose.pitch:+5.1f} deg",
            f"Yaw  : {pose.yaw:+5.1f} deg",
            f"Roll : {pose.roll:+5.1f} deg",
            f"Head-Down: {head_down_duration:4.1f}s / {head_down_threshold_sec:.1f}s",
        ]
    else:
        pose_lines = [
            "Pitch:  UNKNOWN",
            "Yaw  :  UNKNOWN",
            "Roll :  UNKNOWN",
            f"Head-Down: {head_down_duration:4.1f}s / {head_down_threshold_sec:.1f}s",
        ]

    panel_w = 245
    panel_h = 18 + 22 * len(pose_lines)
    px1 = max(12, w - panel_w - 12)
    py1 = 58
    overlay_p = frame.copy()
    cv2.rectangle(overlay_p, (px1, py1), (px1 + panel_w, py1 + panel_h), (25, 25, 25), -1)
    cv2.addWeighted(overlay_p, 0.72, frame, 0.28, 0, frame)
    for idx, line in enumerate(pose_lines):
        color = (235, 235, 235)
        if idx == 3 and head_down_duration >= head_down_threshold_sec:
            color = (80, 80, 255)
        elif idx == 3 and head_down_duration > 0.0:
            color = (0, 215, 255)
        cv2.putText(
            frame,
            line,
            (px1 + 10, py1 + 22 + idx * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            1,
            cv2.LINE_AA,
        )

    # Active alert reason badges on top-left below banner
    y_cursor = 76
    for alert in alerts:
        is_crit = "CRITICAL" in alert
        is_warn = "ALERT" in alert or "WARNING" in alert or "closing" in alert or "tilting" in alert
        if is_crit:
            bg = STATUS_COLORS["RED"]
            fg = (255, 255, 255)
        elif is_warn:
            bg = STATUS_COLORS["YELLOW"]
            fg = (20, 20, 20)
        else:
            bg = (45, 45, 45)
            fg = (235, 235, 235)
        (aw, ah), _ = cv2.getTextSize(alert, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        cv2.rectangle(frame, (12, y_cursor - ah - 6), (24 + aw, y_cursor + 6), bg, -1)
        cv2.putText(
            frame,
            alert,
            (18, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            fg,
            2,
            cv2.LINE_AA,
        )
        y_cursor += 32

    # Bottom controls bar
    footer = "[Q/ESC] Quit  [+/-] Conf  [M] Mute  [S] Screenshot  [R] Record"
    overlay_b = frame.copy()
    cv2.rectangle(overlay_b, (0, h - 30), (w, h), (25, 25, 25), -1)
    cv2.addWeighted(overlay_b, 0.7, frame, 0.3, 0, frame)
    cv2.putText(
        frame,
        footer,
        (12, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Real-Time DMS Laptop Webcam Demo")
    parser.add_argument(
        "--model",
        type=Path,
        default=project_root / "best_dms_yolov8.pt",
        help="Path to trained YOLOv8 .pt weights",
    )
    parser.add_argument(
        "--face-landmarker-model",
        type=Path,
        default=project_root / "models" / "face_landmarker.task",
        help="Path to MediaPipe FaceLandmarker .task model",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Requested camera width")
    parser.add_argument("--height", type=int, default=720, help="Requested camera height")
    parser.add_argument("--conf", type=float, default=0.35, help="Initial YOLO confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size")
    parser.add_argument("--drowsy-seconds", type=float, default=1.5, help="Seconds of closed eyes before critical drowsiness alert")
    parser.add_argument(
        "--head-down-pitch",
        type=float,
        default=-15.0,
        help="Pitch angle threshold in degrees for head-down detection (negative = looking down, default: -15.0)",
    )
    parser.add_argument(
        "--head-down-seconds",
        type=float,
        default=1.5,
        help="Sustained head-down duration in seconds before critical alert (default: 1.5)",
    )
    parser.add_argument(
        "--pose-smoothing",
        type=float,
        default=0.35,
        help="EMA smoothing alpha for head pose (0.05..1.0, lower = smoother, default: 0.35)",
    )
    parser.add_argument(
        "--alarm-interval",
        type=float,
        default=1.2,
        help="Repeat interval in seconds for critical alarms (default: 1.2)",
    )
    parser.add_argument(
        "--alert-cooldown",
        type=float,
        default=3.0,
        help="Cooldown in seconds for phone/cigarette alerts (default: 3.0)",
    )
    parser.add_argument("--device", type=str, default="", help="Inference device ('cpu', '0', or '' for auto)")
    parser.add_argument("--no-flip", action="store_true", help="Disable horizontal mirror flip of webcam feed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Model weights not found: {args.model}")

    project_root = Path(__file__).resolve().parent.parent
    screenshot_dir = project_root / "outputs" / "screenshots"
    recording_dir = project_root / "outputs" / "recordings"

    print(f"[DMS] Loading YOLOv8 model: {args.model}")
    model = YOLO(str(args.model))
    names = model.names
    print(f"[DMS] Loaded classes: {names}")

    print(f"[DMS] Loading MediaPipe FaceLandmarker: {args.face_landmarker_model}")
    pose_estimator = HeadPoseEstimator(
        model_path=args.face_landmarker_model,
        smoothing_alpha=args.pose_smoothing,
    )

    # CAP_DSHOW avoids slow camera open / MSMF issues on Windows laptops
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        pose_estimator.close()
        raise RuntimeError(
            f"Could not open laptop camera (index {args.camera}). "
            "Close other apps using the camera or try --camera 1."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    conf = float(np.clip(args.conf, 0.05, 0.95))
    tracker = DriverStateTracker(
        drowsy_seconds=args.drowsy_seconds,
        head_down_pitch=args.head_down_pitch,
        head_down_seconds=args.head_down_seconds,
    )
    alarm = AlarmManager(
        repeat_interval_sec=args.alarm_interval,
        alert_cooldown_sec=args.alert_cooldown,
    )

    writer: Optional[cv2.VideoWriter] = None
    fps_smooth = 0.0
    prev_time = time.perf_counter()

    window_name = "Driver Monitoring System (YOLOv8 + Head-Pose Live Demo)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("[DMS] Webcam active. Press 'q' or ESC in the video window to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[DMS] Warning: failed to read frame from camera.")
                break

            if not args.no_flip:
                frame = cv2.flip(frame, 1)

            # 1. Head-pose estimation on clean frame before drawing overlays
            pose = pose_estimator.estimate(frame)

            # 2. YOLOv8 object detection
            predict_kwargs = {
                "source": frame,
                "conf": conf,
                "imgsz": args.imgsz,
                "verbose": False,
            }
            if args.device:
                predict_kwargs["device"] = args.device

            results = model.predict(**predict_kwargs)
            detected_classes, _ = draw_detections(frame, results, names)

            # 3. Integrated driver state & non-blocking alarm update
            now = time.monotonic()
            status_label, status_color, alerts, alarm_events = tracker.update(
                detected_classes, pose, now
            )
            alarm.update(alarm_events)

            curr_time = time.perf_counter()
            inst_fps = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time
            fps_smooth = inst_fps if fps_smooth == 0.0 else 0.85 * fps_smooth + 0.15 * inst_fps

            draw_hud(
                frame=frame,
                status_label=status_label,
                status_color=status_color,
                alerts=alerts,
                pose=pose,
                head_down_duration=tracker.head_down_duration,
                head_down_threshold_sec=args.head_down_seconds,
                fps=fps_smooth,
                conf=conf,
                muted=alarm.muted,
                recording=writer is not None,
            )

            if writer is not None:
                writer.write(frame)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):  # q or ESC
                break
            elif key in (ord("+"), ord("=")):
                conf = min(0.95, round(conf + 0.05, 2))
            elif key in (ord("-"), ord("_")):
                conf = max(0.05, round(conf - 0.05, 2))
            elif key == ord("m"):
                alarm.muted = not alarm.muted
            elif key == ord("s"):
                screenshot_dir.mkdir(parents=True, exist_ok=True)
                out_path = screenshot_dir / f"dms_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(out_path), frame)
                print(f"[DMS] Saved screenshot: {out_path}")
            elif key == ord("r"):
                if writer is None:
                    recording_dir.mkdir(parents=True, exist_ok=True)
                    out_path = recording_dir / f"dms_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
                    h, w = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_path), fourcc, max(fps_smooth, 15.0), (w, h))
                    print(f"[DMS] Recording started: {out_path}")
                else:
                    writer.release()
                    writer = None
                    print("[DMS] Recording stopped.")
    finally:
        alarm.stop()
        pose_estimator.close()
        if writer is not None:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()
        print("[DMS] Demo closed cleanly.")


if __name__ == "__main__":
    main()
