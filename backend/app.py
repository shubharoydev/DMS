"""
FastAPI Backend for Driver Monitoring System (DMS) Dashboard.

Endpoints:
  GET  /api/health                  - Backend & model status
  GET  /api/metrics                 - Real test_metrics.json & model metadata
  GET  /api/metrics/confusion-matrix - Serves confusion_matrix.png if present
  GET  /api/dataset                 - Real dataset audit & bbox CSV analytics
  POST /api/analyze/image           - Real YOLOv8 inference on uploaded image
  POST /api/monitor/start           - Start single-instance webcam monitoring
  POST /api/monitor/stop            - Stop webcam monitoring & release camera
  POST /api/monitor/mute            - Mute/unmute Windows alarm
  POST /api/monitor/config          - Update confidence & head-pose thresholds
  GET  /api/monitor/status          - Latest live telemetry snapshot
  GET  /api/monitor/stream          - MJPEG live annotated webcam stream
  WS   /ws/monitor                  - WebSocket live telemetry push (~10 Hz)
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from backend.analytics_service import get_dataset_analytics, get_model_analytics
from backend.monitor_service import DMSMonitorService

monitor_service: Optional[DMSMonitorService] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global monitor_service
    monitor_service = DMSMonitorService()
    try:
        yield
    finally:
        if monitor_service is not None:
            monitor_service.stop()


app = FastAPI(
    title="Driver Monitoring System (DMS) API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class StartMonitorRequest(BaseModel):
    camera_index: int = 0


class MuteRequest(BaseModel):
    muted: bool


class ConfigRequest(BaseModel):
    conf: Optional[float] = None
    head_down_pitch: Optional[float] = None
    head_down_seconds: Optional[float] = None
    drowsy_seconds: Optional[float] = None


def _get_service() -> DMSMonitorService:
    if monitor_service is None:
        raise HTTPException(status_code=503, detail="DMS service is not initialized.")
    return monitor_service


@app.get("/api/health")
def health():
    svc = _get_service()
    return {
        "status": "ok",
        "model_loaded": svc.model is not None,
        "classes": list(svc.names.values()),
        "monitoring": svc.is_running,
    }


@app.get("/api/metrics")
def metrics():
    return get_model_analytics()


@app.get("/api/metrics/confusion-matrix")
def confusion_matrix():
    data = get_model_analytics()
    cm_path = data.get("confusion_matrix_path")
    if not cm_path or not Path(cm_path).exists():
        raise HTTPException(status_code=404, detail="Confusion matrix image not found.")
    return FileResponse(cm_path, media_type="image/png")


@app.get("/api/dataset")
def dataset():
    return get_dataset_analytics()


@app.post("/api/analyze/image")
async def analyze_image(
    file: UploadFile = File(...),
    conf: float = Form(0.35),
):
    svc = _get_service()
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        return svc.analyze_image(image_bytes, conf=conf)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/monitor/start")
def start_monitor(req: StartMonitorRequest = StartMonitorRequest()):
    svc = _get_service()
    return svc.start(camera_index=req.camera_index)


@app.post("/api/monitor/stop")
def stop_monitor():
    svc = _get_service()
    return svc.stop()


@app.post("/api/monitor/mute")
def mute_monitor(req: MuteRequest):
    svc = _get_service()
    return svc.set_mute(req.muted)


@app.post("/api/monitor/config")
def update_config(req: ConfigRequest):
    svc = _get_service()
    return svc.update_config(
        conf=req.conf,
        head_down_pitch=req.head_down_pitch,
        head_down_seconds=req.head_down_seconds,
        drowsy_seconds=req.drowsy_seconds,
    )


@app.get("/api/monitor/status")
def monitor_status():
    svc = _get_service()
    return svc.get_telemetry()


@app.get("/api/monitor/stream")
async def monitor_stream():
    svc = _get_service()

    async def frame_generator():
        while True:
            if not svc.is_running:
                await asyncio.sleep(0.15)
                continue
            jpg = svc.get_latest_jpeg()
            if jpg is None:
                await asyncio.sleep(0.04)
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            )
            await asyncio.sleep(0.033)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws/monitor")
async def ws_monitor(websocket: WebSocket):
    await websocket.accept()
    svc = _get_service()
    try:
        while True:
            await websocket.send_json(svc.get_telemetry())
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
