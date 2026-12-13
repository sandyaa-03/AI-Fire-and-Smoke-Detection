"""
PyroWatch AI — Flask Backend Server with Real Ultralytics YOLO & OpenCV Inference

Provides:
- Genuine pretrained YOLO fire & smoke detection (models/fire_smoke_yolov8n.pt)
- Real OpenCV image & video frame decoding, annotation, and metadata extraction
- REST API endpoints aligned with `js/api.js`
- Clear 503 errors if the YOLO model is unavailable (never generates fake predictions)

Data Separation:
- Frontend demo data lives strictly in `js/data.js`.
- This backend stores ONLY real inference detections and alerts in memory.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException
from werkzeug.utils import secure_filename

try:
    import cv2  # type: ignore

    OPENCV_AVAILABLE = True
    OPENCV_VERSION = getattr(cv2, "__version__", "unknown")
except ImportError:  # pragma: no cover
    cv2 = None
    OPENCV_AVAILABLE = False
    OPENCV_VERSION = "not installed"

ULTRALYTICS_AVAILABLE = importlib.util.find_spec("ultralytics") is not None

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("YOLO_MODEL_PATH", str(BASE_DIR / "models" / "fire_smoke_yolov8n.pt")))
UPLOAD_DIR = BASE_DIR / "uploads"
ANNOTATED_DIR = UPLOAD_DIR / "annotated"

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".avi", ".mkv"}
MAX_UPLOAD_MB = 200
MAX_VIDEO_SAMPLED_FRAMES = 45
SERVER_START_TIME = time.monotonic()

# BGR colors matching the frontend dark theme (red for FIRE, orange for SMOKE)
CLASS_COLORS_BGR = {
    "FIRE": (68, 68, 239),     # #ef4444
    "SMOKE": (22, 115, 249),   # #f97316
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("pyrowatch.backend")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)

_inference_lock = threading.Lock()
_det_seq = 0
_alert_seq = 0

# ---------------------------------------------------------------------------
# In-memory store for REAL backend detections & alerts ONLY (never demo data)
# ---------------------------------------------------------------------------
backend_state: dict[str, Any] = {
    "camera_active": False,
    "camera_config": None,
    "yolo_model": None,
    "yolo_model_loaded": False,
    "yolo_model_name": str(MODEL_PATH.name),
    "yolo_model_source": "rabahdev/fire-smoke-yolov8n (D-Fire YOLOv8n)",
    "yolo_classes": {},
    "model_error": None,
    "real_detections": [],
    "real_alerts": [],
    "uploaded_media": [],
}


# ---------------------------------------------------------------------------
# Model Loading & Compatibility Verification
# ---------------------------------------------------------------------------
def _normalize_class_name(raw_name: str) -> str | None:
    """Map pretrained model class labels to canonical FIRE or SMOKE."""
    lowered = str(raw_name).strip().lower()
    if "fire" in lowered or "flame" in lowered:
        return "FIRE"
    if "smoke" in lowered:
        return "SMOKE"
    return None


def load_yolo_model() -> None:
    """
    Safely load and validate the pretrained Ultralytics YOLO fire/smoke model.
    Records clear diagnostics in `backend_state['model_error']` if unavailable.
    """
    backend_state["yolo_model"] = None
    backend_state["yolo_model_loaded"] = False
    backend_state["yolo_classes"] = {}
    backend_state["model_error"] = None

    if not OPENCV_AVAILABLE:
        backend_state["model_error"] = "OpenCV (opencv-python) is not installed."
        logger.error(backend_state["model_error"])
        return

    if not ULTRALYTICS_AVAILABLE:
        backend_state["model_error"] = "Ultralytics (ultralytics) is not installed."
        logger.error(backend_state["model_error"])
        return

    if not MODEL_PATH.exists():
        backend_state["model_error"] = (
            f"YOLO model weights not found at '{MODEL_PATH}'. "
            "Place a pretrained fire/smoke .pt model there or set YOLO_MODEL_PATH."
        )
        logger.warning(backend_state["model_error"])
        return

    if MODEL_PATH.stat().st_size == 0:
        backend_state["model_error"] = f"YOLO model weights file '{MODEL_PATH}' is empty (0 bytes)."
        logger.error(backend_state["model_error"])
        return

    try:
        from ultralytics import YOLO  # type: ignore

        model = YOLO(str(MODEL_PATH))
        if getattr(model, "task", None) != "detect":
            raise ValueError(f"Unsupported YOLO task '{getattr(model, 'task', None)}'; expected 'detect'.")

        raw_names = getattr(model, "names", {}) or {}
        if isinstance(raw_names, list):
            raw_names = {idx: name for idx, name in enumerate(raw_names)}

        mapped_classes = {}
        for idx, name in raw_names.items():
            canonical = _normalize_class_name(name)
            if canonical:
                mapped_classes[int(idx)] = canonical

        if not mapped_classes:
            raise ValueError(
                f"Model classes {raw_names} do not contain fire or smoke labels. "
                "Refusing to use an incompatible model."
            )

        backend_state["yolo_model"] = model
        backend_state["yolo_model_loaded"] = True
        backend_state["yolo_classes"] = mapped_classes
        backend_state["yolo_model_name"] = MODEL_PATH.name
        logger.info("Loaded YOLO fire/smoke model '%s' with classes %s", MODEL_PATH.name, mapped_classes)
    except Exception as exc:
        backend_state["model_error"] = f"Failed to load YOLO model '{MODEL_PATH.name}': {exc}"
        logger.exception("YOLO model load error: %s", exc)


# Attempt initial model load on module import
load_yolo_model()


# ---------------------------------------------------------------------------
# CORS & Error Handling
# ---------------------------------------------------------------------------
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.errorhandler(413)
def handle_file_too_large(_err):
    return (
        jsonify(
            {
                "status": "error",
                "error": "Payload Too Large",
                "message": f"Uploaded file exceeds the {MAX_UPLOAD_MB} MB limit.",
            }
        ),
        413,
    )


@app.errorhandler(HTTPException)
def handle_http_exception(err: HTTPException):
    return (
        jsonify({"status": "error", "error": err.name, "message": err.description}),
        err.code or 500,
    )


@app.errorhandler(Exception)
def handle_unexpected_error(err: Exception):
    logger.exception("Unhandled backend exception: %s", err)
    return (
        jsonify(
            {
                "status": "error",
                "error": "Internal Server Error",
                "message": "An unexpected server error occurred.",
            }
        ),
        500,
    )


# ---------------------------------------------------------------------------
# Helpers: Validation, YOLO Inference, OpenCV Annotation, Record Persistence
# ---------------------------------------------------------------------------
def _model_unavailable_response():
    return (
        jsonify(
            {
                "status": "error",
                "error": "Model Unavailable",
                "modelLoaded": False,
                "message": backend_state["model_error"] or "YOLO fire/smoke model is not loaded.",
            }
        ),
        503,
    )


def _parse_threshold(raw_value: Any, field_name: str, default: float) -> float:
    if raw_value is None or raw_value == "":
        return default
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{field_name}' must be a valid number.") from exc
    if not (0.05 <= value <= 1.0):
        raise ValueError(f"'{field_name}' must be between 0.05 and 1.0.")
    return round(value, 3)


def _next_det_id() -> str:
    global _det_seq
    _det_seq += 1
    return f"DET-{2000 + _det_seq}"


def _next_alert_id() -> str:
    global _alert_seq
    _alert_seq += 1
    return f"ALT-{500 + _alert_seq}"


def _run_yolo_frame(frame_bgr, conf: float, iou: float) -> list[dict[str, Any]]:
    """
    Run genuine Ultralytics YOLO detection on a BGR OpenCV frame.
    Returns a list of detection dicts with real bounding boxes & confidence scores.
    """
    model = backend_state["yolo_model"]
    class_map = backend_state["yolo_classes"]
    if model is None:
        raise RuntimeError(backend_state["model_error"] or "YOLO model unavailable")

    with _inference_lock:
        results = model.predict(source=frame_bgr, conf=conf, iou=iou, verbose=False)

    boxes_out: list[dict[str, Any]] = []
    if not results:
        return boxes_out

    result = results[0]
    if result.boxes is None:
        return boxes_out

    for box in result.boxes:
        cls_idx = int(box.cls[0].item())
        label = class_map.get(cls_idx)
        if not label:
            continue
        confidence = float(box.conf[0].item())
        x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        boxes_out.append(
            {
                "label": label,
                "confidence": round(confidence, 4),
                "bbox": {"x": x1, "y": y1, "w": w, "h": h},
                "xyxy": [x1, y1, x2, y2],
            }
        )

    # Highest confidence first
    boxes_out.sort(key=lambda b: b["confidence"], reverse=True)
    return boxes_out


def _draw_detections_on_frame(frame_bgr, detections: list[dict[str, Any]]):
    """Draw real YOLO bounding boxes and confidence labels onto an OpenCV frame copy."""
    annotated = frame_bgr.copy()
    h_img, w_img = annotated.shape[:2]
    thickness = max(2, int(round(min(w_img, h_img) / 280)))
    font_scale = max(0.5, min(w_img, h_img) / 900.0)

    for det in detections:
        label = det["label"]
        conf_pct = det["confidence"] * 100.0
        x1, y1, x2, y2 = det["xyxy"]
        color = CLASS_COLORS_BGR.get(label, (22, 115, 249))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        text = f"{label} {conf_pct:.1f}%"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        pill_top = max(0, y1 - th - baseline - 8)
        cv2.rectangle(annotated, (x1, pill_top), (x1 + tw + 12, pill_top + th + baseline + 8), color, -1)
        cv2.putText(
            annotated,
            text,
            (x1 + 6, pill_top + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return annotated


def _record_real_detection_event(
    *,
    camera: str,
    source_type: str,
    frame_size: dict[str, int],
    boxes: list[dict[str, Any]],
    annotated_image_url: str | None,
    notes: str,
) -> dict[str, Any] | None:
    """Persist a real detection event and corresponding alert in backend_state."""
    if not boxes:
        return None

    primary = boxes[0]
    extra_boxes = [
        {"label": b["label"], "confidence": b["confidence"], "bbox": b["bbox"]}
        for b in boxes[1:]
    ]
    det_id = _next_det_id()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    record = {
        "id": det_id,
        "timestamp": timestamp,
        "camera": camera,
        "sourceType": source_type,
        "isDemo": False,
        "label": primary["label"],
        "confidence": primary["confidence"],
        "bbox": primary["bbox"],
        "frameSize": frame_size,
        "extraBoxes": extra_boxes,
        "annotatedImageUrl": annotated_image_url,
        "alertState": "ACTIVE",
        "notes": notes,
    }
    backend_state["real_detections"].insert(0, record)

    alert_record = {
        "id": _next_alert_id(),
        "detectionId": det_id,
        "timestamp": timestamp,
        "camera": camera,
        "label": primary["label"],
        "severity": "CRITICAL" if primary["label"] == "FIRE" else "WARNING",
        "confidence": primary["confidence"],
        "message": (
            f"Real YOLO {primary['label']} detection ({primary['confidence'] * 100:.1f}% confidence) "
            f"from {source_type} in {camera}."
        ),
        "acknowledged": False,
        "isDemo": False,
    }
    backend_state["real_alerts"].insert(0, alert_record)
    return record


def _compute_real_totals_and_timeline() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    detections = backend_state["real_detections"]
    total = len(detections)
    fire_count = sum(1 for d in detections if d.get("label") == "FIRE")
    smoke_count = sum(1 for d in detections if d.get("label") == "SMOKE")
    avg_conf = (
        sum(float(d.get("confidence", 0.0)) for d in detections) / total if total else 0.0
    )

    # Bucket detections by HH:00 for the timeline chart
    buckets: dict[str, dict[str, int]] = {}
    for d in reversed(detections):
        ts = str(d.get("timestamp", ""))
        hour_part = ts.split(" ")[1][:2] + ":00" if " " in ts and len(ts.split(" ")[1]) >= 2 else "Now"
        if hour_part not in buckets:
            buckets[hour_part] = {"fire": 0, "smoke": 0}
        if d.get("label") == "FIRE":
            buckets[hour_part]["fire"] += 1
        elif d.get("label") == "SMOKE":
            buckets[hour_part]["smoke"] += 1

    timeline = [{"hour": h, "fire": v["fire"], "smoke": v["smoke"]} for h, v in buckets.items()]
    totals = {
        "total": total,
        "fire": fire_count,
        "smoke": smoke_count,
        "avgConfidence": round(avg_conf, 4),
    }
    return totals, timeline


def _health_payload() -> dict[str, Any]:
    return {
        "status": "ok" if backend_state["yolo_model_loaded"] else "degraded",
        "service": "PyroWatch AI Flask Backend",
        "flask": "running",
        "uptimeSeconds": round(time.monotonic() - SERVER_START_TIME, 2),
        "opencvAvailable": OPENCV_AVAILABLE,
        "opencvVersion": OPENCV_VERSION,
        "ultralyticsAvailable": ULTRALYTICS_AVAILABLE,
        "yoloModelLoaded": backend_state["yolo_model_loaded"],
        "yoloModelName": backend_state["yolo_model_name"],
        "yoloModelSource": backend_state["yolo_model_source"],
        "yoloClasses": backend_state["yolo_classes"],
        "modelError": backend_state["model_error"],
    }


def _process_image_upload(saved_path: Path, original_name: str, conf: float, iou: float, zone: str):
    """Run real YOLO + OpenCV inference on an uploaded image file."""
    frame_bgr = cv2.imread(str(saved_path))
    if frame_bgr is None:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "Invalid Image",
                    "message": f"OpenCV could not decode image '{original_name}'.",
                }
            ),
            400,
        )

    h_img, w_img = frame_bgr.shape[:2]
    t0 = time.perf_counter()
    boxes = _run_yolo_frame(frame_bgr, conf=conf, iou=iou)
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    annotated_frame = _draw_detections_on_frame(frame_bgr, boxes)
    annotated_filename = f"img_{uuid.uuid4().hex[:10]}.jpg"
    annotated_path = ANNOTATED_DIR / annotated_filename
    cv2.imwrite(str(annotated_path), annotated_frame)
    annotated_url = f"/api/annotated/{annotated_filename}"

    record = _record_real_detection_event(
        camera=zone,
        source_type=f"Image Upload ({original_name})",
        frame_size={"width": w_img, "height": h_img},
        boxes=boxes,
        annotated_image_url=annotated_url,
        notes=f"YOLO inference on '{original_name}' ({w_img}x{h_img}) in {inference_ms} ms.",
    )

    fire_n = sum(1 for b in boxes if b["label"] == "FIRE")
    smoke_n = sum(1 for b in boxes if b["label"] == "SMOKE")
    summary_msg = (
        f"Image '{original_name}' processed in {inference_ms} ms: "
        f"{len(boxes)} detection(s) ({fire_n} FIRE, {smoke_n} SMOKE)."
        if boxes
        else f"Image '{original_name}' processed in {inference_ms} ms: no FIRE or SMOKE detected above {int(conf * 100)}% confidence."
    )

    return (
        jsonify(
            {
                "status": "ok",
                "accepted": True,
                "mediaType": "image",
                "mode": "backend",
                "isDemo": False,
                "filename": original_name,
                "sizeBytes": saved_path.stat().st_size,
                "frameSize": {"width": w_img, "height": h_img},
                "inferenceMs": inference_ms,
                "params": {"conf": conf, "iou": iou, "zone": zone},
                "annotatedImageUrl": annotated_url,
                "detections": boxes,
                "recordId": record["id"] if record else None,
                "message": summary_msg,
            }
        ),
        200,
    )


def _process_video_upload(saved_path: Path, original_name: str, conf: float, iou: float, zone: str):
    """Run real YOLO + OpenCV frame-sampled inference on an uploaded video file."""
    cap = cv2.VideoCapture(str(saved_path))
    if not cap.isOpened():
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "Invalid Video",
                    "message": f"OpenCV could not open video '{original_name}'.",
                }
            ),
            400,
        )

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Sample ~2 frames/sec, capped at MAX_VIDEO_SAMPLED_FRAMES for fast CPU turnaround
        stride = max(1, int(round(fps / 2.0)))
        if total_frames > 0 and (total_frames // stride) > MAX_VIDEO_SAMPLED_FRAMES:
            stride = max(stride, total_frames // MAX_VIDEO_SAMPLED_FRAMES)

        annotated_video_name = f"vid_{uuid.uuid4().hex[:10]}.mp4"
        annotated_video_path = ANNOTATED_DIR / annotated_video_name
        writer = cv2.VideoWriter(
            str(annotated_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            max(1.0, fps / stride),
            (max(1, width), max(1, height)),
        )

        frame_detections: list[dict[str, Any]] = []
        best_frame_info: dict[str, Any] | None = None
        sampled_count = 0
        frame_idx = 0
        t0 = time.perf_counter()

        while sampled_count < MAX_VIDEO_SAMPLED_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % stride == 0:
                sampled_count += 1
                timestamp_sec = round(frame_idx / fps, 2)
                boxes = _run_yolo_frame(frame, conf=conf, iou=iou)
                annotated = _draw_detections_on_frame(frame, boxes)
                if writer.isOpened():
                    writer.write(annotated)

                if boxes:
                    frame_detections.append(
                        {
                            "frameIndex": frame_idx,
                            "timestampSec": timestamp_sec,
                            "boxes": boxes,
                        }
                    )
                    top_conf = boxes[0]["confidence"]
                    if best_frame_info is None or top_conf > best_frame_info["topConf"]:
                        best_frame_info = {
                            "topConf": top_conf,
                            "frameIndex": frame_idx,
                            "timestampSec": timestamp_sec,
                            "boxes": boxes,
                            "annotated": annotated,
                        }
            frame_idx += 1

        writer.release()
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    finally:
        cap.release()

    annotated_keyframe_url = None
    record = None
    if best_frame_info is not None:
        keyframe_name = f"key_{uuid.uuid4().hex[:10]}.jpg"
        cv2.imwrite(str(ANNOTATED_DIR / keyframe_name), best_frame_info["annotated"])
        annotated_keyframe_url = f"/api/annotated/{keyframe_name}"
        record = _record_real_detection_event(
            camera=zone,
            source_type=f"Video Upload ({original_name})",
            frame_size={"width": width, "height": height},
            boxes=best_frame_info["boxes"],
            annotated_image_url=annotated_keyframe_url,
            notes=(
                f"Peak frame #{best_frame_info['frameIndex']} ({best_frame_info['timestampSec']}s) "
                f"from {sampled_count} sampled frames of '{original_name}'."
            ),
        )

    total_boxes = sum(len(f["boxes"]) for f in frame_detections)
    annotated_video_url = (
        f"/api/annotated/{annotated_video_name}"
        if annotated_video_path.exists() and annotated_video_path.stat().st_size > 0
        else None
    )

    msg = (
        f"Processed {sampled_count} frames of '{original_name}' in {inference_ms} ms: "
        f"{total_boxes} detection(s) across {len(frame_detections)} frame(s)."
        if total_boxes
        else f"Processed {sampled_count} frames of '{original_name}' in {inference_ms} ms: no FIRE or SMOKE detected."
    )

    return (
        jsonify(
            {
                "status": "ok",
                "accepted": True,
                "mediaType": "video",
                "mode": "backend",
                "isDemo": False,
                "filename": original_name,
                "sizeBytes": saved_path.stat().st_size,
                "params": {"conf": conf, "iou": iou, "zone": zone},
                "videoMetadata": {
                    "width": width,
                    "height": height,
                    "fps": round(fps, 2),
                    "totalFrames": total_frames,
                    "sampledFrames": sampled_count,
                    "stride": stride,
                },
                "inferenceMs": inference_ms,
                "annotatedImageUrl": annotated_keyframe_url,
                "annotatedVideoUrl": annotated_video_url,
                "frameDetections": frame_detections,
                "detections": best_frame_info["boxes"] if best_frame_info else [],
                "recordId": record["id"] if record else None,
                "message": msg,
            }
        ),
        200,
    )


# ---------------------------------------------------------------------------
# Static Frontend & Annotated Media Routes
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def serve_index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/css/<path:filename>", methods=["GET"])
def serve_css(filename: str):
    return send_from_directory(BASE_DIR / "css", filename)


@app.route("/js/<path:filename>", methods=["GET"])
def serve_js(filename: str):
    return send_from_directory(BASE_DIR / "js", filename)


@app.route("/api/annotated/<path:filename>", methods=["GET"])
def serve_annotated_media(filename: str):
    return send_from_directory(ANNOTATED_DIR, filename)


# ---------------------------------------------------------------------------
# REST API Endpoints
# ---------------------------------------------------------------------------
@app.route("/api/health", methods=["GET"])
def get_health():
    """Verify Flask server status and YOLO/OpenCV readiness."""
    return jsonify(_health_payload()), 200


@app.route("/api/status", methods=["GET"])
def get_status():
    """Dashboard status, real detection totals, and model readiness."""
    totals, timeline = _compute_real_totals_and_timeline()
    if not backend_state["yolo_model_loaded"]:
        status_label = "Model Unavailable"
    elif backend_state["camera_active"]:
        status_label = "Live YOLO Active"
    else:
        status_label = "YOLO Backend Ready"

    return (
        jsonify(
            {
                "status": "ok" if backend_state["yolo_model_loaded"] else "degraded",
                "source": "backend",
                "isDemo": False,
                "health": _health_payload(),
                "systemStatus": {
                    "mode": "backend",
                    "statusLabel": status_label,
                    "model": backend_state["yolo_model_name"],
                    "modelSource": backend_state["yolo_model_source"],
                    "yoloModelLoaded": backend_state["yolo_model_loaded"],
                    "modelError": backend_state["model_error"],
                    "opencvVersion": OPENCV_VERSION,
                    "fpsTarget": 30,
                    "cameraActive": backend_state["camera_active"],
                    "cameraConfig": backend_state["camera_config"],
                },
                "totals": totals,
                "timeline": timeline,
            }
        ),
        200,
    )


@app.route("/api/detections", methods=["GET"])
def get_detections():
    """Return real YOLO detections only (empty until real inference runs)."""
    label_filter = request.args.get("label", "").strip().upper()
    min_conf_raw = request.args.get("min_conf")

    if label_filter and label_filter not in {"FIRE", "SMOKE"}:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "Invalid Query Parameter",
                    "message": "'label' filter must be 'FIRE' or 'SMOKE'.",
                }
            ),
            400,
        )

    try:
        min_conf = _parse_threshold(min_conf_raw, "min_conf", 0.0) if min_conf_raw else 0.0
    except ValueError as exc:
        return jsonify({"status": "error", "error": "Invalid Query Parameter", "message": str(exc)}), 400

    items = [
        d
        for d in backend_state["real_detections"]
        if (not label_filter or d.get("label") == label_filter)
        and float(d.get("confidence", 0.0)) >= min_conf
    ]
    return jsonify({"status": "ok", "source": "backend", "isDemo": False, "count": len(items), "items": items}), 200


@app.route("/api/alerts", methods=["GET"])
def get_alerts():
    """Return real alerts triggered by YOLO detections."""
    items = list(backend_state["real_alerts"])
    return jsonify({"status": "ok", "source": "backend", "isDemo": False, "count": len(items), "items": items}), 200


@app.route("/api/alerts/<alert_id>/ack", methods=["POST"])
def toggle_alert_ack(alert_id: str):
    """Toggle acknowledgment state on a real backend alert."""
    for alert in backend_state["real_alerts"]:
        if alert["id"] == alert_id:
            alert["acknowledged"] = not alert["acknowledged"]
            return jsonify({"status": "ok", "alert": alert}), 200
    return jsonify({"status": "error", "error": "Not Found", "message": f"Alert '{alert_id}' not found."}), 404


@app.route("/api/alerts/ack-all", methods=["POST"])
def acknowledge_all_alerts():
    for alert in backend_state["real_alerts"]:
        alert["acknowledged"] = True
    return jsonify({"status": "ok", "count": len(backend_state["real_alerts"])}), 200


@app.route("/api/camera/start", methods=["POST"])
def start_camera():
    """Register camera inference session parameters (requires loaded YOLO model)."""
    if not backend_state["yolo_model_loaded"]:
        return _model_unavailable_response()

    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"status": "error", "error": "Invalid JSON", "message": "Request body must be valid JSON."}), 400

    try:
        conf = _parse_threshold(payload.get("conf"), "conf", 0.45)
        iou = _parse_threshold(payload.get("iou"), "iou", 0.50)
    except ValueError as exc:
        return jsonify({"status": "error", "error": "Validation Error", "message": str(exc)}), 400

    zone = str(payload.get("zone") or "CAM-01 • Warehouse North").strip()
    if not zone:
        return jsonify({"status": "error", "error": "Validation Error", "message": "'zone' cannot be empty."}), 400

    config = {"conf": conf, "iou": iou, "zone": zone}
    backend_state["camera_active"] = True
    backend_state["camera_config"] = config

    return (
        jsonify(
            {
                "status": "ok",
                "mode": "backend",
                "cameraActive": True,
                "inferenceReady": True,
                "config": config,
                "message": (
                    f"Live YOLO detection active on '{zone}' (model: {backend_state['yolo_model_name']}, "
                    f"conf={conf}, iou={iou})."
                ),
            }
        ),
        200,
    )


@app.route("/api/camera/stop", methods=["POST"])
def stop_camera():
    backend_state["camera_active"] = False
    return jsonify({"status": "ok", "cameraActive": False}), 200


@app.route("/api/detect/frame", methods=["POST"])
def detect_live_frame():
    """Run real YOLO + OpenCV inference on a single webcam frame posted as multipart image."""
    if not backend_state["yolo_model_loaded"]:
        return _model_unavailable_response()

    file = request.files.get("frame") or request.files.get("image")
    if file is None:
        return jsonify({"status": "error", "error": "Missing Frame", "message": "Form field 'frame' is required."}), 400

    try:
        conf = _parse_threshold(request.form.get("conf_threshold"), "conf_threshold", 0.45)
        iou = _parse_threshold(request.form.get("iou_threshold"), "iou_threshold", 0.50)
    except ValueError as exc:
        return jsonify({"status": "error", "error": "Validation Error", "message": str(exc)}), 400

    zone = str(request.form.get("zone") or "CAM-01").strip()
    raw_bytes = file.read()
    if not raw_bytes:
        return jsonify({"status": "error", "error": "Empty Frame", "message": "Uploaded frame is empty."}), 400

    import numpy as np  # local import; already required by opencv-python

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        return jsonify({"status": "error", "error": "Invalid Frame", "message": "Could not decode image frame."}), 400

    h_img, w_img = frame_bgr.shape[:2]
    t0 = time.perf_counter()
    boxes = _run_yolo_frame(frame_bgr, conf=conf, iou=iou)
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    record = None
    if boxes and request.form.get("record") == "1":
        annotated = _draw_detections_on_frame(frame_bgr, boxes)
        fname = f"cam_{uuid.uuid4().hex[:10]}.jpg"
        cv2.imwrite(str(ANNOTATED_DIR / fname), annotated)
        record = _record_real_detection_event(
            camera=zone,
            source_type="Live Camera",
            frame_size={"width": w_img, "height": h_img},
            boxes=boxes,
            annotated_image_url=f"/api/annotated/{fname}",
            notes=f"Live camera detection ({inference_ms} ms).",
        )

    return (
        jsonify(
            {
                "status": "ok",
                "isDemo": False,
                "frameSize": {"width": w_img, "height": h_img},
                "inferenceMs": inference_ms,
                "detections": boxes,
                "recordId": record["id"] if record else None,
            }
        ),
        200,
    )


@app.route("/api/upload", methods=["POST"])
@app.route("/api/detect/image", methods=["POST"])
def upload_media():
    """
    Accept image or video upload, validate model availability, and run real
    Ultralytics YOLO + OpenCV inference.
    """
    if not backend_state["yolo_model_loaded"]:
        return _model_unavailable_response()

    media_file = request.files.get("video") or request.files.get("image") or request.files.get("file")
    if media_file is None:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "Missing File",
                    "message": "Please attach an image or video file in field 'video', 'image', or 'file'.",
                }
            ),
            400,
        )

    original_name = (media_file.filename or "").strip()
    if not original_name:
        return jsonify({"status": "error", "error": "Empty Filename", "message": "Filename cannot be empty."}), 400

    ext = Path(original_name).suffix.lower()
    is_image = ext in ALLOWED_IMAGE_EXTENSIONS
    is_video = ext in ALLOWED_VIDEO_EXTENSIONS
    if not (is_image or is_video):
        allowed = ", ".join(sorted(ALLOWED_IMAGE_EXTENSIONS | ALLOWED_VIDEO_EXTENSIONS))
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "Unsupported Media Type",
                    "message": f"Unsupported extension '{ext}'. Allowed formats: {allowed}.",
                }
            ),
            400,
        )

    try:
        conf = _parse_threshold(request.form.get("conf_threshold"), "conf_threshold", 0.45)
        iou = _parse_threshold(request.form.get("iou_threshold"), "iou_threshold", 0.50)
    except ValueError as exc:
        return jsonify({"status": "error", "error": "Validation Error", "message": str(exc)}), 400

    zone = str(request.form.get("zone") or "CAM-01 • Warehouse North").strip()

    safe_name = secure_filename(original_name) or f"upload{ext}"
    unique_name = f"{uuid.uuid4().hex[:10]}_{safe_name}"
    saved_path = UPLOAD_DIR / unique_name
    media_file.save(saved_path)

    if saved_path.stat().st_size == 0:
        saved_path.unlink(missing_ok=True)
        return jsonify({"status": "error", "error": "Empty File", "message": "Uploaded file is 0 bytes."}), 400

    if is_image:
        return _process_image_upload(saved_path, original_name, conf=conf, iou=iou, zone=zone)
    return _process_video_upload(saved_path, original_name, conf=conf, iou=iou, zone=zone)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    logger.info("Starting PyroWatch AI Flask server on port %d", port)
    app.run(host="0.0.0.0", port=port, debug=False)
