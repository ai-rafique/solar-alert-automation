"""
Solar Panel Fault Detection — Local Inference Script
=====================================================
Runs a trained MobileNetV2 model against a video file (or webcam).
Flags faulty frames, calls DeepSeek for a human-readable alert description,
then POSTs the result to an n8n webhook.

Requirements:
    pip install opencv-python tensorflow requests pillow

Usage:
    python inference.py --video path/to/video.mp4
    python inference.py --video 0                    # webcam
    python inference.py --video path/to/video.mp4 --threshold 0.80 --skip 10

Files needed (from Colab):
    solar_panel_model.h5
    class_map.json
"""

import cv2
import json
import time
import base64
import argparse
import requests
import numpy as np
import tensorflow as tf
from datetime import datetime
from PIL import Image
from io import BytesIO

# ── CONFIG ────────────────────────────────────────────────────────────────────

MODEL_PATH     = "solar_panel_model.h5"
CLASS_MAP_PATH = "class_map.json"
IMG_SIZE       = (224, 224)

# Classes considered faulty — anything not 'Clean'
FAULT_CLASSES = {"Bird-drop", "Dusty", "Electrical-damage", "Physical-Damage", "Snow-Covered"}

# Minimum confidence to trigger an alert
DEFAULT_THRESHOLD = 0.75

# Process every Nth frame (1 = every frame, 5 = every 5th, etc.)
DEFAULT_FRAME_SKIP = 5

# Minimum seconds between n8n POSTs (avoid flooding)
ALERT_COOLDOWN_SECONDS = 10

# ── FILL THESE IN ─────────────────────────────────────────────────────────────
N8N_WEBHOOK_URL  = "N8N-WEBHOOK-HERE"
DEEPSEEK_API_KEY = "DEEPSEEK-API-KEY-HERE"
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
# ─────────────────────────────────────────────────────────────────────────────


def load_model_and_classes():
    print(f"Loading model from {MODEL_PATH} ...")
    model = tf.keras.models.load_model(MODEL_PATH)

    with open(CLASS_MAP_PATH) as f:
        class_map = json.load(f)  # {"0": "Bird-drop", "1": "Clean", ...}

    index_to_class = {int(k): v for k, v in class_map.items()}
    print(f"Classes: {list(index_to_class.values())}")
    return model, index_to_class


def preprocess_frame(frame):
    """Convert an OpenCV BGR frame to a model-ready tensor."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb).resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def frame_to_base64(frame):
    """Encode an OpenCV frame as a JPEG base64 string for the webhook payload."""
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buffer).decode('utf-8')


def call_deepseek(fault_class: str, confidence: float, timestamp_str: str) -> str:
    """
    Ask DeepSeek to generate a concise, human-readable alert message
    describing the detected fault. Falls back gracefully if the API is down.
    """
    prompt = (
        f"A solar panel monitoring system detected a fault in a video feed.\n\n"
        f"Fault type   : {fault_class}\n"
        f"Confidence   : {confidence * 100:.1f}%\n"
        f"Detected at  : {timestamp_str}\n\n"
        f"Write a concise (2-3 sentences) maintenance alert message for the operations team. "
        f"Be specific about the fault type and its potential impact on panel efficiency. "
        f"Do not use bullet points."
    )

    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 150,
        "temperature": 0.4
    }

    try:
        resp = requests.post(DEEPSEEK_API_URL, headers=headers, json=payload, timeout=10)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"  [DeepSeek] API call failed: {e}")
        return (
            f"Fault detected: {fault_class} at {timestamp_str} "
            f"with {confidence*100:.1f}% confidence. Manual inspection recommended."
        )


def post_to_n8n(fault_class: str, confidence: float, timestamp_str: str,
                frame_number: int, alert_message: str, frame_b64: str):
    """POST the detection event to the n8n webhook."""
    payload = {
        "timestamp"    : timestamp_str,
        "frame_number" : frame_number,
        "fault_class"  : fault_class,
        "confidence"   : round(confidence, 4),
        "alert_message": alert_message,
        "frame_image"  : frame_b64     # base64 JPEG — n8n can save or attach to email
    }

    try:
        resp = requests.post(N8N_WEBHOOK_URL, json=payload, timeout=10)
        resp.raise_for_status()
        print(f"  [n8n] Webhook triggered successfully (status {resp.status_code})")
    except Exception as e:
        print(f"  [n8n] Webhook failed: {e}")


def draw_overlay(frame, fault_class: str, confidence: float, is_fault: bool):
    """Draw detection result on the frame for the live preview window."""
    h, w = frame.shape[:2]

    color = (0, 0, 220) if is_fault else (0, 200, 0)
    label = f"{'FAULT' if is_fault else 'OK'}: {fault_class} ({confidence*100:.1f}%)"

    # Semi-transparent banner at the top
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), color, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    # Red border on fault frames
    if is_fault:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 220), 4)

    return frame


def run(video_source, threshold: float, frame_skip: int):
    model, index_to_class = load_model_and_classes()

    cap = cv2.VideoCapture(int(video_source) if video_source.isdigit() else video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {video_source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\nVideo: {video_source} | FPS: {fps:.1f} | Total frames: {total_frames}")
    print(f"Confidence threshold : {threshold}")
    print(f"Frame skip           : {frame_skip}")
    print(f"Alert cooldown       : {ALERT_COOLDOWN_SECONDS}s\n")
    print("Press Q to quit\n")

    frame_num     = 0
    alert_count   = 0
    last_alert_ts = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video.")
            break

        frame_num += 1

        # Skip frames for performance
        if frame_num % frame_skip != 0:
            continue

        # ── Inference ────────────────────────────────────────────────────────
        tensor = preprocess_frame(frame)
        preds  = model.predict(tensor, verbose=0)[0]
        idx    = int(np.argmax(preds))
        confidence  = float(preds[idx])
        fault_class = index_to_class[idx]
        is_fault    = fault_class in FAULT_CLASSES and confidence >= threshold

        timestamp_s  = frame_num / fps
        timestamp_str = str(datetime.now().strftime("%Y-%m-%d %H:%M:%S")) + \
                        f" (video {int(timestamp_s // 60):02d}:{int(timestamp_s % 60):02d})"

        # ── Console output ────────────────────────────────────────────────────
        marker = "⚠️  FAULT" if is_fault else "✓  OK   "
        print(f"Frame {frame_num:05d} | {timestamp_str} | {marker} | {fault_class} ({confidence*100:.1f}%)")

        # ── Alert pipeline ────────────────────────────────────────────────────
        if is_fault:
            now = time.time()
            if now - last_alert_ts >= ALERT_COOLDOWN_SECONDS:
                last_alert_ts = now
                alert_count  += 1
                print(f"\n  → Alert #{alert_count} triggered")

                # 1. DeepSeek generates the message
                print("  → Calling DeepSeek for alert message ...")
                alert_message = call_deepseek(fault_class, confidence, timestamp_str)
                print(f"  → Message: {alert_message}\n")

                # 2. POST to n8n
                print("  → Posting to n8n webhook ...")
                frame_b64 = frame_to_base64(frame)
                post_to_n8n(fault_class, confidence, timestamp_str,
                            frame_num, alert_message, frame_b64)
                print()

        # ── Live preview ──────────────────────────────────────────────────────
        display = draw_overlay(frame.copy(), fault_class, confidence, is_fault)
        cv2.imshow("Solar Panel Fault Detection", display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Quit signal received.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone. Processed {frame_num} frames, triggered {alert_count} alerts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Solar panel fault detection — local inference")
    parser.add_argument("--video",     type=str,   default="0",
                        help="Path to video file, or 0 for webcam")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help=f"Confidence threshold for fault alert (default: {DEFAULT_THRESHOLD})")
    parser.add_argument("--skip",      type=int,   default=DEFAULT_FRAME_SKIP,
                        help=f"Process every Nth frame (default: {DEFAULT_FRAME_SKIP})")
    args = parser.parse_args()

    run(args.video, args.threshold, args.skip)
