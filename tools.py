"""
Tools for the AI Agent:
- Detect candidate balls with YOLO-World.
- Classify each candidate with CLIP and HSV.
- Count balls matching a requested color.
Only this tool is currently implemented; other object-detection tasks are unavailable.
"""

import os
from collections import Counter
from typing import List, Dict, Any

import cv2
import numpy as np
import torch
from PIL import Image as PILImage
from transformers import CLIPModel, CLIPProcessor
from ultralytics import YOLOWorld

PROJECT_DIR = "/content/drive/MyDrive/AI_Agent"
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
YOLO_MODEL_NAME = "yolov8s-worldv2.pt"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

COLORS = [
    "red", "blue", "light blue", "green", "yellow", "orange",
    "pink", "purple", "white", "black", "gray", "brown"
]

_yolo = None
_clip = None
_clip_processor = None


def _load_models():
    """Load models once, then reuse them on later calls."""
    global _yolo, _clip, _clip_processor

    if _yolo is None:
        _yolo = YOLOWorld(YOLO_MODEL_NAME)
        _yolo.set_classes(["ball"])

    if _clip is None or _clip_processor is None:
        _clip = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE)
        _clip.eval()
        _clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)

    return _yolo, _clip, _clip_processor


def _detect_tiled(image, yolo):
    """Run YOLO-World over overlapping tiles and remove near-duplicate boxes."""
    height, width = image.shape[:2]
    tile_size = 512
    overlap = 0.25
    step = int(tile_size * (1 - overlap))

    xs = list(range(0, max(width - tile_size, 0) + 1, step))
    ys = list(range(0, max(height - tile_size, 0) + 1, step))

    if not xs or xs[-1] + tile_size < width:
        xs.append(max(width - tile_size, 0))
    if not ys or ys[-1] + tile_size < height:
        ys.append(max(height - tile_size, 0))

    boxes_all, scores_all = [], []

    for y in sorted(set(ys)):
        for x in sorted(set(xs)):
            tile = image[y:min(y + tile_size, height),
                         x:min(x + tile_size, width)]

            results = yolo.predict(
                tile,
                conf=0.015,
                imgsz=1024,
                max_det=300,
                device=0 if DEVICE == "cuda" else "cpu",
                verbose=False
            )

            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                boxes_all.append([x1 + x, y1 + y, x2 + x, y2 + y])
                scores_all.append(float(box.conf[0]))

    if not boxes_all:
        return []

    order = np.argsort(scores_all)[::-1]
    kept = []

    for idx in order:
        x1, y1, x2, y2 = boxes_all[idx]
        area1 = max(0, x2 - x1) * max(0, y2 - y1)
        duplicate = False

        for kept_idx in kept:
            ox1, oy1, ox2, oy2 = boxes_all[kept_idx]
            ix1, iy1 = max(x1, ox1), max(y1, oy1)
            ix2, iy2 = min(x2, ox2), min(y2, oy2)

            intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area2 = max(0, ox2 - ox1) * max(0, oy2 - oy1)
            smaller_area = min(area1, area2)

            if smaller_area > 0 and intersection / smaller_area >= 0.85:
                duplicate = True
                break

        if not duplicate:
            kept.append(idx)

    return [(boxes_all[i], scores_all[i]) for i in kept]


def _detect_color_hsv(crop):
    """Estimate the dominant color using HSV thresholds."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    median_s = np.median(s)
    median_v = np.median(v)

    if median_s < 40:
        if median_v > 200:
            return "white"
        if median_v < 45:
            return "black"
        return "gray"

    valid = (s > 40) & (v > 40)
    if np.sum(valid) == 0:
        return "unknown"

    hue = h[valid]
    ranges = {
        "red": [(0, 10), (170, 179)],
        "orange": [(11, 22)],
        "yellow": [(23, 34)],
        "green": [(35, 85)],
        "light blue": [(86, 100)],
        "blue": [(101, 130)],
        "purple": [(131, 155)],
        "pink": [(156, 169)]
    }

    counts = {
        color: sum(np.sum((hue >= low) & (hue <= high))
                   for low, high in intervals)
        for color, intervals in ranges.items()
    }

    if max(counts.values()) == 0:
        return "unknown"
    return max(counts, key=counts.get)


def count_balls_by_color(image_paths: List[str], color: str) -> Dict[str, Any]:
    """
    Count candidate balls of a requested color in one or more image files.

    Returns a JSON-serializable dictionary suitable for an AI Agent tool result.
    """
    if isinstance(image_paths, str):
        image_paths = [image_paths]

    if not image_paths:
        raise ValueError("Please provide at least one image path.")

    color = color.strip().lower()
    if not color:
        raise ValueError("A color must be provided.")

    yolo, clip, processor = _load_models()
    colors = COLORS.copy()
    if color not in colors:
        colors.append(color)
    prompts = [f"a {item} ball" for item in colors]

    totals = {"clip": 0, "hsv": 0, "agreed": 0}
    results_summary = []

    for image_index, path in enumerate(image_paths):
        image = cv2.imread(path)
        if image is None:
            results_summary.append({
                "image": path,
                "error": "Could not read image file."
            })
            continue

        detections = _detect_tiled(image, yolo)
        crops, valid_boxes = [], []

        for box, _score in detections:
            x1, y1, x2, y2 = box
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
            crop = image[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            height, width = crop.shape[:2]
            crop = crop[height // 5:4 * height // 5,
                        width // 5:4 * width // 5]
            if crop.size == 0:
                continue

            crops.append(PILImage.fromarray(
                cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            ))
            valid_boxes.append((x1, y1, x2, y2))

        if not crops:
            results_summary.append({
                "image": path,
                "yolo_candidates": len(detections),
                "clip_count": 0,
                "hsv_count": 0,
                "agreed_count": 0,
                "output_image": None
            })
            continue

        inputs = processor(
            text=prompts,
            images=crops,
            return_tensors="pt",
            padding=True
        )
        inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = clip(**inputs)
            probabilities = outputs.logits_per_image.softmax(dim=1)

        clip_colors = [
            colors[int(row.argmax())] for row in probabilities
        ]
        hsv_colors = [
            _detect_color_hsv(cv2.cvtColor(
                np.array(crop), cv2.COLOR_RGB2BGR
            ))
            for crop in crops
        ]

        clip_count = hsv_count = agreed_count = 0

        for box, clip_color, hsv_color in zip(
            valid_boxes, clip_colors, hsv_colors
        ):
            if color == "blue":
                clip_match = clip_color in ("blue", "light blue")
                hsv_match = hsv_color in ("blue", "light blue")
            else:
                clip_match = clip_color == color
                hsv_match = hsv_color == color

            clip_count += int(clip_match)
            hsv_count += int(hsv_match)
            agreed_count += int(clip_match and hsv_match)

            if clip_match or hsv_match:
                x1, y1, x2, y2 = box
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
                label = f"C:{clip_color} H:{hsv_color}"
                cv2.putText(
                    image, label, (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                )

        totals["clip"] += clip_count
        totals["hsv"] += hsv_count
        totals["agreed"] += agreed_count

        output_path = os.path.join(
            OUTPUT_DIR, f"agent_output_{image_index}.jpg"
        )
        cv2.imwrite(output_path, image)

        results_summary.append({
            "image": path,
            "yolo_candidates": len(detections),
            "clip_count": clip_count,
            "hsv_count": hsv_count,
            "agreed_count": agreed_count,
            "output_image": output_path
        })

    return {
        "task": "count_balls_by_color",
        "requested_color": color,
        "images_processed": len(image_paths),
        "totals": totals,
        "per_image": results_summary,
        "note": (
            "Counts are model estimates. 'agreed' counts detections where "
            "both CLIP and HSV predicted the requested color."
        )
    }
