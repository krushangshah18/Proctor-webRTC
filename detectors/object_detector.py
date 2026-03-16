from __future__ import annotations

import numpy as np
from ultralytics import YOLO


# ── IoU / merge helpers (unchanged from original) ────────────────────────────

def compute_iou(boxA, boxB) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)
    inter_area = inter_w * inter_h

    if inter_area == 0:
        return 0.0

    boxA_area = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxB_area = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter_area / float(boxA_area + boxB_area - inter_area)


def merge_by_class(detections, classes, iou_threshold=0.5):
    final = []
    used  = set()
    grouped: dict = {}

    for i, d in enumerate(detections):
        if d["class"] in classes:
            grouped.setdefault(d["class"], []).append((i, d))
        else:
            final.append(d)

    for cls, items in grouped.items():
        clusters = []
        for idx, det in items:
            if idx in used:
                continue
            used.add(idx)
            cluster = [det]
            for jdx, other in items:
                if jdx in used:
                    continue
                if compute_iou(det["bbox"], other["bbox"]) >= iou_threshold:
                    cluster.append(other)
                    used.add(jdx)
            clusters.append(cluster)

        for cluster in clusters:
            best = max(
                cluster,
                key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]),
            )
            final.append(best)

    return final


# ── ObjectDetector ────────────────────────────────────────────────────────────

_ALLOWED = {"person", "cell_phone", "book", "headphone", "earbud"}


class ObjectDetector:
    """
    Wraps the YOLO model with two inference modes:

      detect(frame)         — single frame, unchanged from original.
      detect_batch(frames)  — one YOLO forward pass for N frames, returns
                              one detection list per frame.

    The single shared instance lives in ProctorCoordinator.
    Both methods are safe to call from the async event loop because
    YOLO's forward pass releases the GIL during the C++/CUDA compute.
    """

    def __init__(
        self,
        model_path:   str   = "finalBestV5.pt",
        default_conf: float = 0.50,
        person_conf:  float = 0.30,
        phone_conf:   float = 0.65,
        book_conf:    float = 0.70,
        audio_conf:   float = 0.41,
    ):
        self.model = YOLO(model_path)

        self.default_conf     = default_conf
        self.person_conf      = person_conf
        self.class_thresholds = {
            "cell_phone": phone_conf,
            "book"      : book_conf,
            "headphone" : audio_conf,
            "earbud"    : audio_conf,
        }

        # ONNX models exported with a fixed batch-size=1 don't accept a list
        # of frames. Detect this once at init so detect_batch() can fall back
        # to sequential single-frame calls instead of crashing at runtime.
        self._supports_batch: bool = not str(model_path).lower().endswith(".onnx")

    # ── Shared result parser ──────────────────────────────────────────────────

    def _parse_result(self, r) -> list[dict]:
        """
        Parse one ultralytics Results object into a list of detection dicts.
        Used by both detect() and detect_batch().
        """
        detections = []
        for box in r.boxes:
            cls_id = int(box.cls[0])
            name   = self.model.names[cls_id]
            conf   = float(box.conf[0])

            if name not in _ALLOWED:
                continue

            threshold = self.class_thresholds.get(name, self.default_conf)
            if conf < threshold:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append({
                "class"     : name,
                "confidence": conf,
                "bbox"      : (x1, y1, x2, y2),
            })
        return detections

    # ── Single-frame inference (unchanged behaviour) ──────────────────────────

    def detect(self, frame: np.ndarray) -> list[dict]:
        """Run YOLO on a single frame. Returns a flat list of detection dicts."""
        results = self.model(frame, verbose=False)
        # results is a list with one Results object for a single frame
        return self._parse_result(results[0])

    # ── Batch inference ───────────────────────────────────────────────────────

    def detect_batch(self, frames: list[np.ndarray]) -> list[list[dict]]:
        """
        Run YOLO over N frames.

        For .pt models: single forward pass (batch dimension > 1 supported).
        For .onnx models exported with fixed batch=1: falls back to N
        sequential detect() calls — same correctness, slightly higher latency.

        Args:
            frames: List of BGR numpy arrays, one per active candidate.

        Returns:
            List of detection lists, same length and order as `frames`.
        """
        if not frames:
            return []

        if self._supports_batch:
            # One GPU/CPU forward pass for all N frames
            all_results = self.model(frames, verbose=False)
            return [self._parse_result(r) for r in all_results]
        else:
            # ONNX fixed-batch fallback: call detect() for each frame
            return [self.detect(f) for f in frames]
