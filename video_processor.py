import base64
import logging
import os
import sys
from pathlib import Path

import cv2
import torch


BASE_DIR = Path(__file__).resolve().parent
LOCAL_ULTRALYTICS = BASE_DIR / "ultralytics"
if LOCAL_ULTRALYTICS.exists() and str(LOCAL_ULTRALYTICS) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

YOLO_CONFIG_DIR = BASE_DIR / ".ultralytics"
YOLO_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG_DIR))

from ultralytics import YOLO  # noqa: E402


LOGGER = logging.getLogger(__name__)


class VideoProcessor:
    def __init__(self, model_path):
        self.model_path = Path(model_path)
        self.model = None
        self.class_names = {}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def initialize(self):
        if self.model is not None:
            return

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        try:
            LOGGER.info("Loading model with YOLO: %s", self.model_path)
            self.model = YOLO(str(self.model_path))
            self.model.to(self.device)
            self.class_names = getattr(self.model, "names", {}) or {}
            LOGGER.info("Model loaded on %s with classes: %s", self.device, self.class_names)
        except Exception as exc:
            raise RuntimeError(f"Unable to load model: {exc}") from exc

    def detect_image(self, image, conf=0.25):
        self.initialize()
        results = self.model(image, conf=conf, verbose=False)
        summary = self._summarize_results(results)
        annotated_image = self._draw_detections(image.copy(), summary["detections"])

        ok, buffer = cv2.imencode(".jpg", annotated_image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise RuntimeError("Failed to encode annotated image.")

        encoded = base64.b64encode(buffer).decode("utf-8")
        return {
            "has_detections": summary["total_detections"] > 0,
            "detection_count": summary["total_detections"],
            "species_sex_counts": summary["species_sex_counts"],
            "species_total_counts": summary["species_total_counts"],
            "summary_lines": summary["summary_lines"],
            "average_confidence": summary["average_confidence"],
            "detections": summary["detections"],
            "annotated_image": f"data:image/jpeg;base64,{encoded}",
        }

    def _summarize_results(self, results):
        detections = []
        total_confidence = 0.0
        species_sex_counts = {}
        species_total_counts = {}

        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue

            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                label = self.class_names.get(class_id, str(class_id))
                species, sex = self._parse_label(label)
                xyxy = [int(value) for value in box.xyxy[0].tolist()]

                detections.append({
                    "class_id": class_id,
                    "label": label,
                    "species": species,
                    "sex": sex,
                    "confidence": confidence,
                    "bbox": xyxy,
                })

                total_confidence += confidence
                species_total_counts[species] = species_total_counts.get(species, 0) + 1
                species_sex_counts.setdefault(species, {"Female": 0, "Male": 0, "Unknown": 0})
                species_sex_counts[species][sex] += 1

        total = len(detections)
        summary_lines = []
        for species in sorted(species_sex_counts):
            counts = species_sex_counts[species]
            summary_lines.append(f"{species}: Female {counts['Female']}; Male {counts['Male']}")

        return {
            "total_detections": total,
            "detections": detections,
            "species_sex_counts": species_sex_counts,
            "species_total_counts": species_total_counts,
            "summary_lines": summary_lines,
            "average_confidence": (total_confidence / total) if total else 0.0,
        }

    @staticmethod
    def _parse_label(label):
        if "_" not in label:
            return label, "Unknown"

        species, raw_sex = label.rsplit("_", 1)
        normalized = raw_sex.strip().lower()
        if normalized in {"female", "f"}:
            return species, "Female"
        if normalized in {"male", "m"}:
            return species, "Male"
        return species, "Unknown"

    @staticmethod
    def _draw_detections(image, detections):
        for detection in detections:
            x1, y1, x2, y2 = detection["bbox"]
            sex = detection["sex"]
            color = (46, 125, 246) if sex == "Male" else (214, 73, 134) if sex == "Female" else (92, 92, 92)
            label = f"{detection['species']} {sex} {detection['confidence']:.2f}"

            cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
            (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
            label_y = max(y1 - 10, text_height + baseline + 8)
            cv2.rectangle(
                image,
                (x1, label_y - text_height - baseline - 8),
                (x1 + text_width + 10, label_y + baseline - 2),
                color,
                -1,
            )
            cv2.putText(
                image,
                label,
                (x1 + 5, label_y - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return image
