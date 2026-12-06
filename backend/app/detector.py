"""Product detector: our fine-tuned YOLO (notebooks 06*). Photo in, boxes and a product list out."""

import io
import threading

from PIL import Image, ImageOps

try:                                   # iPhone photos
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass


class Detector:
    def __init__(self, weights, device: str = "cuda", imgsz: int = 640):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.names = self.model.names
        self.device, self.imgsz = device, imgsz
        self._lock = threading.Lock()

    @staticmethod
    def load_image(data: bytes) -> Image.Image:
        im = Image.open(io.BytesIO(data))
        return ImageOps.exif_transpose(im).convert("RGB")   # boxes match what the browser shows

    def detect(self, im: Image.Image, conf: float) -> list[dict]:
        with self._lock:
            r = self.model.predict(im, conf=conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        return [{"label": self.names[c], "confidence": round(p, 3), "box": [round(v, 1) for v in b]}
                for c, p, b in zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]

    @staticmethod
    def products(detections: list[dict]) -> list[dict]:
        """One entry per class with the best confidence and the number of boxes, most confident first."""
        best: dict[str, dict] = {}
        for d in detections:
            e = best.setdefault(d["label"], {"key": d["label"], "confidence": 0.0, "count": 0})
            e["confidence"] = max(e["confidence"], d["confidence"])
            e["count"] += 1
        return sorted(best.values(), key=lambda e: -e["confidence"])
