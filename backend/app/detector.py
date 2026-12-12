"""Product detector: our fine-tuned YOLO (notebooks 06*). Photo in, boxes and a product list out."""

import io
import threading

from PIL import Image, ImageOps

try:                                   # iPhone photos
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass


TILE_SIDE = 0.6          # tile = 60% of the width / height, so neighbouring tiles overlap by 20%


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

    def _predict(self, im: Image.Image, conf: float, dx: int = 0, dy: int = 0):
        r = self.model.predict(im, conf=conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        return [(c, p, [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy])
                for c, p, b in zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]

    def detect(self, im: Image.Image, conf: float, tile_conf: float | None = None) -> list[dict]:
        """tile_conf set: also look at four overlapping crops (60% of each side) and keep their boxes with
        confidence >= tile_conf; everything is merged by per-class NMS. Small products on a crowded table become
        larger for the 640 px model; the stricter tile threshold keeps extra items low (reports/table_tiles.csv)."""
        tiles = tile_conf is not None
        with self._lock:
            found = self._predict(im, conf)
            if tiles:
                W, H = im.size
                tw, th = int(W * TILE_SIDE), int(H * TILE_SIDE)
                for x0 in (0, W - tw):
                    for y0 in (0, H - th):
                        found += self._predict(im.crop((x0, y0, x0 + tw, y0 + th)), tile_conf, x0, y0)
        if tiles and found:
            import torch
            from torchvision.ops import batched_nms
            boxes = torch.tensor([f[2] for f in found], dtype=torch.float32)
            keep = batched_nms(boxes, torch.tensor([f[1] for f in found]), torch.tensor([f[0] for f in found]), 0.5)
            found = [found[i] for i in keep.tolist()]
        return [{"label": self.names[c], "confidence": round(p, 3), "box": [round(v, 1) for v in b]} for c, p, b in found]

    @staticmethod
    def products(detections: list[dict]) -> list[dict]:
        """One entry per class with the best confidence and the number of boxes, most confident first."""
        best: dict[str, dict] = {}
        for d in detections:
            e = best.setdefault(d["label"], {"key": d["label"], "confidence": 0.0, "count": 0})
            e["confidence"] = max(e["confidence"], d["confidence"])
            e["count"] += 1
        return sorted(best.values(), key=lambda e: -e["confidence"])
