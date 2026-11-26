"""Deteksi orang + ID stabil: YOLO (ultralytics) -> BoxMOT BoT-SORT + ReID OSNet-AIN.

Setiap frame:
    frame BGR --YOLO (kelas 'person')--> kotak N x 6
              --BoT-SORT (gerak + penampilan ReID)--> track M x 8
                 kolom: x1, y1, x2, y2, track_id, confidence, class_id, det_index

ReID membuat ID lebih tahan saat orang tertutup sebentar atau berpapasan,
dibanding ByteTrack yang hanya memakai posisi/gerak.
Hanya satu kamera: ID lintas kamera belum ditangani di sini.
"""

from pathlib import Path

import os
import cv2
import numpy as np

from vad_engine import REPO_ROOT

MODELS_DIR = REPO_ROOT / "models"   # bobot YOLO & ReID disimpan di sini
os.environ.setdefault("YOLO_CONFIG_DIR", str(MODELS_DIR))
PERSON_CLASS = 0                    # COCO: 0 = person


class PersonTracker:
    def __init__(self, fps=25.0, device="cuda:0", det_model="yolo26s.pt",
                 reid_model="osnet_ain_x1_0_msmt17", det_conf=0.3,
                 max_lost_seconds=3.0, imgsz=960):
        from ultralytics import YOLO
        from boxmot import BotSort, BotSortConfig, ReIDConfig

        MODELS_DIR.mkdir(exist_ok=True)
        det_path = Path(det_model)
        if not det_path.is_absolute() and det_path.parent == Path("."):
            det_path = MODELS_DIR / det_path.name  # ultralytics mengunduh ke sini bila belum ada
        self.detector = YOLO(str(det_path))
        self.device = device
        self.det_conf = det_conf
        self.imgsz = imgsz
        self.half = str(device).startswith("cuda")

        fps = fps if fps and 1 < fps <= 120 else 25.0
        self.tracker = BotSort(
            config=BotSortConfig(
                # ID bertahan selama ini walau orang hilang sesaat (tertutup tiang dsb.)
                max_lost_frames=int(max_lost_seconds * fps),
            ),
            reid=ReIDConfig(model=reid_model, device=str(device),
                            precision="fp16" if self.half else "fp32"),
            class_ids=(PERSON_CLASS,),
            class_names={PERSON_CLASS: "person"},
        )
        print(f"[Tracker] YOLO {det_path.name} + BoT-SORT + ReID {reid_model}")

    def update(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Satu frame -> array track (M, 8). Panggil untuk SETIAP frame."""
        res = self.detector.predict(
            frame_bgr, classes=[PERSON_CLASS], conf=self.det_conf, imgsz=self.imgsz,
            device=self.device, quantize="fp16" if self.half else None, verbose=False,
        )[0]
        b = res.boxes
        if b is None or len(b) == 0:
            dets = np.empty((0, 6), dtype=np.float32)
        else:
            dets = np.column_stack([
                b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy(),
            ]).astype(np.float32)
        tracks = self.tracker.update(dets, frame_bgr)
        return tracks if tracks is not None else np.empty((0, 8))

    def reset(self):
        self.tracker.reset()


def crop_person(frame_bgr: np.ndarray, box, context: float = 0.35) -> np.ndarray:
    """Crop orang + sedikit konteks sekitar, dibuat persegi supaya cocok untuk CLIP.

    Konteks (tas, pintu, motor di dekatnya) ikut masuk karena aksi kejahatan
    sering terlihat dari interaksi dengan benda di sekitar orang.
    """
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * context)
    side = max(side, 32)
    a1, b1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    a2, b2 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    crop = frame_bgr[b1:b2, a1:a2]
    if crop.size == 0:
        return frame_bgr
    ch, cw = crop.shape[:2]
    if ch != cw:  # isi sisi pendek dengan hitam agar tidak terdistorsi
        s = max(ch, cw)
        crop = cv2.copyMakeBorder(crop, 0, s - ch, 0, s - cw, cv2.BORDER_CONSTANT)
    return crop
