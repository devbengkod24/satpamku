"""Deteksi orang + ID stabil 2-Layer (CPU & GPU):
  Layer 1 (Short-Term MOT): YOLO26s -> BoxMOT OccluBoost / BoT-SORT / ByteTrack
                            dengan variable_dt Kalman & threshold terkalibrasi CCTV.
  Layer 2 (Long-Term Re-ID): GlobalIDGallery (memori default 10 menit / 600 dtk)
                             untuk mempertahankan ID saat orang keluar-masuk kamera
                             atau sempat terpotong/tertutup parah.

Setiap frame deteksi:
    frame BGR --YOLO (kelas 'person', conf rendah agar second-pass aktif)--> kotak N x 6
              --Layer 1 (gerak + ReID short-term)--> track M x 8 (local_id)
              --Layer 2 (GlobalIDGallery selektif, hemat CPU/GPU)--> track M x 8 (global_id)
                 kolom: x1, y1, x2, y2, track_id, confidence, class_id, det_index

Di CPU:
    Layer 1 default memakai ByteTrack (super cepat, tanpa Re-ID tiap frame),
    sementara Layer 2 menjalankan Re-ID ringan (osnet_x0_25_msmt17 atau model .onnx)
    HANYA saat track baru lahir & refresh berkala (~2 dtk), sehingga ID tetap
    tahan keluar-masuk kamera tanpa membebani FPS CPU.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from reid_gallery import BoxMOTReIDEmbedder, GlobalIDGallery
from vad_engine import REPO_ROOT

MODELS_DIR = REPO_ROOT / "models"   # bobot YOLO & ReID disimpan di sini
os.environ.setdefault("YOLO_CONFIG_DIR", str(MODELS_DIR))
PERSON_CLASS = 0                    # COCO: 0 = person

DEFAULT_DET_GPU = "yolo26s.pt"
DEFAULT_DET_CPU_CANDIDATES = ("yolo26n.onnx", "yolo26n.pt", "yolo26s.onnx", "yolo26s.pt")
DEFAULT_REID_GPU = "osnet_ain_x1_0_msmt17"
DEFAULT_REID_CPU = "osnet_x0_25_msmt17"
VALID_TRACKERS = ("auto", "occluboost", "botsort", "bytetrack")


def _resolve_det_model(det_model: str | None, *, is_gpu: bool) -> Path:
    """Pilih bobot YOLO terbaik (auto: yolo26n/onnx lokal di CPU, yolo26s.pt di GPU)."""
    MODELS_DIR.mkdir(exist_ok=True)
    raw = (det_model or "auto").strip()
    if raw.lower() == "auto":
        if is_gpu:
            return MODELS_DIR / DEFAULT_DET_GPU
        for name in DEFAULT_DET_CPU_CANDIDATES:
            cand = MODELS_DIR / name
            if cand.is_file():
                return cand
        return MODELS_DIR / DEFAULT_DET_GPU
    p = Path(raw)
    if not p.is_absolute() and p.parent == Path("."):
        p = MODELS_DIR / p.name
    return p


def _resolve_reid_model(reid_model: str | None, *, is_gpu: bool) -> str:
    """Pilih model Re-ID; di CPU otomatis pakai bobot .onnx lokal jika tersedia."""
    if not reid_model or str(reid_model).lower() == "auto":
        target = DEFAULT_REID_GPU if is_gpu else DEFAULT_REID_CPU
    else:
        target = str(reid_model).strip()
    if not is_gpu and not target.lower().endswith(".onnx") and os.environ.get("SATPAM_DISABLE_ONNX", "0") != "1":
        stem = Path(target).stem
        for base in (MODELS_DIR, REPO_ROOT / "boxmot" / "models"):
            cand = base / f"{stem}.onnx"
            if cand.is_file():
                return str(cand)
    return target


class PersonTracker:
    def __init__(
        self,
        fps: float = 25.0,
        device: str = "cuda:0",
        det_model: str = "auto",
        reid_model: str = "auto",
        det_conf: float = 0.25,
        max_lost_seconds: float = 4.0,
        imgsz: int | None = None,
        tracker_type: str = "auto",
        gallery_ttl_seconds: float = 600.0,
        gallery_sim_thresh: float = 0.68,
        enable_gallery: bool = True,
        gallery_embed_fn=None,
    ):
        from ultralytics import YOLO

        self.device = device
        self.half = str(device).startswith("cuda")
        det_path = _resolve_det_model(det_model, is_gpu=self.half)
        self.det_conf = float(det_conf)
        # Kirim deteksi low-conf (hingga 0.15) ke tracker agar guarded second-pass
        # tetap bisa mempertahankan orang yang setengah tertutup / terpotong / rebah.
        self.yolo_conf = min(self.det_conf, 0.15)
        self.det_model_name = det_path.name
        self.max_lost_seconds = float(max_lost_seconds)
        self.imgsz = int(imgsz) if imgsz is not None else (960 if self.half else 480)
        self.det_backend = "pytorch"
        self._det_predict_device = self.device
        self.detector = self._load_detector(YOLO, det_path)

        t_type = (tracker_type or "auto").lower()
        if t_type == "auto":
            t_type = "occluboost" if self.half else "bytetrack"
        if t_type not in ("occluboost", "botsort", "bytetrack"):
            raise ValueError(f"Tracker tidak dikenal: {tracker_type!r}. Pilih dari {VALID_TRACKERS}.")
        self.tracker_type = t_type

        self.reid_model = _resolve_reid_model(reid_model, is_gpu=self.half)

        self.gallery_ttl_seconds = max(0.0, float(gallery_ttl_seconds))
        self.gallery_sim_thresh = float(gallery_sim_thresh)
        self.enable_gallery = bool(enable_gallery) and self.gallery_ttl_seconds > 0.0

        self.fps = fps if fps and 0.5 <= fps <= 120 else 25.0
        self._last_ts: float | None = None
        self._shared_embedder: BoxMOTReIDEmbedder | None = None
        self._gallery_embed_fn = gallery_embed_fn

        self.tracker = self._build_tracker(self.fps)
        self.gallery: GlobalIDGallery | None = self._build_gallery() if self.enable_gallery else None

        self.tracker_name = self._format_tracker_name()
        print(f"[Tracker] {self.tracker_name}")

    def _load_detector(self, yolo_cls, det_path: Path):
        """Muat YOLO dengan akselerasi otomatis di CPU (ONNX Runtime dynamic prioritas utama;
        OpenVINO opsional via SATPAM_USE_OPENVINO=1)."""
        if det_path.suffix.lower() == ".onnx":
            self.det_backend = "onnx"
            return yolo_cls(str(det_path), task="detect")
        if self.half or det_path.suffix.lower() != ".pt":
            return yolo_cls(str(det_path))

        # 1) Prioritas utama CPU: ONNX Runtime dynamic (~1.7-1.8x lebih cepat, startup instan,
        #    dan mendukung letterbox persegi panjang untuk semua imgsz tanpa freeze kompilasi)
        if os.environ.get("SATPAM_DISABLE_ONNX", "0") != "1":
            try:
                import onnxruntime  # noqa: F401

                onnx_path = MODELS_DIR / f"{det_path.stem}.onnx"
                if not onnx_path.is_file():
                    pt_model = yolo_cls(str(det_path))
                    exported = Path(pt_model.export(
                        format="onnx", imgsz=self.imgsz, simplify=False, dynamic=True, opset=17,
                    ))
                    if exported.is_file() and exported != onnx_path:
                        exported.replace(onnx_path)
                if onnx_path.is_file():
                    self.det_backend = "onnx"
                    self.det_model_name = onnx_path.name
                    return yolo_cls(str(onnx_path), task="detect")
            except Exception:
                pass

        # 2) Opsional: OpenVINO (aktifkan dengan SATPAM_USE_OPENVINO=1)
        if os.environ.get("SATPAM_USE_OPENVINO", "0") == "1":
            try:
                import openvino as ov

                ov_dir = MODELS_DIR / f"{det_path.stem}_imgsz{self.imgsz}_openvino_model"
                if not ov_dir.exists():
                    pt_model = yolo_cls(str(det_path))
                    exported = Path(pt_model.export(format="openvino", imgsz=self.imgsz, quantize="fp16"))
                    if exported.exists() and exported != ov_dir:
                        if ov_dir.exists():
                            import shutil
                            shutil.rmtree(ov_dir, ignore_errors=True)
                        exported.rename(ov_dir)
                if ov_dir.exists():
                    avail = ov.Core().available_devices
                    if any(d.startswith("GPU") for d in avail):
                        self._det_predict_device = "xpu"
                        self.det_backend = "openvino-gpu"
                    else:
                        self._det_predict_device = "cpu"
                        self.det_backend = "openvino-cpu"
                    return yolo_cls(str(ov_dir), task="detect")
            except Exception:
                self._det_predict_device = self.device

        return yolo_cls(str(det_path))

    def _format_tracker_name(self) -> str:
        l1_map = {
            "bytetrack": "ByteTrack",
            "botsort": f"BoT-SORT + ReID {self.reid_model}",
            "occluboost": f"OccluBoost + ReID {self.reid_model}",
        }
        backend_tag = f" [{self.det_backend}]" if self.det_backend != "pytorch" else ""
        base = f"YOLO {self.det_model_name}{backend_tag} (imgsz={self.imgsz}) + {l1_map[self.tracker_type]}"
        if self.gallery is not None:
            mins = self.gallery_ttl_seconds / 60.0
            ttl_txt = f"{mins:.0f}m" if mins >= 1.0 and abs(mins - round(mins)) < 0.05 else f"{self.gallery_ttl_seconds:.0f}s"
            reid_tag = f" ({self.reid_model})" if self.tracker_type == "bytetrack" else ""
            base += f" + GlobalReID[{ttl_txt}]{reid_tag}"
        return base

    def _get_shared_embedder(self) -> BoxMOTReIDEmbedder:
        if self._shared_embedder is None:
            self._shared_embedder = BoxMOTReIDEmbedder(
                model=self.reid_model,
                device=str(self.device),
                precision="fp16" if self.half else "fp32",
            )
        return self._shared_embedder

    def _build_gallery(self) -> GlobalIDGallery:
        embed_fn = self._gallery_embed_fn
        if embed_fn is None:
            embedder = self._get_shared_embedder()
            embed_fn = embedder.encode_boxes
        return GlobalIDGallery(
            embed_fn=embed_fn,
            ttl_seconds=self.gallery_ttl_seconds,
            sim_threshold=self.gallery_sim_thresh,
            refresh_interval_s=1.5 if self.half else 2.0,
            min_quality_conf=max(0.32, self.det_conf),
        )

    def _build_tracker(self, fps: float):
        from boxmot import KalmanConfig

        max_lost = max(8, int(round(self.max_lost_seconds * fps)))
        kalman = KalmanConfig(variable_dt=True)

        if self.tracker_type == "bytetrack":
            from boxmot import ByteTrack, ByteTrackConfig

            return ByteTrack(
                config=ByteTrackConfig(
                    min_conf=max(0.10, self.yolo_conf),
                    track_thresh=max(self.det_conf, 0.35),
                    max_lost_frames=max_lost,
                    use_cmc=False,
                ),
                kalman=kalman,
                class_ids=(PERSON_CLASS,),
                class_names={PERSON_CLASS: "person"},
            )

        from boxmot import ReIDConfig

        # Coba bagikan satu instance AppearanceEncoder antara Layer 1 & Layer 2
        # supaya bobot Re-ID tidak dimuat dua kali ke RAM/VRAM.
        reid_arg = None
        if self.enable_gallery and self._gallery_embed_fn is None:
            enc = self._get_shared_embedder().get_encoder()
            if enc is not None:
                reid_arg = enc
        if reid_arg is None:
            reid_arg = ReIDConfig(
                model=self.reid_model,
                device=str(self.device),
                precision="fp16" if self.half else "fp32",
            )

        if self.tracker_type == "botsort":
            from boxmot import BotSort, BotSortConfig

            return BotSort(
                config=BotSortConfig(
                    det_thresh=max(0.10, self.yolo_conf),
                    track_low_thresh=max(0.10, self.yolo_conf),
                    track_high_thresh=max(self.det_conf, 0.40),
                    new_track_thresh=max(self.det_conf + 0.10, 0.45),
                    # Longgarkan proximity gate (dari 0.608 -> 0.85, yaitu IoU >= 0.15)
                    # agar Re-ID tetap bekerja saat orang terpotong / sedikit bergeser.
                    proximity_thresh=0.85,
                    appearance_thresh=0.40,
                    max_lost_frames=max_lost,
                    # CCTV statis: matikan GMC optical flow agar jauh lebih cepat
                    use_cmc=False,
                ),
                kalman=kalman,
                reid=reid_arg,
                class_ids=(PERSON_CLASS,),
                class_names={PERSON_CLASS: "person"},
            )

        # Default GPU: OccluBoost (AMS shrink-gate + ReID recovery pass + confirmation)
        from boxmot import OccluBoost, OccluBoostConfig

        return OccluBoost(
            config=OccluBoostConfig(
                det_thresh=max(self.det_conf, 0.35),
                track_low_thresh=max(0.10, self.yolo_conf),
                new_track_thresh=max(self.det_conf + 0.10, 0.45),
                instant_confirm_thresh=max(self.det_conf + 0.25, 0.60),
                confirm_hits=2,
                max_age=max_lost,
                recovery_max_age=max_lost,
                # Longgarkan IoU gate recovery agar orang yang keluar dari balik tiang/pagar
                # tetap bisa disambung ulang oleh appearance Re-ID.
                recovery_iou_thresh=0.05,
                recovery_appearance_thresh=0.65,
                use_cmc=False,
            ),
            kalman=kalman,
            reid=reid_arg,
            class_ids=(PERSON_CLASS,),
            class_names={PERSON_CLASS: "person"},
        )

    def configure_stream(self, fps: float) -> None:
        """Reset state tracker + galeri dan sesuaikan max_lost_frames untuk stream baru."""
        eff_fps = fps if fps and 0.5 <= fps <= 120 else 25.0
        self._last_ts = None
        if abs(eff_fps - self.fps) > 1.0:
            self.fps = eff_fps
            self.tracker = self._build_tracker(self.fps)
        else:
            self.tracker.reset()
        if self.gallery is not None:
            self.gallery.reset()

    def _next_timestamp(self, timestamp_s: float | None) -> float:
        if timestamp_s is not None:
            ts = float(timestamp_s)
            if self._last_ts is not None and ts <= self._last_ts:
                ts = self._last_ts + 1e-4
        elif self._last_ts is None:
            ts = 0.0
        else:
            ts = self._last_ts + 1.0 / max(self.fps, 1.0)
        self._last_ts = ts
        return ts

    @property
    def last_remaps(self) -> dict[int, int]:
        """Peta {old_tentative_gid: merged_global_id} dari update terakhir."""
        return self.gallery.last_remaps if self.gallery is not None else {}

    def gallery_stats(self) -> dict[str, int | float]:
        if self.gallery is None:
            return {"gallery_size": 0, "reid_merges": 0, "embed_calls": 0, "embed_crops": 0, "ttl_seconds": 0.0}
        return self.gallery.stats()

    def update(self, frame_bgr: np.ndarray, timestamp_s: float | None = None) -> np.ndarray:
        """Satu frame -> array track (M, 8) dengan Global ID stabil."""
        ts = self._next_timestamp(timestamp_s)
        predict_kwargs = dict(
            classes=[PERSON_CLASS],
            conf=self.yolo_conf,
            imgsz=self.imgsz,
            device=self._det_predict_device,
            verbose=False,
        )
        if self.half and self.det_backend == "pytorch":
            predict_kwargs["half"] = True
        res = self.detector.predict(frame_bgr, **predict_kwargs)[0]
        b = res.boxes
        if b is None or len(b) == 0:
            dets = np.empty((0, 6), dtype=np.float32)
        else:
            dets = np.column_stack([
                b.xyxy.cpu().numpy(),
                b.conf.cpu().numpy(),
                b.cls.cpu().numpy(),
            ]).astype(np.float32)
        tracks = self.tracker.update(dets, frame_bgr, timestamp_s=ts)
        if tracks is None or len(tracks) == 0:
            if self.gallery is not None:
                self.gallery.remap(np.empty((0, 8), dtype=np.float32), frame_bgr, ts)
            return np.empty((0, 8), dtype=np.float32)
        if self.gallery is not None:
            tracks = self.gallery.remap(tracks, frame_bgr, ts)
        return tracks

    def reset(self) -> None:
        self._last_ts = None
        self.tracker.reset()
        if self.gallery is not None:
            self.gallery.reset()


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
