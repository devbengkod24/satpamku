"""Mesin inferensi VadCLIP (UCF-Crime) untuk video mentah.

Repo asli hanya bisa menguji fitur CLIP yang sudah diekstrak (.npy). File ini
menambahkan langkah yang hilang:

    frame video --(crop tengah 224x224)--> CLIP ViT-B/16 --> fitur 512-d
    deret fitur --> CLIPVAD --> skor anomali + probabilitas jenis kejahatan

Satuan waktu model adalah "snippet" = 16 frame pada 30 fps (~0,53 detik),
sama seperti saat model dilatih di UCF-Crime.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

import ucf_option
from clip.clip import _transform
from model import CLIPVAD

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "model_ucf.pth"

# Urutan label harus sama persis dengan saat training (ucf_train.py).
LABELS = [
    "Normal", "Abuse", "Arrest", "Arson", "Assault", "Burglary", "Explosion",
    "Fighting", "RoadAccidents", "Robbery", "Shooting", "Shoplifting",
    "Stealing", "Vandalism",
]
LABELS_ID = {
    "Normal": "Normal",
    "Abuse": "Penganiayaan",
    "Arrest": "Penangkapan",
    "Arson": "Pembakaran",
    "Assault": "Penyerangan",
    "Burglary": "Pembobolan rumah",
    "Explosion": "Ledakan",
    "Fighting": "Perkelahian",
    "RoadAccidents": "Kecelakaan",
    "Robbery": "Perampokan",
    "Shooting": "Penembakan",
    "Shoplifting": "Pencurian toko",
    "Stealing": "Pencurian",
    "Vandalism": "Vandalisme",
}

SNIPPET_FRAMES = 16   # 1 fitur mewakili 16 frame
TRAIN_FPS = 30.0      # fps video UCF-Crime
SNIPPET_SECONDS = SNIPPET_FRAMES / TRAIN_FPS


def snippet_stride(fps: float) -> int:
    """Berapa frame per snippet untuk video dengan fps tertentu."""
    if not fps or fps <= 1 or fps > 240:
        fps = TRAIN_FPS
    return max(1, int(round(fps * SNIPPET_SECONDS)))


def _center_crop(frame_bgr: np.ndarray) -> Image.Image:
    """Crop tengah yang sama dengan crop.py (type 0) saat ekstraksi fitur."""
    img = cv2.resize(frame_bgr, dsize=(340, 256))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img[16:240, 58:282, :]
    return Image.fromarray(img)


class VadEngine:
    def __init__(self, model_path=DEFAULT_MODEL_PATH, device="cuda:0"):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model tidak ditemukan: {model_path}. Unduh 'Model UCF-Crime' "
                "dari README VadCLIP dan taruh di folder VadCLIP."
            )
        self.device = torch.device(device)
        args = ucf_option.parser.parse_args([])
        self.visual_length = args.visual_length  # 256 snippet per potongan

        self.model = CLIPVAD(
            args.classes_num, args.embed_dim, args.visual_length,
            args.visual_width, args.visual_head, args.visual_layers,
            args.attn_window, args.prompt_prefix, args.prompt_postfix,
            self.device,
        )
        state = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.preprocess = _transform(224)
        print(f"[VadCLIP] Model dimuat dari {model_path}")

    # ------------------------------------------------------------------ fitur
    @torch.no_grad()
    def encode_frames(self, frames_bgr) -> torch.Tensor:
        """List frame BGR (OpenCV) -> tensor fitur CLIP (N, 512) di GPU."""
        batch = torch.stack([self.preprocess(_center_crop(f)) for f in frames_bgr])
        feats = self.model.clipmodel.encode_image(batch.to(self.device))
        return feats.float()

    @torch.no_grad()
    def encode_crops(self, crops_bgr) -> torch.Tensor:
        """Crop orang (persegi, BGR) -> fitur CLIP (N, 512), tanpa crop tengah lagi."""
        if len(crops_bgr) == 0:
            return torch.empty(0, 512, device=self.device)
        batch = torch.stack([
            self.preprocess(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
            for c in crops_bgr
        ])
        return self.model.clipmodel.encode_image(batch.to(self.device)).float()

    # ------------------------------------------------------------------ skor
    @torch.no_grad()
    def score(self, feats: torch.Tensor):
        """Deret fitur (T, 512) -> (skor_anomali (T,), prob_kelas (T, 14)).

        Mengikuti ucf_test.py: deret dipotong per 256 snippet, potongan
        terakhir di-padding nol. Skor anomali = sigmoid(logits1), yaitu
        cabang yang menghasilkan AUC 88% di paper.
        """
        T = feats.shape[0]
        L = self.visual_length
        n_chunks = (T + L - 1) // L
        padded = torch.zeros(n_chunks * L, feats.shape[1], device=self.device)
        padded[:T] = feats
        visual = padded.view(n_chunks, L, -1)
        lengths = torch.full((n_chunks,), L, dtype=torch.int)
        lengths[-1] = T - (n_chunks - 1) * L

        _, logits1, logits2 = self.model(visual, None, LABELS, lengths)
        logits1 = logits1.reshape(-1)[:T]
        logits2 = logits2.reshape(-1, logits2.shape[-1])[:T]
        anomaly = torch.sigmoid(logits1).cpu().numpy()
        class_probs = logits2.softmax(dim=-1).cpu().numpy()
        return anomaly, class_probs


def top_crime(class_probs: np.ndarray):
    """Jenis kejahatan teratas (tanpa 'Normal') dari prob kelas (14,) atau (N, 14)."""
    p = class_probs if class_probs.ndim == 1 else class_probs.mean(axis=0)
    crime = p[1:]
    idx = int(np.argmax(crime)) + 1
    share = float(p[idx] / max(crime.sum(), 1e-8))  # porsi di antara kelas kejahatan
    return LABELS[idx], share


def analyze_video(engine: VadEngine, video_path, batch_size=64, progress=None):
    """Analisis seluruh video file. Mengembalikan dict berisi timeline skor."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Tidak bisa membuka video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or TRAIN_FPS
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    stride = snippet_stride(fps)

    feats, frame_idx, batch = [], 0, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % stride == 0:
            batch.append(frame)
            if len(batch) == batch_size:
                feats.append(engine.encode_frames(batch))
                batch = []
                if progress and total:
                    progress(min(frame_idx / total, 1.0))
        frame_idx += 1
    if batch:
        feats.append(engine.encode_frames(batch))
    cap.release()

    sample_frames = [i for i in range(0, frame_idx, stride)]
    if not feats:
        raise RuntimeError("Video kosong atau tidak terbaca.")
    feats = torch.cat(feats, dim=0)
    anomaly, class_probs = engine.score(feats)
    return {
        "fps": fps,
        "stride": stride,
        "n_frames": frame_idx,
        "snippet_frames": np.array(sample_frames[: len(anomaly)]),
        "times": np.array(sample_frames[: len(anomaly)]) / fps,
        "anomaly": anomaly,
        "class_probs": class_probs,
    }


def find_events(anomaly, threshold=0.5, min_snippets=2, max_gap=2):
    """Gabungkan snippet berurutan di atas threshold menjadi event (start, end inklusif)."""
    above = np.where(anomaly >= threshold)[0]
    events = []
    for i in above:
        if events and i - events[-1][1] <= max_gap + 1:
            events[-1][1] = i
        else:
            events.append([i, i])
    return [(s, e) for s, e in events if e - s + 1 >= min_snippets]
