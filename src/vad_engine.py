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
CRIME_LABELS = LABELS[1:]
DEFAULT_ACTIVE_CLASSES = ["Fighting", "RoadAccidents", "Arson", "Burglary"]

# 4 kategori utama untuk CCTV satpam (menggabungkan kelas UCF-Crime yang mirip
# secara visual agar recall tetap tinggi sambil mengabaikan kelas non-relevan).
# Catatan: Robbery dikeluarkan dari Pembobolan karena di UCF-Crime sangat bias
# terhadap visual meja/mesin kasir toko, sehingga sering menutupi Perkelahian.
CLASS_GROUPS = {
    "Fighting": ("Fighting", "Assault", "Abuse"),
    "RoadAccidents": ("RoadAccidents",),
    "Arson": ("Arson", "Explosion"),
    "Burglary": ("Burglary", "Stealing"),
}
GROUP_LABELS_ID = {
    "Fighting": "Perkelahian",
    "RoadAccidents": "Kecelakaan",
    "Arson": "Pembakaran",
    "Burglary": "Pembobolan",
}
DEFAULT_ACTIVE_GROUPS = list(CLASS_GROUPS.keys())

BEHAVIOR_CLASSES = ("Running", "Loitering", "Crowded")
BEHAVIOR_LABELS_ID = {
    "Running": "Berlari Cepat",
    "Loitering": "Berlama-lama",
    "Crowded": "Kerumunan",
}


def label_id(name: str) -> str:
    """Nama tampilan bahasa Indonesia untuk nama grup, perilaku, maupun kelas mentah."""
    if not name:
        return "-"
    if name in GROUP_LABELS_ID:
        return GROUP_LABELS_ID[name]
    if name in BEHAVIOR_LABELS_ID:
        return BEHAVIOR_LABELS_ID[name]
    if name == "FenceIntrusion":
        return "Masuk Pagar"
    return LABELS_ID.get(name, name)

SNIPPET_FRAMES = 16   # 1 fitur mewakili 16 frame
TRAIN_FPS = 30.0      # fps video UCF-Crime
SNIPPET_SECONDS = SNIPPET_FRAMES / TRAIN_FPS


def snippet_stride(fps: float) -> int:
    """Berapa frame per snippet untuk video dengan fps tertentu."""
    if not fps or fps <= 1 or fps > 240:
        fps = TRAIN_FPS
    return max(1, int(round(fps * SNIPPET_SECONDS)))


def _prepare_full_frame(frame_bgr: np.ndarray) -> Image.Image:
    """Ubah seluruh frame menjadi 224x224 TANPA memotong sisi kiri/kanan/pojok.

    Berbeda dengan center-crop (340x256 -> 224x224) yang membuang ~17% tepi kiri
    dan kanan, resize penuh memastikan kejadian di pojok CCTV (mis. pemukulan di
    pojok ruangan atau orang memanjat di tepi pagar) tetap terlihat oleh CLIP.
    """
    img = cv2.resize(frame_bgr, dsize=(224, 224), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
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
        self._ov_visual = None
        self._ov_device = None
        self.visual_backend = "cuda" if self.device.type == "cuda" else "cpu-pytorch"
        if self.device.type == "cpu":
            self._maybe_init_openvino_visual()
        print(f"[VadCLIP] Model dimuat dari {model_path} ({self.visual_backend})")

    def _maybe_init_openvino_visual(self):
        """Gunakan OpenVINO (Intel Arc iGPU FP16 jika tersedia) untuk CLIP visual encoder."""
        import os

        if os.environ.get("SATPAM_DISABLE_OPENVINO", "0") == "1":
            return
        try:
            import openvino as ov
        except Exception:
            return
        try:
            core = ov.Core()
            avail = core.available_devices
            ov_dev = "GPU" if any(d.startswith("GPU") for d in avail) else "CPU"
            ov_dir = REPO_ROOT / "models" / "clip_vitb16_ov"
            xml_path = ov_dir / "model.xml"
            if not xml_path.is_file():
                ov_dir.mkdir(parents=True, exist_ok=True)
                dummy = torch.randn(1, 3, 224, 224)
                vis = self.model.clipmodel.visual.eval().float()
                ov_model = ov.convert_model(vis, example_input=dummy, input=[[-1, 3, 224, 224]])
                ov.save_model(ov_model, str(xml_path))
            config = {"INFERENCE_PRECISION_HINT": "f16"} if ov_dev == "GPU" else {}
            self._ov_visual = core.compile_model(str(xml_path), ov_dev, config)
            self._ov_device = ov_dev
            self.visual_backend = f"openvino-{ov_dev.lower()}"
        except Exception as exc:
            self._ov_visual = None
            print(f"[VadCLIP] OpenVINO visual tidak aktif ({exc}), lanjut pakai PyTorch CPU.")

    def _encode_batch_tensor(self, batch: torch.Tensor) -> torch.Tensor:
        if self._ov_visual is not None:
            res = self._ov_visual([batch.numpy().astype(np.float32, copy=False)])
            out = next(iter(res.values()))
            return torch.from_numpy(np.asarray(out, dtype=np.float32)).to(self.device)
        return self.model.clipmodel.encode_image(batch.to(self.device)).float()

    # ------------------------------------------------------------------ fitur
    @torch.no_grad()
    def encode_frames(self, frames_bgr) -> torch.Tensor:
        """List frame BGR (OpenCV) -> tensor fitur CLIP (N, 512) dari frame utuh."""
        batch = torch.stack([self.preprocess(_prepare_full_frame(f)) for f in frames_bgr])
        return self._encode_batch_tensor(batch)

    @torch.no_grad()
    def encode_crops(self, crops_bgr) -> torch.Tensor:
        """Crop orang (persegi, BGR) -> fitur CLIP (N, 512), tanpa crop tengah lagi."""
        if len(crops_bgr) == 0:
            return torch.empty(0, 512, device=self.device)
        batch = torch.stack([
            self.preprocess(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
            for c in crops_bgr
        ])
        return self._encode_batch_tensor(batch)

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


def normalize_active_classes(classes) -> list[str]:
    """Normalisasi daftar kelas aktif menjadi urutan kanonis dari CRIME_LABELS.

    Menerima list/tuple/set nama kelas Inggris (mis. 'Fighting'), nama Indonesia
    (mis. 'Perkelahian'), string koma ('Fighting,Arson'), atau 'all'.
    """
    if classes is None:
        return list(DEFAULT_ACTIVE_CLASSES)
    if isinstance(classes, str):
        s = classes.strip()
        if not s or s.lower() == "all":
            return list(CRIME_LABELS)
        raw = [part.strip() for part in s.split(",") if part.strip()]
    else:
        raw = [str(c).strip() for c in classes if str(c).strip()]
        if any(c.lower() == "all" for c in raw):
            return list(CRIME_LABELS)

    by_lower = {k.lower(): k for k in CRIME_LABELS}
    for k, v in LABELS_ID.items():
        if k != "Normal":
            by_lower[v.lower()] = k
            by_lower[f"{v} ({k})".lower()] = k

    picked = set()
    for item in raw:
        key = by_lower.get(item.lower())
        if key is None and "(" in item and item.endswith(")"):
            inner = item.rsplit("(", 1)[-1][:-1].strip().lower()
            key = by_lower.get(inner)
        if key is not None:
            picked.add(key)
    return [k for k in CRIME_LABELS if k in picked] or list(DEFAULT_ACTIVE_CLASSES)


def top_crime(class_probs: np.ndarray, active_classes=None):
    """Jenis kejahatan teratas (tanpa 'Normal') dari prob kelas (14,) atau (N, 14).

    Bila `active_classes` diberikan, pemilihan dibatasi pada subset kelas tersebut.
    """
    p = class_probs if class_probs.ndim == 1 else class_probs.mean(axis=0)
    if active_classes is not None:
        active = normalize_active_classes(active_classes)
        idxs = [LABELS.index(k) for k in active]
        sub = p[idxs]
        best_pos = int(np.argmax(sub))
        idx = idxs[best_pos]
        share = float(p[idx] / max(sub.sum(), 1e-8))
        return LABELS[idx], share
    crime = p[1:]
    idx = int(np.argmax(crime)) + 1
    share = float(p[idx] / max(crime.sum(), 1e-8))  # porsi di antara kelas kejahatan
    return LABELS[idx], share


def filter_scene_prediction(raw_score: float, class_probs: np.ndarray, active_classes=None):
    """Filter skor adegan (logits1) berdasarkan kelas kejahatan aktif (logits2).

    Model tetap menjalankan softmax pada seluruh 14 label agar kelas non-target
    tidak meluber ke kelas aktif. Jika kelas dominan berada di daftar aktif
    (atau total porsi kelas aktif >= 50%), skor dipertahankan penuh; jika tidak,
    skor diredam secara proporsional agar event non-target tidak terpicu.
    """
    active = normalize_active_classes(active_classes) if active_classes is not None else list(CRIME_LABELS)
    p = class_probs if class_probs.ndim == 1 else class_probs.mean(axis=0)

    if len(active) == len(CRIME_LABELS):
        crime, share = top_crime(p)
        return float(raw_score), crime, share

    top_all, _ = top_crime(p)
    top_act, act_share = top_crime(p, active_classes=active)

    crime_sum = float(p[1:].sum())
    act_idxs = [LABELS.index(k) for k in active]
    act_sum = float(p[act_idxs].sum())
    active_ratio = act_sum / max(crime_sum, 1e-8)

    if top_all in active or active_ratio >= 0.5:
        eff_score = float(raw_score)
    else:
        eff_score = float(raw_score * active_ratio)
    return eff_score, top_act, act_share


def normalize_active_groups(groups) -> list[str]:
    """Normalisasi daftar kategori grup aktif menjadi urutan kanonis dari CLASS_GROUPS."""
    if groups is None:
        return list(DEFAULT_ACTIVE_GROUPS)
    if isinstance(groups, str):
        s = groups.strip()
        if not s or s.lower() == "all":
            return list(DEFAULT_ACTIVE_GROUPS)
        raw = [part.strip() for part in s.split(",") if part.strip()]
    else:
        raw = [str(g).strip() for g in groups if str(g).strip()]
        if any(g.lower() == "all" for g in raw):
            return list(DEFAULT_ACTIVE_GROUPS)

    by_lower = {}
    for gkey, members in CLASS_GROUPS.items():
        gname = GROUP_LABELS_ID[gkey]
        by_lower[gkey.lower()] = gkey
        by_lower[gname.lower()] = gkey
        by_lower[f"{gname} ({gkey})".lower()] = gkey
        for m in members:
            by_lower[m.lower()] = gkey
            by_lower[LABELS_ID[m].lower()] = gkey

    picked = set()
    for item in raw:
        key = by_lower.get(item.lower())
        if key is None and "(" in item and item.endswith(")"):
            inner = item.rsplit("(", 1)[-1][:-1].strip().lower()
            key = by_lower.get(inner)
            if key is None:
                prefix = item.split("(", 1)[0].strip().lower()
                key = by_lower.get(prefix)
        if key is not None:
            picked.add(key)
    return [k for k in DEFAULT_ACTIVE_GROUPS if k in picked] or list(DEFAULT_ACTIVE_GROUPS)


def group_probabilities(class_probs: np.ndarray) -> dict[str, float]:
    """Agregasi probabilitas 14 kelas UCF-Crime menjadi 4 kategori grup."""
    p = class_probs if class_probs.ndim == 1 else class_probs.mean(axis=0)
    out = {}
    for gkey, members in CLASS_GROUPS.items():
        idxs = [LABELS.index(m) for m in members]
        out[gkey] = float(p[idxs].sum())
    return out


def top_group(class_probs: np.ndarray, active_groups=None) -> tuple[str, float, str]:
    """Kategori grup teratas dari prob kelas (14,) atau (N, 14).

    Mengembalikan (group_key, group_share, raw_member_class).
    """
    p = class_probs if class_probs.ndim == 1 else class_probs.mean(axis=0)
    active = normalize_active_groups(active_groups)
    gprobs = group_probabilities(p)
    best_grp = max(active, key=lambda g: gprobs[g])
    total_active = sum(gprobs[g] for g in active)
    share = float(gprobs[best_grp] / max(total_active, 1e-8))
    members = CLASS_GROUPS[best_grp]
    best_raw = max(members, key=lambda m: float(p[LABELS.index(m)]))
    return best_grp, share, best_raw


def filter_grouped_prediction(raw_score: float, class_probs: np.ndarray, active_groups=None):
    """Filter skor adegan (logits1) berdasarkan 4 kategori grup aktif (logits2).

    Mengembalikan (effective_score, group_key, group_share, raw_member_class).
    """
    p = class_probs if class_probs.ndim == 1 else class_probs.mean(axis=0)
    active = normalize_active_groups(active_groups)
    active_raw = {m for g in active for m in CLASS_GROUPS[g]}

    top_all_raw, _ = top_crime(p)
    best_grp, grp_share, best_raw = top_group(p, active_groups=active)

    crime_sum = float(p[1:].sum())
    act_idxs = [LABELS.index(m) for m in active_raw]
    act_sum = float(p[act_idxs].sum())
    active_ratio = act_sum / max(crime_sum, 1e-8)

    if top_all_raw in active_raw or active_ratio >= 0.40:
        eff_score = float(raw_score)
    else:
        eff_score = float(raw_score * min(1.0, active_ratio / 0.40))
    return eff_score, best_grp, grp_share, best_raw


def analyze_video(engine: VadEngine, video_path, batch_size=16, snippet_step=1, progress=None):
    """Analisis seluruh video file secara cepat (cap.grab + batched CLIP + 1x score).

    `snippet_step=2` menyampel tiap 2 snippet (~1,07 dtk) lalu menggandakan fitur
    agar tempo tetap sesuai 0,53 dtk/snippet saat masuk ke CLIPVAD (~2x lebih cepat).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Tidak bisa membuka video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or TRAIN_FPS
    if not fps or fps <= 1 or fps > 240:
        fps = TRAIN_FPS
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
    stride = snippet_stride(fps)
    step = max(1, int(snippet_step))
    eff_stride = stride * step

    feats, frame_idx, batch = [], 0, []
    est_encoded = max(1, (total + eff_stride - 1) // eff_stride) if total else 0
    done_encoded = 0

    while True:
        if frame_idx % eff_stride == 0:
            ok, frame = cap.read()
            if not ok:
                break
            batch.append(frame)
            if len(batch) >= batch_size:
                feats.append(engine.encode_frames(batch))
                done_encoded += len(batch)
                batch = []
                if progress:
                    frac = min(done_encoded / est_encoded, 0.98) if est_encoded else 0.5
                    progress(frac, done_encoded, est_encoded)
        else:
            if not cap.grab():
                break
        frame_idx += 1
    if batch:
        feats.append(engine.encode_frames(batch))
        done_encoded += len(batch)
        if progress:
            progress(0.99, done_encoded, max(est_encoded, done_encoded))
    cap.release()

    sample_frames = [i for i in range(0, frame_idx, stride)]
    if not feats:
        raise RuntimeError("Video kosong atau tidak terbaca.")
    feats_t = torch.cat(feats, dim=0)
    if step > 1:
        feats_t = feats_t.repeat_interleave(step, dim=0)[: len(sample_frames)]
    anomaly, class_probs = engine.score(feats_t)
    if progress:
        progress(1.0, done_encoded, max(est_encoded, done_encoded))
    return {
        "fps": fps,
        "width": width,
        "height": height,
        "stride": stride,
        "snippet_step": step,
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
