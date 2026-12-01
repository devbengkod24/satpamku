"""Layer 2 Global Re-ID Gallery: mempertahankan ID orang saat keluar-masuk kamera
atau terpotong parah hingga TTL (default 10 menit / 600 detik).

Bekerja di atas Layer 1 tracker (BoxMOT OccluBoost / BoT-SORT / ByteTrack) dan
dirancang agar tetap ringan di CPU maupun GPU:
- Ekstraksi embedding HANYA dijalankan secara selektif (saat track baru lahir /
  masuk utuh ke frame, dan refresh berkala tiap ~1.5-2.0 detik per orang) —
  BUKAN setiap frame.
- Quality Gate mencegah crop terpotong di tepi frame atau tumpang tindih parah
  mencemari bank fitur (prototype bank).
- Multi-Prototype Bank (hingga 8 sudut pandang per orang) + margin check anti
  salah sambung + Hungarian 1-to-1 + deteksi mode malam IR/grayscale.
- Mendukung backend Re-ID PyTorch maupun ONNX Runtime via BoxMOT ReID factory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def _l2_normalize(vec: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= 1e-8:
        return None
    return arr / norm


def _box_iou_matrix(boxes: np.ndarray) -> np.ndarray:
    """Pairwise IoU matrix (N, N) untuk kotak xyxy."""
    n = len(boxes)
    if n <= 1:
        return np.zeros((n, n), dtype=np.float32)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    xx1 = np.maximum(x1[:, None], x1[None, :])
    yy1 = np.maximum(y1[:, None], y1[None, :])
    xx2 = np.minimum(x2[:, None], x2[None, :])
    yy2 = np.minimum(y2[:, None], y2[None, :])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    union = areas[:, None] + areas[None, :] - inter
    iou = np.where(union > 1e-6, inter / union, 0.0).astype(np.float32)
    np.fill_diagonal(iou, 0.0)
    return iou


def is_grayscale_frame(frame_bgr: np.ndarray) -> bool:
    """Deteksi cepat frame CCTV malam (IR / hitam-putih)."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
        return True
    sample = frame_bgr[::8, ::8]
    if sample.size == 0:
        return False
    b = sample[:, :, 0].astype(np.int16)
    g = sample[:, :, 1].astype(np.int16)
    r = sample[:, :, 2].astype(np.int16)
    diff = np.maximum(np.abs(b - g), np.abs(g - r))
    return float(np.mean(diff)) < 4.5


class BoxMOTReIDEmbedder:
    """Pembungkus lazy AppearanceEncoder BoxMOT yang bisa dibagikan antara
    Layer 1 tracker dan Layer 2 GlobalIDGallery (tanpa memuat model 2 kali).

    Mendukung nama profil BoxMOT (mis. ``osnet_x0_25_msmt17``,
    ``osnet_ain_x1_0_msmt17``, ``lmbn_n_duke``) maupun file bobot lokal
    ``.pt`` / ``.onnx`` (ONNX Runtime otomatis dipakai BoxMOT untuk ``.onnx``).
    """

    def __init__(
        self,
        model: str = "osnet_x0_25_msmt17",
        device: str = "cpu",
        precision: str = "fp32",
        allow_download: bool = True,
        encoder=None,
    ):
        self.model = str(model)
        self.device = str(device)
        self.precision = precision
        self.allow_download = bool(allow_download)
        self._encoder = encoder
        self._failed = False
        self._error: str | None = None
        self._call_seq = 0

    @property
    def available(self) -> bool:
        return not self._failed

    @property
    def error(self) -> str | None:
        return self._error

    def get_encoder(self):
        """Muat encoder secara lazy; kembalikan None jika gagal (mis. offline)."""
        if self._encoder is not None:
            return self._encoder
        if self._failed:
            return None
        try:
            from boxmot.reid.factory import create_reid_encoder
            from boxmot.reid.specs import ReIDConfig

            cfg = ReIDConfig(
                model=self.model,
                device=self.device,
                precision=self.precision,
                allow_download=self.allow_download,
            )
            self._encoder = create_reid_encoder(cfg)
            return self._encoder
        except Exception as exc:
            self._failed = True
            self._error = str(exc)
            print(
                f"[ReID Gallery] Peringatan: gagal memuat encoder '{self.model}' "
                f"di {self.device} ({exc}). Layer 2 re-entry dinonaktifkan sementara."
            )
            return None

    def encode_boxes(self, frame_bgr: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray | None:
        """Ekstrak embedding L2-normalized shape (N, D) untuk daftar kotak xyxy."""
        boxes = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        if len(boxes) == 0:
            return np.empty((0, 0), dtype=np.float32)
        enc = self.get_encoder()
        if enc is None:
            return None

        import torch
        from boxmot.structures import Boxes, Detections, Frame

        h, w = frame_bgr.shape[:2]
        clipped = boxes.copy()
        clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0.0, float(max(w - 1, 1)))
        clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0.0, float(max(h - 1, 1)))
        # Pastikan x2 > x1 dan y2 > y1 agar validasi Boxes BoxMOT tidak gagal
        clipped[:, 2] = np.maximum(clipped[:, 2], clipped[:, 0] + 1.0)
        clipped[:, 3] = np.maximum(clipped[:, 3], clipped[:, 1] + 1.0)

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img_t = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        self._call_seq += 1
        sid = f"gallery:{self._call_seq}"
        frame_obj = Frame(image=img_t, sample_id=sid)
        n = len(clipped)
        det_obj = Detections(
            geometry=Boxes(torch.from_numpy(np.ascontiguousarray(clipped))),
            scores=torch.ones(n, dtype=torch.float32),
            class_ids=torch.zeros(n, dtype=torch.int64),
            sample_id=sid,
        )
        embs_list = enc.encode([frame_obj], [det_obj])
        if not embs_list:
            return None
        embs = embs_list[0].detach().cpu().numpy().astype(np.float32, copy=False)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        return embs / norms


@dataclass
class GalleryEntry:
    """Profil penampilan persisten untuk satu global_id."""

    global_id: int
    first_seen_s: float
    last_seen_s: float
    prototypes: list[np.ndarray] = field(default_factory=list)
    last_refresh_s: float = -1e9
    obs_count: int = 0
    is_tentative: bool = False

    def add_prototype(self, emb: np.ndarray, max_prototypes: int = 8, ema_alpha: float = 0.7) -> None:
        vec = _l2_normalize(emb)
        if vec is None:
            return
        self.obs_count += 1
        if not self.prototypes:
            self.prototypes.append(vec)
            return
        sims = np.array([float(np.dot(p, vec)) for p in self.prototypes], dtype=np.float32)
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        if len(self.prototypes) < max_prototypes and best_sim < 0.94:
            self.prototypes.append(vec)
            return
        blended = _l2_normalize(ema_alpha * self.prototypes[best_idx] + (1.0 - ema_alpha) * vec)
        if blended is not None:
            self.prototypes[best_idx] = blended

    def similarity(self, query: np.ndarray) -> float:
        if not self.prototypes:
            return -1.0
        sims = np.array([float(np.dot(p, query)) for p in self.prototypes], dtype=np.float32)
        if len(sims) == 1:
            return float(sims[0])
        top2 = np.sort(sims)[-2:]
        return float(0.65 * top2[-1] + 0.35 * float(np.mean(top2)))


@dataclass
class _LocalTrackMeta:
    local_id: int
    global_id: int
    born_s: float
    last_seen_s: float
    last_match_try_s: float = -1e9
    resolved: bool = False
    matched_existing: bool = False
    attempts: int = 0


class GlobalIDGallery:
    """Manajer Global ID berbasis memori penampilan (Layer 2).

    Menyambungkan kembali ``local_track_id`` baru dari tracker Layer 1 ke
    ``global_id`` lama ketika orang keluar dari kamera lalu masuk lagi, atau
    ketika track sempat terputus akibat oklusi berat — hingga ``ttl_seconds``
    (default 600 detik / 10 menit).
    """

    def __init__(
        self,
        embed_fn: Callable[[np.ndarray, np.ndarray], np.ndarray | None] | None = None,
        *,
        ttl_seconds: float = 600.0,
        sim_threshold: float = 0.68,
        long_gap_bonus: float = 0.05,
        ir_night_bonus: float = 0.04,
        min_margin: float = 0.04,
        max_prototypes: int = 8,
        refresh_interval_s: float = 1.5,
        reattach_window_s: float = 2.0,
        reattach_retry_interval_s: float = 0.4,
        max_reattach_attempts: int = 4,
        min_quality_conf: float = 0.35,
        min_box_h_px: float = 36.0,
        min_box_height_ratio: float = 0.045,
        max_overlap_iou: float = 0.35,
        border_margin_ratio: float = 0.015,
        max_entries: int = 200,
    ):
        self.embed_fn = embed_fn
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.sim_threshold = float(sim_threshold)
        self.long_gap_bonus = max(0.0, float(long_gap_bonus))
        self.ir_night_bonus = max(0.0, float(ir_night_bonus))
        self.min_margin = max(0.0, float(min_margin))
        self.max_prototypes = max(1, int(max_prototypes))
        self.refresh_interval_s = max(0.1, float(refresh_interval_s))
        self.reattach_window_s = max(0.0, float(reattach_window_s))
        self.reattach_retry_interval_s = max(0.05, float(reattach_retry_interval_s))
        self.max_reattach_attempts = max(1, int(max_reattach_attempts))
        self.min_quality_conf = float(min_quality_conf)
        self.min_box_h_px = float(min_box_h_px)
        self.min_box_height_ratio = float(min_box_height_ratio)
        self.max_overlap_iou = float(max_overlap_iou)
        self.border_margin_ratio = float(border_margin_ratio)
        self.max_entries = max(10, int(max_entries))

        self._entries: dict[int, GalleryEntry] = {}
        self._local_to_global: dict[int, int] = {}
        self._local_meta: dict[int, _LocalTrackMeta] = {}
        self._next_global_id = 1

        # Peta {old_tentative_gid: merged_global_id} pada frame terakhir
        # supaya downstream (ZoneGuard, SatpamPipeline) bisa menyatukan riwayat.
        self.last_remaps: dict[int, int] = {}
        self.reid_merges = 0
        self.embed_calls = 0
        self.embed_crops = 0

    def reset(self) -> None:
        self._entries.clear()
        self._local_to_global.clear()
        self._local_meta.clear()
        self._next_global_id = 1
        self.last_remaps.clear()
        self.reid_merges = 0
        self.embed_calls = 0
        self.embed_crops = 0

    def stats(self) -> dict[str, int | float]:
        return {
            "gallery_size": len(self._entries),
            "reid_merges": self.reid_merges,
            "embed_calls": self.embed_calls,
            "embed_crops": self.embed_crops,
            "ttl_seconds": self.ttl_seconds,
        }

    def _alloc_global_id(self) -> int:
        gid = self._next_global_id
        self._next_global_id += 1
        return gid

    def _prune(self, time_s: float) -> None:
        if self.ttl_seconds <= 0:
            self._entries.clear()
            return
        expired = [
            gid for gid, entry in self._entries.items()
            if (time_s - entry.last_seen_s) > self.ttl_seconds
        ]
        for gid in expired:
            self._entries.pop(gid, None)

        # Bersihkan meta local_id yang sudah lama tidak terlihat
        local_cutoff = min(max(self.ttl_seconds, 60.0), 120.0)
        stale_locals = [
            lid for lid, meta in self._local_meta.items()
            if (time_s - meta.last_seen_s) > local_cutoff
        ]
        for lid in stale_locals:
            self._local_meta.pop(lid, None)
            self._local_to_global.pop(lid, None)

        # Batas maksimum memori galeri untuk CCTV 24/7 (LRU eviction)
        if len(self._entries) > self.max_entries:
            ordered = sorted(self._entries.items(), key=lambda kv: kv[1].last_seen_s)
            active_gids = {m.global_id for m in self._local_meta.values() if (time_s - m.last_seen_s) <= 5.0}
            for gid, _ in ordered:
                if len(self._entries) <= self.max_entries:
                    break
                if gid not in active_gids:
                    self._entries.pop(gid, None)

    def _assess_crop(
        self,
        box: np.ndarray,
        conf: float,
        max_peer_iou: float,
        frame_shape: tuple[int, ...],
    ) -> tuple[bool, bool]:
        """Kembalikan ``(eligible_for_match, clean_for_bank)``.

        - ``eligible_for_match``: cukup besar/jelas untuk dibandingkan ke galeri.
        - ``clean_for_bank``: tidak terpotong parah di tepi frame dan tidak
          tumpang tindih berat dengan orang lain, aman disimpan ke prototype bank.
        """
        fh, fw = frame_shape[:2]
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        if bw < 14.0 or bh < self.min_box_h_px:
            return False, False
        if fh > 0 and (bh / fh) < self.min_box_height_ratio:
            return False, False

        mx = max(2.0, fw * self.border_margin_ratio)
        my = max(2.0, fh * self.border_margin_ratio)
        touches_border = (x1 <= mx) or (x2 >= fw - mx) or (y1 <= my) or (y2 >= fh - my)
        aspect = bh / max(bw, 1e-6)
        # Orang utuh berdiri umumnya h/w >= 1.25; jika menempel tepi & melebar/pendek
        # kemungkinan besar badannya sedang terpotong tepi kamera.
        border_cropped = touches_border and (aspect < 1.25 or bw < 0.025 * fw)
        crowded = max_peer_iou > self.max_overlap_iou

        eligible = (conf >= max(0.20, self.min_quality_conf - 0.12)) and not crowded
        clean = (conf >= self.min_quality_conf) and not crowded and not border_cropped
        return eligible, clean

    def _required_similarity(self, gap_s: float, is_ir: bool) -> float:
        # Jarak waktu pendek (<= 10 dtk, biasanya oklusi/terpotong): pakai base threshold.
        # Jarak waktu panjang (10 dtk .. TTL): naikkan bertahap agar tetap aman dari false merge.
        if gap_s <= 10.0 or self.ttl_seconds <= 10.0:
            req = self.sim_threshold
        else:
            frac = min(1.0, (gap_s - 10.0) / max(self.ttl_seconds - 10.0, 1.0))
            req = self.sim_threshold + self.long_gap_bonus * frac
        if is_ir:
            req += self.ir_night_bonus
        return min(0.95, req)

    def remap(
        self,
        tracks: np.ndarray,
        frame_bgr: np.ndarray,
        time_s: float,
    ) -> np.ndarray:
        """Remap kolom ``track_id`` (index 4) dari local_id ke persistent global_id."""
        self.last_remaps = {}
        if tracks is None or len(tracks) == 0:
            self._prune(time_s)
            return np.empty((0, 8), dtype=np.float32) if tracks is None else tracks

        out = np.asarray(tracks, dtype=np.float32).copy()
        if self.ttl_seconds <= 0.0 or self.embed_fn is None:
            return out

        self._prune(time_s)

        n = len(out)
        boxes = out[:, :4]
        iou_mat = _box_iou_matrix(boxes)
        max_peer_ious = iou_mat.max(axis=1) if n > 1 else np.zeros(n, dtype=np.float32)

        # Kumpulkan track terlihat pada frame ini dan status masing-masing
        row_info: list[dict] = []
        currently_visible_gids: set[int] = set()

        for i in range(n):
            lid = int(out[i, 4])
            conf = float(out[i, 5])
            det_ind = int(out[i, 7]) if out.shape[1] > 7 else 0
            meta = self._local_meta.get(lid)

            if meta is None:
                gid = self._alloc_global_id()
                meta = _LocalTrackMeta(
                    local_id=lid,
                    global_id=gid,
                    born_s=time_s,
                    last_seen_s=time_s,
                    resolved=False,
                    matched_existing=False,
                )
                self._local_meta[lid] = meta
                self._local_to_global[lid] = gid
                self._entries[gid] = GalleryEntry(
                    global_id=gid,
                    first_seen_s=time_s,
                    last_seen_s=time_s,
                    is_tentative=True,
                )
            else:
                meta.last_seen_s = time_s
                entry = self._entries.get(meta.global_id)
                if entry is None:
                    self._entries[meta.global_id] = GalleryEntry(
                        global_id=meta.global_id,
                        first_seen_s=meta.born_s,
                        last_seen_s=time_s,
                    )
                else:
                    entry.last_seen_s = time_s

            currently_visible_gids.add(meta.global_id)

            if det_ind < 0:
                eligible, clean = False, False
            else:
                eligible, clean = self._assess_crop(
                    boxes[i], conf, float(max_peer_ious[i]), frame_bgr.shape
                )

            # Tutup jendela re-attach jika sudah melewati batas waktu/percobaan
            if not meta.resolved:
                if (time_s - meta.born_s) > self.reattach_window_s or meta.attempts >= self.max_reattach_attempts:
                    meta.resolved = True
                    ent = self._entries.get(meta.global_id)
                    if ent is not None:
                        ent.is_tentative = False

            row_info.append({
                "idx": i,
                "lid": lid,
                "meta": meta,
                "eligible": eligible,
                "clean": clean,
            })

        # Tentukan baris mana saja yang benar-benar butuh ekstraksi embedding pada frame ini
        # (selektif → hemat CPU/GPU!)
        need_match_rows: list[dict] = []
        need_refresh_rows: list[dict] = []

        # Kandidat dormant: global_id yang ada di galeri, punya prototype, dan TIDAK terlihat di frame ini
        dormant_entries = [
            entry for gid, entry in self._entries.items()
            if gid not in currently_visible_gids
            and entry.prototypes
            and (time_s - entry.last_seen_s) <= self.ttl_seconds
        ]

        for info in row_info:
            meta: _LocalTrackMeta = info["meta"]
            entry = self._entries.get(meta.global_id)
            if not meta.resolved and info["eligible"] and dormant_entries:
                if (time_s - meta.last_match_try_s) >= self.reattach_retry_interval_s:
                    need_match_rows.append(info)
            if info["clean"] and entry is not None:
                if not entry.prototypes or (time_s - entry.last_refresh_s) >= self.refresh_interval_s:
                    need_refresh_rows.append(info)

        # Gabungkan indeks unik untuk SATU batch call ke Re-ID encoder
        embed_indices = sorted({info["idx"] for info in need_match_rows} | {info["idx"] for info in need_refresh_rows})
        embs_by_idx: dict[int, np.ndarray] = {}

        if embed_indices:
            batch_boxes = boxes[embed_indices]
            raw_embs = self.embed_fn(frame_bgr, batch_boxes)
            if raw_embs is not None and len(raw_embs) == len(embed_indices):
                self.embed_calls += 1
                self.embed_crops += len(embed_indices)
                for pos, row_idx in enumerate(embed_indices):
                    vec = _l2_normalize(raw_embs[pos])
                    if vec is not None:
                        embs_by_idx[row_idx] = vec

        # 1) Cocokkan track baru/unresolved ke kandidat dormant (1-to-1 Hungarian + margin check)
        if need_match_rows and dormant_entries and embs_by_idx:
            match_candidates = [info for info in need_match_rows if info["idx"] in embs_by_idx]
            if match_candidates:
                ir_mode = is_grayscale_frame(frame_bgr)
                n_q = len(match_candidates)
                n_g = len(dormant_entries)
                sim_mat = np.full((n_q, n_g), -1.0, dtype=np.float32)
                valid_mat = np.zeros((n_q, n_g), dtype=bool)

                for r, info in enumerate(match_candidates):
                    meta = info["meta"]
                    meta.last_match_try_s = time_s
                    meta.attempts += 1
                    q = embs_by_idx[info["idx"]]

                    row_sims = np.array([ent.similarity(q) for ent in dormant_entries], dtype=np.float32)
                    sim_mat[r] = row_sims

                    # Margin test terhadap kandidat terbaik kedua (anti salah sambung baju mirip)
                    best_c = int(np.argmax(row_sims))
                    best_sim = float(row_sims[best_c])
                    second_sim = float(np.partition(row_sims, -2)[-2]) if n_g >= 2 else -1.0
                    if n_g >= 2 and (best_sim - second_sim) < self.min_margin:
                        continue

                    gap_s = max(0.0, time_s - dormant_entries[best_c].last_seen_s)
                    req = self._required_similarity(gap_s, ir_mode)
                    if best_sim >= req:
                        valid_mat[r, best_c] = True

                if valid_mat.any():
                    # Bangun matriks biaya untuk Hungarian (minimize cost = 1 - sim)
                    cost_mat = np.where(valid_mat, 1.0 - sim_mat, 1e6).astype(np.float64)
                    rows_ind, cols_ind = linear_sum_assignment(cost_mat)
                    matched_query_rows: set[int] = set()
                    for r, c in zip(rows_ind, cols_ind):
                        if not valid_mat[r, c]:
                            continue
                        info = match_candidates[r]
                        target_entry = dormant_entries[c]
                        meta = info["meta"]
                        old_gid = meta.global_id
                        new_gid = target_entry.global_id

                        if new_gid in currently_visible_gids:
                            continue

                        matched_query_rows.add(r)
                        currently_visible_gids.discard(old_gid)
                        currently_visible_gids.add(new_gid)

                        # Pindahkan prototype bersih sementara (jika ada) & hapus entri tentatif
                        old_entry = self._entries.pop(old_gid, None)
                        if old_entry is not None and old_entry.is_tentative:
                            for proto in old_entry.prototypes:
                                target_entry.add_prototype(proto, max_prototypes=self.max_prototypes)
                        elif old_entry is not None:
                            # Jangan hapus jika bukan tentatif
                            self._entries[old_gid] = old_entry

                        meta.global_id = new_gid
                        meta.resolved = True
                        meta.matched_existing = True
                        self._local_to_global[meta.local_id] = new_gid
                        target_entry.last_seen_s = time_s
                        target_entry.is_tentative = False
                        self.last_remaps[old_gid] = new_gid
                        self.reid_merges += 1

                    # Untuk query yang sudah dapat crop BERSIH tapi tidak cocok dengan siapa pun,
                    # langsung kunci sebagai identitas baru agar tidak buang compute terus-menerus.
                    for r, info in enumerate(match_candidates):
                        if r not in matched_query_rows and info["clean"]:
                            meta = info["meta"]
                            if meta.attempts >= 2:
                                meta.resolved = True
                                ent = self._entries.get(meta.global_id)
                                if ent is not None:
                                    ent.is_tentative = False
                else:
                    for info in match_candidates:
                        if info["clean"] and info["meta"].attempts >= 2:
                            info["meta"].resolved = True
                            ent = self._entries.get(info["meta"].global_id)
                            if ent is not None:
                                ent.is_tentative = False

        # 2) Perbarui prototype bank hanya dari crop bersih (tidak terpotong/overlap)
        for info in need_refresh_rows:
            vec = embs_by_idx.get(info["idx"])
            if vec is None:
                continue
            meta = info["meta"]
            entry = self._entries.get(meta.global_id)
            if entry is not None:
                entry.add_prototype(vec, max_prototypes=self.max_prototypes)
                entry.last_refresh_s = time_s
                entry.last_seen_s = time_s

        # 3) Tulis global_id final ke kolom 4
        for info in row_info:
            out[info["idx"], 4] = float(info["meta"].global_id)

        return out
