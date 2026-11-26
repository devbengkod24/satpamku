"""Pipeline Satpamku: kamera -> BoxMOT (ID orang) -> VadCLIP (kapan & siapa).

Cara hibrida:
  1. ID dulu. Setiap frame, PersonTracker memberi ID stabil ke setiap orang.
  2. KAPAN. Setiap snippet (~0,53 dtk), VadCLIP menilai frame PENUH. Ini cara
     model dilatih, jadi skor adegan inilah pemicu event.
  3. SIAPA. Dugaan pelaku ditentukan dari PERAN tiap ID (role_cues.py):
     siapa yang bergerak mendekati orang lain dengan cepat (penyerang) dan
     siapa yang rebah (korban), ditambah sedikit bobot skor VadCLIP per ID
     (VadCLIP pada "tube" crop tubuh tiap ID).

Catatan: skor VadCLIP per ID sendirian tidak bisa membedakan pelaku dari
korban (keduanya "dekat dengan kekerasan"), maka bobotnya kecil.
"""

import collections
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from person_tracker import PersonTracker, crop_person
from role_cues import pick_suspects, role_scores
from vad_engine import LABELS_ID, SNIPPET_SECONDS, VadEngine, top_crime


@dataclass
class Person:
    track_id: int
    box: tuple                 # x1, y1, x2, y2 (piksel frame asli)
    score: float | None = None  # skor anomali VadCLIP per ID (None = konteks belum cukup)
    probs: np.ndarray | None = None
    crop: np.ndarray | None = None  # crop terbaru (hanya di frame snippet)


@dataclass
class FrameResult:
    frame_index: int
    time_s: float
    people: list = field(default_factory=list)   # list[Person] yang terlihat di frame ini
    new_snippet: bool = False
    scene_score: float | None = None   # skor adegan terbaru (None = masih warmup)
    scene_probs: np.ndarray | None = None
    suspect_id: int | None = None      # ID dugaan pelaku (hanya saat adegan anomali)
    crime: str = "Normal"
    crime_share: float = 0.0


class SatpamPipeline:
    def __init__(self, engine: VadEngine, fps: float, device="cuda:0",
                 threshold=0.5, window=64, id_window=32, warmup=8, id_min_snippets=3,
                 det_model="yolo26s.pt", reid_model="osnet_ain_x1_0_msmt17",
                 det_conf=0.3, max_lost_seconds=3.0):
        self.engine = engine
        self.fps = fps if fps and 1 < fps <= 120 else 25.0
        self.stride = max(1, int(round(self.fps * SNIPPET_SECONDS)))
        self.threshold = threshold
        self.warmup = warmup
        self.id_min = id_min_snippets
        self.tracker = PersonTracker(self.fps, device, det_model, reid_model,
                                     det_conf, max_lost_seconds)
        self.scene_feats = collections.deque(maxlen=window)
        self.scene_probs_hist = collections.deque(maxlen=4)
        self.id_feats = {}      # track_id -> deque fitur crop
        self.id_scores = {}     # track_id -> deque skor (dihaluskan)
        self.id_probs = {}      # track_id -> prob kelas terakhir
        self.id_last_seen = {}  # track_id -> frame_index terakhir terlihat
        self.id_window = id_window
        self.forget_frames = int(max_lost_seconds * 2 * self.fps)
        # Lintasan kotak tiap ID (t, x1, y1, x2, y2) untuk petunjuk peran; disimpan
        # lebih lama dari ID-nya sendiri supaya event panjang tetap bisa dinilai.
        self.history = {}
        self.history_seconds = 90.0
        self.role_window = 10.0     # detik ke belakang untuk dugaan pelaku live
        self.min_track_seconds = 0.5
        self._live_suspect = None
        self.frame_index = 0
        self.last = FrameResult(0, 0.0)

    # ------------------------------------------------------------------
    def process(self, frame) -> FrameResult:
        fi = self.frame_index
        self.frame_index += 1
        tracks = self.tracker.update(frame)

        people = []
        for row in tracks:
            if int(row[7]) < 0:      # track hasil prediksi tanpa deteksi di frame ini
                continue
            tid = int(row[4])
            self.id_last_seen[tid] = fi
            box = tuple(float(v) for v in row[:4])
            people.append(Person(tid, box))
            self.history.setdefault(tid, collections.deque()).append((fi / self.fps, *box))

        res = FrameResult(fi, fi / self.fps, people,
                          scene_score=self.last.scene_score,
                          scene_probs=self.last.scene_probs,
                          crime=self.last.crime, crime_share=self.last.crime_share)

        if fi % self.stride == 0:
            res.new_snippet = True
            self._snippet(frame, res)
        else:
            for p in people:   # bawa skor per ID terakhir ke frame non-snippet
                p.score = self._id_score(p.track_id)
                p.probs = self.id_probs.get(p.track_id)
        res.suspect_id = self._suspect(res)
        self._forget(fi)
        self.last = res
        return res

    def _snippet(self, frame, res: FrameResult):
        eng = self.engine
        # KAPAN: skor adegan dari frame penuh
        self.scene_feats.append(eng.encode_frames([frame])[0])
        anomaly, probs = eng.score(torch.stack(list(self.scene_feats)))
        self.scene_probs_hist.append(probs[-1])
        if len(self.scene_feats) >= self.warmup:
            res.scene_score = float(anomaly[-1])
            res.scene_probs = probs[-1]
            res.crime, res.crime_share = top_crime(np.array(self.scene_probs_hist))

        # SIAPA: tube per ID
        if res.people:
            crops = [crop_person(frame, p.box) for p in res.people]
            feats = eng.encode_crops(crops)
            for p, c, f in zip(res.people, crops, feats):
                tid = p.track_id
                dq = self.id_feats.setdefault(tid, collections.deque(maxlen=self.id_window))
                dq.append(f)
                p.crop = c
                if len(dq) >= self.id_min:
                    a, pr = eng.score(torch.stack(list(dq)))
                    self.id_scores.setdefault(tid, collections.deque(maxlen=3)).append(float(a[-1]))
                    self.id_probs[tid] = pr[-1]
                p.score = self._id_score(tid)
                p.probs = self.id_probs.get(tid)

    def _id_score(self, tid):
        s = self.id_scores.get(tid)
        return float(np.mean(s)) if s else None

    def role_scores(self, t0, t1):
        """Petunjuk peran tiap ID di jendela waktu [t0, t1] (lihat role_cues.py).
        ID yang terlihat terlalu singkat diabaikan karena lintasannya tak bisa dinilai."""
        hist = {}
        for tid, dq in self.history.items():
            pts = [x for x in dq if t0 <= x[0] <= t1]
            if len(pts) >= 3 and pts[-1][0] - pts[0][0] >= self.min_track_seconds:
                hist[tid] = list(dq)
        id_scores = {tid: self._id_score(tid) for tid in hist}
        return role_scores(hist, t0, t1, id_scores)

    def _suspect(self, res: FrameResult):
        if res.scene_score is None or res.scene_score < self.threshold:
            self._live_suspect = None
            return None
        if res.new_snippet or self._live_suspect is None:
            roles = self.role_scores(res.time_s - self.role_window, res.time_s)
            _, self._live_suspect = pick_suspects(roles)
        return self._live_suspect

    def _forget(self, fi):
        stale = [t for t, last in self.id_last_seen.items() if fi - last > self.forget_frames]
        for t in stale:
            for d in (self.id_feats, self.id_scores, self.id_probs, self.id_last_seen):
                d.pop(t, None)
        if fi % self.stride == 0:   # pangkas lintasan lama
            cutoff = fi / self.fps - self.history_seconds
            for tid in list(self.history):
                dq = self.history[tid]
                while dq and dq[0][0] < cutoff:
                    dq.popleft()
                if not dq:
                    del self.history[tid]


# ---------------------------------------------------------------------- gambar
def draw_people(frame, res: FrameResult, threshold, scale=1.0):
    """Gambar kotak + ID tiap orang. Dugaan pelaku merah tebal."""
    alert = res.scene_score is not None and res.scene_score >= threshold
    for p in res.people:
        x1, y1, x2, y2 = [int(v * scale) for v in p.box]
        suspect = p.track_id == res.suspect_id
        color = (0, 0, 255) if suspect else ((0, 165, 255) if alert else (0, 200, 0))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if suspect else 2)
        label = f"ID {p.track_id}"
        if p.score is not None:
            label += f" {p.score:.2f}"
        if suspect:
            label = "PELAKU? " + label
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2)
    return frame


def draw_header(frame, res: FrameResult, threshold, recording=False, fps_proc=None):
    h, w = frame.shape[:2]
    score = res.scene_score
    alert = score is not None and score >= threshold
    color = (0, 0, 255) if alert else (0, 200, 0)
    cv2.rectangle(frame, (0, 0), (w, 70), (0, 0, 0), -1)
    text = "Mengumpulkan konteks..." if score is None else \
        f"Adegan: {score:.2f} (batas {threshold:.2f})  |  {len(res.people)} orang"
    cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    if score is not None:
        bar = int((w - 20) * float(np.clip(score, 0, 1)))
        cv2.rectangle(frame, (10, 40), (w - 10, 52), (80, 80, 80), 1)
        cv2.rectangle(frame, (10, 40), (10 + bar, 52), color, -1)
    if alert:
        who = f"ID {res.suspect_id}" if res.suspect_id is not None else "belum jelas"
        cv2.putText(frame, f"Dugaan: {LABELS_ID[res.crime]} ({res.crime_share:.0%})  -  pelaku: {who}",
                    (10, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    if recording:
        cv2.circle(frame, (w - 70, 22), 8, (0, 0, 255), -1)
        cv2.putText(frame, "REC", (w - 55, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    if fps_proc is not None:
        cv2.putText(frame, f"{fps_proc:.0f} fps", (w - 90, 64),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame


def annotate(frame, res: FrameResult, threshold, min_width=960, **kw):
    """Salinan frame beranotasi. Frame kecil (mis. CCTV 320x240) diperbesar dulu
    supaya teks dan label ID tetap terbaca."""
    h, w = frame.shape[:2]
    s = max(1.0, min_width / w)
    out = cv2.resize(frame, (int(w * s), int(h * s))) if s > 1 else frame.copy()
    draw_people(out, res, threshold, scale=s)
    draw_header(out, res, threshold, **kw)
    return out
