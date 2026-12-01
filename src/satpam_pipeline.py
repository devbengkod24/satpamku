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
import math
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from person_tracker import PersonTracker, crop_person
from role_cues import pick_suspects, role_scores
from vad_engine import (
    DEFAULT_ACTIVE_GROUPS, SNIPPET_SECONDS, VadEngine,
    filter_grouped_prediction, label_id, normalize_active_groups,
)


@dataclass
class Person:
    track_id: int
    box: tuple                 # x1, y1, x2, y2 (piksel frame asli)
    score: float | None = None  # skor anomali VadCLIP per ID (None = konteks belum cukup)
    probs: np.ndarray | None = None
    crop: np.ndarray | None = None  # crop terbaru (hanya di frame snippet / pelanggaran zona)


@dataclass
class FrameResult:
    frame_index: int
    time_s: float
    people: list = field(default_factory=list)   # list[Person] yang terlihat di frame ini
    new_snippet: bool = False
    scene_score: float | None = None   # skor adegan terbaru (None = masih warmup)
    scene_probs: np.ndarray | None = None
    suspect_id: int | None = None      # ID dugaan pelaku (saat anomali / pelanggaran pagar / perilaku)
    crime: str = "Normal"
    crime_share: float = 0.0
    raw_crime: str = "Normal"          # kelas asli UCF-Crime, 'FenceIntrusion', atau kelas perilaku
    intrusion_ids: list = field(default_factory=list)   # ID yang lolos dwell di Zona Pagar
    inside_zone_ids: list = field(default_factory=list) # ID yang kakinya sedang di dalam Zona Pagar
    running_ids: list = field(default_factory=list)     # ID yang berlari cepat (BehaviorGuard)
    loitering_ids: list = field(default_factory=list)   # ID yang berlama-lama (BehaviorGuard)
    crowd_ids: list = field(default_factory=list)       # ID yang masuk kerumunan (BehaviorGuard)
    crowd_count: int = 0
    is_crowded: bool = False
    behavior_alerts: list = field(default_factory=list) # subset terurut dari ["Running", "Loitering", "Crowded"]
    behavior_status: object = None                      # BehaviorStatus | None
    trigger_source: str | None = None  # 'vadclip' | 'fence_roi' | 'behavior' | 'both' | 'fence_roi+behavior' | 'vadclip+behavior' | 'all' | None
    is_alert: bool = False


def combine_trigger_source(vad_alert: bool, zone_alert: bool, behavior_alert: bool) -> str | None:
    """Gabungkan bendera pemicu menjadi label kanonis `trigger_source`."""
    if zone_alert and vad_alert and behavior_alert:
        return "all"
    if zone_alert and vad_alert:
        return "both"
    if zone_alert and behavior_alert:
        return "fence_roi+behavior"
    if vad_alert and behavior_alert:
        return "vadclip+behavior"
    if zone_alert:
        return "fence_roi"
    if vad_alert:
        return "vadclip"
    if behavior_alert:
        return "behavior"
    return None


class SatpamPipeline:
    def __init__(self, engine: VadEngine, fps: float, device="cuda:0",
                 threshold=0.5, window=64, id_window=32, warmup=8, id_min_snippets=3,
                 det_model="auto", reid_model="auto",
                 det_conf=0.25, max_lost_seconds=4.0, imgsz=None,
                 tracker_type="auto", process_fps=None, enable_id_vad=None,
                 active_groups=None, active_classes=None,
                 zone_guard=None, behavior_guard=None, tracker: PersonTracker | None = None,
                 gallery_ttl_seconds=600.0, gallery_sim_thresh=0.68,
                 enable_gallery=True, precomputed_snippets: dict | None = None,
                 precomputed_snippet_seconds: float | None = None):
        self.engine = engine
        self.precomputed_snippets = precomputed_snippets
        self.precomputed_snippet_seconds = (
            float(precomputed_snippet_seconds)
            if precomputed_snippet_seconds and precomputed_snippet_seconds > 0
            else None
        )
        self._last_pre_snip: int | None = None
        self.device = device
        self.is_cpu = not str(device).startswith("cuda")
        self.fps = fps if fps and 1 < fps <= 120 else 25.0
        self.stride = max(1, int(round(self.fps * SNIPPET_SECONDS)))
        self.threshold = threshold
        self.warmup = warmup
        self.id_min = id_min_snippets
        raw_grp_arg = active_groups if active_groups is not None else active_classes
        self.active_groups = normalize_active_groups(
            DEFAULT_ACTIVE_GROUPS if raw_grp_arg is None else raw_grp_arg
        )
        self.zone_guard = zone_guard
        if self.zone_guard is not None:
            self.zone_guard.reset()
        self.behavior_guard = behavior_guard
        if self.behavior_guard is not None:
            self.behavior_guard.reset()

        # Di CPU, default deteksi+tracking pada ~8 FPS (tetap sinkron pada tiap snippet)
        # agar pemrosesan video/stream 3-4x lebih cepat tanpa kehilangan konteks VadCLIP.
        if process_fps is None and self.is_cpu:
            process_fps = 8.0
        self.det_stride = max(1, int(round(self.fps / process_fps))) if process_fps and process_fps > 0 else 1
        eff_track_fps = self.fps / self.det_stride

        # Di CPU, lewati CLIP per-ID crop secara default (dugaan pelaku tetap pakai role_cues / zone_guard).
        self.enable_id_vad = (not self.is_cpu) if enable_id_vad is None else bool(enable_id_vad)

        if tracker is not None:
            self.tracker = tracker
            self.tracker.configure_stream(eff_track_fps)
        else:
            self.tracker = PersonTracker(
                eff_track_fps, device, det_model, reid_model,
                det_conf, max_lost_seconds, imgsz=imgsz, tracker_type=tracker_type,
                gallery_ttl_seconds=gallery_ttl_seconds,
                gallery_sim_thresh=gallery_sim_thresh,
                enable_gallery=enable_gallery,
            )

        self.scene_feats = collections.deque(maxlen=window)
        self.scene_probs_hist = collections.deque(maxlen=4)
        self.id_feats = {}      # track_id -> deque fitur crop
        self.id_scores = {}     # track_id -> deque skor (dihaluskan)
        self.id_probs = {}      # track_id -> prob kelas terakhir
        self.id_last_seen = {}  # track_id -> frame_index terakhir terlihat
        self.id_window = id_window
        self.forget_frames = int(max(max_lost_seconds * 2, 15.0) * self.fps)
        # Lintasan kotak tiap ID (t, x1, y1, x2, y2) untuk petunjuk peran; disimpan
        # lebih lama dari ID-nya sendiri supaya event panjang tetap bisa dinilai.
        self.history = {}
        self.history_seconds = 90.0
        self.role_window = 10.0     # detik ke belakang untuk dugaan pelaku live
        self.min_track_seconds = 0.5
        self._live_suspect = None
        self.frame_index = 0
        self.last = FrameResult(0, 0.0)

    def _merge_track_ids(self, remaps: dict[int, int]) -> None:
        """Satukan riwayat/skor/dwell ketika Layer 2 Re-ID mere-attach ID tentatif ke ID lama."""
        for old_id, new_id in remaps.items():
            if old_id == new_id:
                continue
            if self.zone_guard is not None:
                self.zone_guard.merge_id(old_id, new_id)
            if self.behavior_guard is not None:
                self.behavior_guard.merge_id(old_id, new_id)
            old_hist = self.history.pop(old_id, None)
            if old_hist:
                merged = sorted(list(self.history.get(new_id, ())) + list(old_hist), key=lambda x: x[0])
                self.history[new_id] = collections.deque(merged)
            old_feats = self.id_feats.pop(old_id, None)
            if old_feats:
                dq = self.id_feats.setdefault(new_id, collections.deque(maxlen=self.id_window))
                dq.extend(old_feats)
            old_scores = self.id_scores.pop(old_id, None)
            if old_scores:
                sq = self.id_scores.setdefault(new_id, collections.deque(maxlen=3))
                sq.extend(old_scores)
            old_prob = self.id_probs.pop(old_id, None)
            if old_prob is not None and new_id not in self.id_probs:
                self.id_probs[new_id] = old_prob
            old_seen = self.id_last_seen.pop(old_id, None)
            if old_seen is not None:
                self.id_last_seen[new_id] = max(self.id_last_seen.get(new_id, -1), old_seen)
            if self._live_suspect == old_id:
                self._live_suspect = new_id

    def reset_precomputed_cursor(self) -> None:
        """Reset kursor snippet precomputed saat melompat ke jendela waktu baru (Pass 2)."""
        self._last_pre_snip = None

    # ------------------------------------------------------------------
    def process(self, frame, timestamp_s: float | None = None) -> FrameResult:
        fi = self.frame_index
        self.frame_index += 1
        time_s = float(timestamp_s) if timestamp_s is not None else (fi / self.fps)
        pre_snip_idx = None
        if self.precomputed_snippets is not None and self.precomputed_snippet_seconds is not None:
            pre_snip_idx = int(math.floor((time_s + 1e-9) / self.precomputed_snippet_seconds))
            is_snippet = (self._last_pre_snip is None) or (pre_snip_idx > self._last_pre_snip)
            if is_snippet:
                self._last_pre_snip = pre_snip_idx
        else:
            is_snippet = (fi % self.stride == 0)
        run_det = is_snippet or (fi % self.det_stride == 0)

        if run_det:
            tracks = self.tracker.update(frame, timestamp_s=time_s)
            remaps = getattr(self.tracker, "last_remaps", None)
            if remaps:
                self._merge_track_ids(remaps)
            people = []
            for row in tracks:
                if int(row[7]) < 0:      # track hasil prediksi tanpa deteksi di frame ini
                    continue
                tid = int(row[4])
                self.id_last_seen[tid] = fi
                box = tuple(float(v) for v in row[:4])
                people.append(Person(tid, box))
                self.history.setdefault(tid, collections.deque()).append((time_s, *box))
        else:
            people = [Person(p.track_id, p.box, p.score, p.probs) for p in self.last.people]

        res = FrameResult(fi, time_s, people,
                          scene_score=self.last.scene_score,
                          scene_probs=self.last.scene_probs,
                          crime=self.last.crime, crime_share=self.last.crime_share,
                          raw_crime=self.last.raw_crime)

        if is_snippet:
            res.new_snippet = True
            self._snippet(frame, res, pre_snip_idx=pre_snip_idx)
        else:
            for p in people:   # bawa skor per ID terakhir ke frame non-snippet
                p.score = self._id_score(p.track_id)
                p.probs = self.id_probs.get(p.track_id)

        # Evaluasi Zona Pagar (Polygon ROI) pada setiap frame aktif — tidak menunggu warmup VadCLIP
        if self.zone_guard is not None and self.zone_guard.enabled:
            res.intrusion_ids, res.inside_zone_ids = self.zone_guard.update(
                people, frame.shape, res.time_s
            )

        # Evaluasi BehaviorGuard (Loitering, Running, Crowded) — independen dari warmup VadCLIP
        bstatus = None
        if self.behavior_guard is not None and self.behavior_guard.enabled:
            bstatus = self.behavior_guard.update(
                people, frame.shape, res.time_s, is_det_frame=run_det
            )
            res.running_ids = list(bstatus.running_ids)
            res.loitering_ids = list(bstatus.loitering_ids)
            res.crowd_ids = list(bstatus.crowd_ids)
            res.crowd_count = bstatus.crowd_count
            res.is_crowded = bstatus.is_crowded
            res.behavior_alerts = list(bstatus.active_alerts)
            res.behavior_status = bstatus

        vad_alert = res.scene_score is not None and res.scene_score >= self.threshold
        zone_alert = bool(res.intrusion_ids)
        behavior_alert = bool(res.behavior_alerts)

        # Pastikan crop tubuh tersedia untuk ID yang memicu Zona Pagar / BehaviorGuard
        crop_targets = set(res.intrusion_ids) | set(res.running_ids) | set(res.loitering_ids) | set(res.crowd_ids)
        if crop_targets:
            for p in people:
                if p.track_id in crop_targets and p.crop is None:
                    p.crop = crop_person(frame, p.box)

        res.trigger_source = combine_trigger_source(vad_alert, zone_alert, behavior_alert)

        # Prioritas kelas utama: Zona Pagar > VadCLIP > Behavior (Running > Loitering > Crowded)
        if zone_alert:
            res.is_alert = True
            res.suspect_id = res.intrusion_ids[0]
            res.crime = "Burglary"
            res.crime_share = 1.0
            res.raw_crime = "FenceIntrusion"
        elif vad_alert:
            res.is_alert = True
            res.suspect_id = self._suspect(res)
            if res.suspect_id is None and bstatus is not None and bstatus.primary_suspect_id is not None:
                res.suspect_id = bstatus.primary_suspect_id
        elif behavior_alert and bstatus is not None:
            res.is_alert = True
            res.crime = bstatus.primary_alert or res.behavior_alerts[0]
            res.crime_share = 1.0
            res.raw_crime = res.crime
            res.suspect_id = bstatus.primary_suspect_id  # None bila Crowded murni
        else:
            res.is_alert = False
            res.suspect_id = None
            self._live_suspect = None

        self._forget(fi, time_s)
        self.last = res
        return res

    def _snippet(self, frame, res: FrameResult, pre_snip_idx: int | None = None):
        eng = self.engine
        if self.precomputed_snippets is not None:
            snip_idx = pre_snip_idx if pre_snip_idx is not None else (res.frame_index // self.stride)
            pre = self.precomputed_snippets.get(snip_idx)
            if pre is not None:
                eff_score, scene_probs, crime, share, raw_crime = pre
                res.scene_score = eff_score
                res.scene_probs = scene_probs
                res.crime, res.crime_share, res.raw_crime = crime, share, raw_crime
        else:
            # KAPAN: skor adegan dari frame penuh (difilter ke 4 kategori grup aktif)
            self.scene_feats.append(eng.encode_frames([frame])[0])
            anomaly, probs = eng.score(torch.stack(list(self.scene_feats)))
            self.scene_probs_hist.append(probs[-1])
            if len(self.scene_feats) >= self.warmup:
                eff_score, crime, share, raw_crime = filter_grouped_prediction(
                    float(anomaly[-1]), np.array(self.scene_probs_hist), self.active_groups
                )
                res.scene_score = eff_score
                res.scene_probs = probs[-1]
                res.crime, res.crime_share, res.raw_crime = crime, share, raw_crime

        # SIAPA: crop tubuh tiap ID (+ skor VadCLIP per ID jika diaktifkan)
        if res.people:
            crops = [crop_person(frame, p.box) for p in res.people]
            if self.enable_id_vad:
                feats = eng.encode_crops(crops)
                for p, c, f in zip(res.people, crops, feats):
                    tid = p.track_id
                    dq = self.id_feats.setdefault(tid, collections.deque(maxlen=self.id_window))
                    dq.append(f)
                    p.crop = c
                    if len(dq) >= self.id_min:
                        a, pr = eng.score(torch.stack(list(dq)))
                        eff_a, _, _, _ = filter_grouped_prediction(
                            float(a[-1]), pr[-1], self.active_groups
                        )
                        self.id_scores.setdefault(tid, collections.deque(maxlen=3)).append(eff_a)
                        self.id_probs[tid] = pr[-1]
                    p.score = self._id_score(tid)
                    p.probs = self.id_probs.get(tid)
            else:
                for p, c in zip(res.people, crops):
                    p.crop = c
                    p.score = self._id_score(p.track_id)
                    p.probs = self.id_probs.get(p.track_id)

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

    def _forget(self, fi, time_s: float | None = None):
        stale = [t for t, last in self.id_last_seen.items() if fi - last > self.forget_frames]
        for t in stale:
            for d in (self.id_feats, self.id_scores, self.id_probs, self.id_last_seen):
                d.pop(t, None)
        if stale and self.behavior_guard is not None:
            self.behavior_guard.forget_ids(stale)
        if fi % self.stride == 0:   # pangkas lintasan lama
            now_s = float(time_s) if time_s is not None else (fi / self.fps)
            cutoff = now_s - self.history_seconds
            for tid in list(self.history):
                dq = self.history[tid]
                while dq and dq[0][0] < cutoff:
                    dq.popleft()
                if not dq:
                    del self.history[tid]


# ---------------------------------------------------------------------- gambar
def draw_people(frame, res: FrameResult, threshold, scale=1.0):
    """Gambar kotak + ID tiap orang. Pelanggar pagar / pelaku / perilaku anomali disorot."""
    alert = res.is_alert or (res.scene_score is not None and res.scene_score >= threshold)
    intruder_set = set(res.intrusion_ids)
    runner_set = set(getattr(res, "running_ids", []) or [])
    loiter_set = set(getattr(res, "loitering_ids", []) or [])
    crowd_set = set(getattr(res, "crowd_ids", []) or []) if getattr(res, "is_crowded", False) else set()
    bst = getattr(res, "behavior_status", None)

    for p in res.people:
        x1, y1, x2, y2 = [int(v * scale) for v in p.box]
        tid = p.track_id
        is_intruder = tid in intruder_set
        is_runner = tid in runner_set
        is_loiter = tid in loiter_set
        is_crowd_mem = tid in crowd_set
        suspect = is_intruder or (tid == res.suspect_id)

        txt_color = (255, 255, 255)
        if is_intruder:
            color = (0, 0, 255)
            thick = 3
        elif is_runner:
            color = (0, 65, 255)      # merah-oranye terang: berlari cepat
            thick = 3
        elif is_loiter:
            color = (0, 220, 255)     # kuning: berlama-lama
            txt_color = (0, 0, 0)
            thick = 3
        elif suspect:
            color = (0, 0, 255)
            thick = 3
        elif is_crowd_mem:
            color = (210, 50, 190)    # ungu-magenta: anggota kerumunan
            thick = 2
        elif alert:
            color = (0, 165, 255)
            thick = 2
        else:
            color = (0, 200, 0)
            thick = 2

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        label = f"ID {tid}"
        if p.score is not None:
            label += f" {p.score:.2f}"
        if is_intruder:
            label = "MASUK PAGAR! " + label
        elif is_runner:
            spd = (bst.speeds.get(tid) if bst is not None else None)
            spd_s = f" {spd:.1f}x" if spd is not None else ""
            label = f"LARI!{spd_s} " + label
        elif is_loiter:
            dur = (bst.loiter_durations.get(tid) if bst is not None else None)
            dur_s = f" {dur:.0f}d" if dur is not None else ""
            label = f"DIAM LAMA!{dur_s} " + label
        elif suspect:
            label = "PELAKU? " + label
        elif is_crowd_mem:
            label = "KERUMUNAN " + label

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    txt_color, 2)
    return frame


HEADER_HEIGHT = 76


def draw_header(frame, res: FrameResult, threshold, recording=False, fps_proc=None, add_banner=True):
    """Gambar bar status di ATAS gambar CCTV (add_banner=True) agar tidak menimpa isi video."""
    if add_banner:
        frame = cv2.copyMakeBorder(
            frame, HEADER_HEIGHT, 0, 0, 0, cv2.BORDER_CONSTANT, value=(18, 20, 26)
        )
    else:
        cv2.rectangle(frame, (0, 0), (frame.shape[1], HEADER_HEIGHT), (18, 20, 26), -1)

    h, w = frame.shape[:2]
    score = res.scene_score
    beh_alerts = getattr(res, "behavior_alerts", None) or []
    alert = res.is_alert or (score is not None and score >= threshold)
    color = (40, 60, 245) if alert else (60, 210, 90)
    if res.intrusion_ids:
        base_txt = f"ZONA PAGAR TERLANGGAR! ({len(res.intrusion_ids)} orang)"
        if score is not None:
            base_txt += f"  |  VadCLIP: {score:.0%}"
        text = base_txt
    elif beh_alerts and not (score is not None and score >= threshold):
        beh_txt = ", ".join(label_id(b) for b in beh_alerts)
        extra = f" ({res.crowd_count} orang)" if getattr(res, "is_crowded", False) else f" ({len(res.people)} orang)"
        text = f"PERILAKU ANOMALI: {beh_txt}{extra}"
    elif score is None:
        text = f"Mengumpulkan konteks...  |  {len(res.people)} orang"
    else:
        status_lbl = "WASPADA" if alert else "NORMAL"
        text = f"{status_lbl}  |  Skor: {score:.0%} (batas {threshold:.0%})  |  {len(res.people)} orang"
    cv2.putText(frame, text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68, color, 2, cv2.LINE_AA)

    bar_val = 1.0 if (res.intrusion_ids or beh_alerts) else (float(np.clip(score, 0, 1)) if score is not None else None)
    if bar_val is not None:
        bar = int((w - 24) * bar_val)
        cv2.rectangle(frame, (12, 38), (w - 12, 48), (70, 75, 85), 1)
        cv2.rectangle(frame, (12, 38), (12 + bar, 48), color, -1)
    if alert:
        who = f"ID {res.suspect_id}" if res.suspect_id is not None else ("Kerumunan" if res.crime == "Crowded" else "belum jelas")
        tags = []
        if res.intrusion_ids:
            tags.append("ZONA PAGAR")
        if beh_alerts:
            tags.append("PERILAKU")
        src_tag = f" [{' + '.join(tags)}]" if tags else ""
        cv2.putText(frame, f"Kejadian: {label_id(res.crime)}{src_tag} ({res.crime_share:.0%})  -  Pelaku: {who}",
                    (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (100, 140, 255), 1, cv2.LINE_AA)
    if recording:
        cv2.circle(frame, (w - 72, 20), 7, (0, 0, 255), -1)
        cv2.putText(frame, "REC", (w - 58, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
    if fps_proc is not None:
        cv2.putText(frame, f"{fps_proc:.0f} fps", (w - 92, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 205, 215), 1, cv2.LINE_AA)
    return frame


def annotate(frame, res: FrameResult, threshold, min_width=960, zone_guard=None, behavior_guard=None, **kw):
    """Salinan frame beranotasi. Frame kecil (mis. CCTV 320x240) diperbesar dulu
    supaya teks dan label ID tetap terbaca, lalu header ditambahkan di atas frame."""
    h, w = frame.shape[:2]
    s = max(1.0, min_width / w)
    out = cv2.resize(frame, (int(w * s), int(h * s))) if s > 1 else frame.copy()
    if zone_guard is not None and zone_guard.enabled:
        zone_guard.draw(out, triggered=bool(res.intrusion_ids))
    if behavior_guard is not None and behavior_guard.enabled:
        behavior_guard.draw(out, status=getattr(res, "behavior_status", None))
    draw_people(out, res, threshold, scale=s)
    out = draw_header(out, res, threshold, **kw)
    return out
