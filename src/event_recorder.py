"""Penyimpanan event mencurigakan ke folder `events/pending/` untuk divalidasi.

Setiap event disimpan sebagai satu folder:

    events/pending/20261118_213045_cam1_Burglary/
        snapshot.jpg   frame dengan skor tertinggi
        clip.mp4       potongan video (dengan beberapa detik sebelum & sesudah)
        meta.json      skor, prediksi kelas, waktu, sumber, dan status label

Label final diisi manusia nanti (`status`: pending -> verified,
`verified_label`: "pelaku" / "bukan_pelaku"), sesuai alur: model hanya
menandai, manusia yang memvalidasi setelah kejadian terbukti.
"""

import collections
import json
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from vad_engine import LABELS, LABELS_ID, REPO_ROOT, top_crime

EVENTS_DIR = REPO_ROOT / "events" / "pending"


def open_writer(path, fps, size):
    """VideoWriter yang bisa diputar di browser.

    Urutan: H.264 (avc1) -> VP9 dalam MP4 (vp09, juga diputar Chrome/Edge/Firefox)
    -> mp4v (cadangan terakhir, tidak bisa diputar browser). Di sebagian
    instalasi OpenCV, H.264 gagal karena DLL OpenH264 tidak cocok.
    """
    for fourcc in ("avc1", "vp09", "mp4v"):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if w.isOpened():
            return w
        w.release()
    raise RuntimeError(f"Tidak bisa membuat video: {path}")


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name)[:40] or "src"


def _new_event_dir(source_name: str, crime: str, when: datetime, root: Path = None) -> Path:
    base = (root or EVENTS_DIR) / f"{when:%Y%m%d_%H%M%S}_{_safe(source_name)}_{crime}"
    path, n = base, 1
    while path.exists():
        path = base.with_name(f"{base.name}_{n}")
        n += 1
    path.mkdir(parents=True)
    return path


def _write_meta(path: Path, meta: dict):
    with open(path / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def _base_meta(source, crime, share, peak, threshold, class_probs, timeline):
    return {
        "status": "pending",
        "verified_label": None,      # isi nanti: "pelaku" / "bukan_pelaku"
        "verified_by": None,
        "verified_at": None,
        "notes": "",
        "source": source,
        "predicted_class": crime,
        "predicted_class_id": LABELS_ID[crime],
        "predicted_class_share": round(share, 4),
        "peak_score": round(float(peak), 4),
        "threshold": threshold,
        "class_probs": {k: round(float(v), 4) for k, v in zip(LABELS, class_probs)},
        "score_timeline": [round(float(s), 4) for s in timeline],
        "model": "VadCLIP UCF-Crime",
    }


# ------------------------------------------------------------- perekam event
class LiveRecorder:
    """Merekam event dari stream (CCTV live atau video upload) + info per ID.

    Frame disimpan sebagai JPEG di ring buffer supaya hemat RAM.
    Event dimulai saat skor ADEGAN >= threshold, dan selesai setelah skor di
    bawah threshold selama `post_seconds` (atau mencapai `max_seconds`).
    Selama event, setiap ID yang terlihat dicatat: skor per ID tertinggi,
    jenis kejahatan dugaan, crop tubuh, dan berapa kali ia jadi dugaan pelaku.
    Di akhir event, `role_fn(t0, t1)` (SatpamPipeline.role_scores) menilai peran
    tiap ID dari lintasannya, dan ID dengan skor penyerang tertinggi menjadi
    dugaan pelaku.
    """

    def __init__(self, source_name, fps, threshold=0.5, pre_seconds=5.0,
                 post_seconds=5.0, max_seconds=60.0, cooldown_seconds=10.0,
                 max_width=1280, events_dir=None, role_fn=None, role_lookback=5.0):
        self.source_name = source_name
        self.events_dir = Path(events_dir) if events_dir else EVENTS_DIR
        self.role_fn = role_fn
        self.role_lookback = role_lookback   # detik sebelum klip ikut dinilai (aksi sering mendahului pemicu)
        self.fps = fps if fps and 1 < fps <= 120 else 25.0
        self.threshold = threshold
        self.post_frames = int(post_seconds * self.fps)
        self.max_frames = int(max_seconds * self.fps)
        self.cooldown_frames = int(cooldown_seconds * self.fps)
        self.max_width = max_width
        self.buffer = collections.deque(maxlen=max(1, int(pre_seconds * self.fps)))
        self.active = None
        self.cooldown = 0
        self.saved = []   # folder event yang sudah disimpan (dipakai web upload)

    @property
    def recording(self):
        return self.active is not None

    def _shrink(self, frame):
        h, w = frame.shape[:2]
        if w > self.max_width:
            frame = cv2.resize(frame, (self.max_width, int(h * self.max_width / w)))
        return frame

    def push(self, frame, res):
        """Panggil untuk SETIAP frame dengan FrameResult dari SatpamPipeline."""
        from satpam_pipeline import annotate  # import lokal: hindari import melingkar

        score = res.scene_score if res.new_snippet else None
        small = self._shrink(frame)
        if self.cooldown > 0:
            self.cooldown -= 1

        if self.active is None:
            ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                self.buffer.append(jpg)
            if score is not None and score >= self.threshold and self.cooldown == 0:
                self._start(small, res)
                self._track_people(res)
                self.active["snapshot"] = small.copy()
                self.active["snapshot_annot"] = self._shrink(annotate(frame, res, self.threshold))
            return None

        ev = self.active
        ev["writer"].write(small)
        ev["frames"] += 1
        ev["end_s"] = res.time_s
        self._track_people(res)
        if score is not None:
            ev["scores"].append(float(score))
            if res.scene_probs is not None:
                ev["probs"].append(res.scene_probs)
            if score >= self.threshold:
                ev["below"] = 0
            if score > ev["peak"]:
                ev["peak"] = float(score)
                ev["snapshot"] = small.copy()
                ev["snapshot_annot"] = self._shrink(annotate(frame, res, self.threshold))
        if score is None or score < self.threshold:
            ev["below"] += 1
        if ev["below"] >= self.post_frames or ev["frames"] >= self.max_frames:
            return self.finish()
        return None

    def _track_people(self, res):
        people = self.active["people"]
        if res.suspect_id is not None and res.new_snippet:
            self.active["votes"][res.suspect_id] += 1
        for p in res.people:
            e = people.setdefault(p.track_id, {
                "first_seen_s": res.time_s, "max_score": None,
                "probs": [], "crop": None})
            e["last_seen_s"] = res.time_s
            if p.crop is not None and e["crop"] is None:
                e["crop"] = p.crop
            if p.score is not None and res.new_snippet:
                if e["max_score"] is None or p.score > e["max_score"]:
                    e["max_score"] = p.score
                    if p.crop is not None:
                        e["crop"] = p.crop   # crop saat ID ini paling mencurigakan
                if p.probs is not None:
                    e["probs"].append(p.probs)

    def _start(self, frame, res):
        when = datetime.now()
        h, w = frame.shape[:2]
        tmp = self.events_dir / f"_recording_{when:%Y%m%d_%H%M%S_%f}"
        tmp.mkdir(parents=True, exist_ok=True)
        writer = open_writer(tmp / "clip.mp4", self.fps, (w, h))
        n_pre = 0
        for jpg in self.buffer:  # tulis dulu beberapa detik sebelum kejadian
            img = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
            if img is not None and img.shape[:2] == (h, w):
                writer.write(img)
                n_pre += 1
        self.buffer.clear()
        writer.write(frame)
        self.active = {
            "tmp": tmp, "writer": writer, "when": when, "frames": 1, "below": 0,
            "peak": float(res.scene_score), "scores": [float(res.scene_score)],
            "probs": [res.scene_probs] if res.scene_probs is not None else [],
            "people": {}, "votes": collections.Counter(),
            "start_s": max(0.0, res.time_s - n_pre / self.fps),
            "trigger_s": res.time_s, "end_s": res.time_s,
        }
        print(f"[EVENT] Mulai merekam (skor adegan {res.scene_score:.2f})")

    def finish(self):
        ev = self.active
        if ev is None:
            return None
        self.active = None
        self.cooldown = self.cooldown_frames
        ev["writer"].release()

        probs = np.array(ev["probs"]) if ev["probs"] else np.eye(len(LABELS))[0:1]
        crime, share = top_crime(probs)
        out = _new_event_dir(self.source_name, crime, ev["when"], self.events_dir)
        (ev["tmp"] / "clip.mp4").replace(out / "clip.mp4")
        ev["tmp"].rmdir()
        cv2.imwrite(str(out / "snapshot.jpg"), ev["snapshot"])
        cv2.imwrite(str(out / "snapshot_annotated.jpg"), ev["snapshot_annot"])

        roles = {}
        if self.role_fn is not None:
            roles = self.role_fn(ev["start_s"] - self.role_lookback, ev["end_s"])
        persons = []
        for tid, e in ev["people"].items():
            p_crime, p_share = top_crime(np.array(e["probs"])) if e["probs"] else (None, 0.0)
            if e["crop"] is not None:
                cv2.imwrite(str(out / f"person_{tid}.jpg"), e["crop"])
            persons.append({
                "track_id": tid,
                "max_score": round(e["max_score"], 4) if e["max_score"] is not None else None,
                "predicted_class": p_crime,
                "predicted_class_share": round(p_share, 4),
                "suspect_votes": ev["votes"].get(tid, 0),
                "first_seen_s": round(e["first_seen_s"], 2),
                "last_seen_s": round(e["last_seen_s"], 2),
                "crop": f"person_{tid}.jpg" if e["crop"] is not None else None,
                "role": roles.get(tid),   # None = terlihat terlalu singkat untuk dinilai
            })
        if roles:
            # Dugaan pelaku dari peran (role_cues.pick_suspects).
            from role_cues import pick_suspects
            order, suspect = pick_suspects({p["track_id"]: p["role"] for p in persons if p["role"]})
            rank = {tid: i for i, tid in enumerate(order)}
            persons.sort(key=lambda p: rank.get(p["track_id"], len(rank)))
        else:
            # Cadangan tanpa role_fn: ID yang paling sering dicurigai, lalu skor per ID.
            persons.sort(key=lambda p: (p["suspect_votes"], p["max_score"] or -1), reverse=True)
            suspect = None
            if persons and (persons[0]["suspect_votes"] > 0 or persons[0]["max_score"] is not None):
                suspect = persons[0]["track_id"]

        meta = _base_meta(self.source_name, crime, share, ev["peak"],
                          self.threshold, probs.mean(axis=0), ev["scores"])
        meta.update({
            "detected_at": ev["when"].isoformat(timespec="seconds"),
            "duration_s": round(ev["frames"] / self.fps, 1),
            "stream_time_start_s": round(ev["start_s"], 2),
            "stream_time_trigger_s": round(ev["trigger_s"], 2),
            "stream_time_end_s": round(ev["end_s"], 2),
            "suspect_track_id": suspect,
            "persons": persons,
            "true_suspect_track_id": None,   # diisi validator di label_app
            "tracker": "YOLO + BoxMOT BoT-SORT + OSNet-AIN",
            "suspect_method": "role_cues" if roles else "vadclip_votes",
        })
        _write_meta(out, meta)
        self.saved.append(out)
        who = f"ID {suspect}" if suspect is not None else "belum jelas"
        print(f"[EVENT] Disimpan: {out}  ({LABELS_ID[crime]}, puncak {ev['peak']:.2f}, pelaku? {who})")
        return out


