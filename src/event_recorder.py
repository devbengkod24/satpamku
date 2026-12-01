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
import math
import os
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from person_tracker import crop_person
from vad_engine import (
    DEFAULT_ACTIVE_GROUPS, LABELS, REPO_ROOT, group_probabilities,
    label_id, normalize_active_groups, top_group,
)

EVENTS_DIR = REPO_ROOT / "events" / "pending"
_WORKING_CODEC = None


def open_writer(path, fps, size):
    """VideoWriter yang bisa diputar di browser tanpa error berulang.

    Di Windows, OpenCV MSMF + H.264 (avc1) dicoba dulu agar tidak memicu
    error FFmpeg/libopenh264, lalu fallback ke vp09 / mp4v. Codec yang
    berhasil di-cache untuk pemanggilan berikutnya.
    """
    global _WORKING_CODEC
    w_px, h_px = int(size[0]), int(size[1])
    candidates = []
    if _WORKING_CODEC is not None:
        candidates.append(_WORKING_CODEC)
    if os.name == "nt":
        candidates.extend([
            (cv2.CAP_MSMF, "avc1"),
            (cv2.CAP_ANY, "mp4v"),
            (cv2.CAP_ANY, "vp09"),
        ])
    else:
        candidates.extend([
            (cv2.CAP_ANY, "avc1"),
            (cv2.CAP_ANY, "vp09"),
            (cv2.CAP_ANY, "mp4v"),
        ])

    seen = set()
    for api, fourcc in candidates:
        key = (api, fourcc)
        if key in seen:
            continue
        seen.add(key)
        w = cv2.VideoWriter(str(path), api, cv2.VideoWriter_fourcc(*fourcc), fps, (w_px, h_px))
        if w.isOpened():
            _WORKING_CODEC = key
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


def _base_meta(source, crime, raw_crime, share, peak, threshold, class_probs, timeline, trigger_source="vadclip"):
    gprobs = group_probabilities(class_probs)
    return {
        "status": "pending",
        "verified_label": None,      # isi nanti: "pelaku" / "bukan_pelaku"
        "verified_by": None,
        "verified_at": None,
        "notes": "",
        "source": source,
        "trigger_source": trigger_source,
        "predicted_class": crime,
        "predicted_class_id": label_id(crime),
        "predicted_raw_class": raw_crime,
        "predicted_class_share": round(share, 4),
        "peak_score": round(float(peak), 4),
        "threshold": threshold,
        "group_probs": {k: round(float(v), 4) for k, v in gprobs.items()},
        "class_probs": {k: round(float(v), 4) for k, v in zip(LABELS, class_probs)},
        "score_timeline": [round(float(s), 4) for s in timeline],
        "model": "VadCLIP UCF-Crime (4-Group + Zona Pagar + BehaviorGuard)",
    }


# ------------------------------------------------------------- perekam event
class LiveRecorder:
    """Merekam event dari stream (CCTV live atau video upload) + info per ID.

    Frame disimpan sebagai JPEG di ring buffer supaya hemat RAM.
    Event dimulai saat skor ADEGAN >= threshold, pelanggaran Zona Pagar, atau
    perilaku anomali (Running/Loitering/Crowded), dan selesai setelah pemicu
    berhenti selama `post_seconds` (atau mencapai `max_seconds`).
    """

    def __init__(self, source_name, fps, threshold=0.5, pre_seconds=5.0,
                 post_seconds=5.0, max_seconds=60.0, cooldown_seconds=10.0,
                 max_width=1280, events_dir=None, role_fn=None, role_lookback=5.0,
                 active_groups=None, active_classes=None, tracker_name=None,
                 zone_guard=None, behavior_guard=None, max_record_fps=None):
        self.source_name = source_name
        self.events_dir = Path(events_dir) if events_dir else EVENTS_DIR
        self.role_fn = role_fn
        self.role_lookback = role_lookback   # detik sebelum klip ikut dinilai (aksi sering mendahului pemicu)
        raw_grp = active_groups if active_groups is not None else active_classes
        self.active_groups = normalize_active_groups(
            DEFAULT_ACTIVE_GROUPS if raw_grp is None else raw_grp
        )
        self.tracker_name = tracker_name or "YOLO + BoxMOT"
        self.zone_guard = zone_guard
        self.behavior_guard = behavior_guard
        self.fps = fps if fps and 1 < fps <= 120 else 25.0
        if max_record_fps and max_record_fps > 0 and self.fps > float(max_record_fps) * 1.25:
            self.record_stride = max(1, int(math.floor(self.fps / float(max_record_fps) + 0.5)))
        else:
            self.record_stride = 1
        self.record_fps = self.fps / self.record_stride
        self.threshold = threshold
        self.post_frames = max(1, int(round(post_seconds * self.fps)))
        self.max_frames = max(1, int(round(max_seconds * self.fps)))
        self.cooldown_frames = max(0, int(round(cooldown_seconds * self.fps)))
        self.max_width = max_width
        self.pre_frames = max(0, int(round(pre_seconds * self.record_fps)))
        self.buffer = collections.deque(maxlen=max(1, self.pre_frames))
        self._push_count = 0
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

    def _snapshot_rank(self, res, cur_score: float) -> tuple[int, float]:
        """Prioritas kualitas frame snapshot agar selalu menampilkan orang/kotak pelaku bila ada.

        4 = pelanggar Zona Pagar terlihat,
        3 = pelaku perilaku (Running/Loitering) atau kerumunan aktif terlihat,
        2 = suspect_id terlihat di frame,
        1 = minimal ada 1 orang terdeteksi, 0 = 0 orang.
        """
        visible_ids = {p.track_id for p in res.people}
        intr_ids = set(getattr(res, "intrusion_ids", []) or [])
        run_ids = set(getattr(res, "running_ids", []) or [])
        loit_ids = set(getattr(res, "loitering_ids", []) or [])
        is_crowded = bool(getattr(res, "is_crowded", False))
        if intr_ids & visible_ids:
            prio = 4
        elif (run_ids & visible_ids) or (loit_ids & visible_ids) or (is_crowded and visible_ids):
            prio = 3
        elif res.suspect_id is not None and res.suspect_id in visible_ids:
            prio = 2
        elif visible_ids:
            prio = 1
        else:
            prio = 0
        return (prio, float(cur_score))

    def _box_crop_quality(self, box, frame_shape) -> float:
        """Skor kualitas crop tubuh: makin besar & tidak terpotong tepi layar makin baik."""
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
        area = bw * bh
        margin = 4.0
        touches_edge = (x1 <= margin) or (y1 <= margin) or (x2 >= w - margin) or (y2 >= h - margin)
        return area * (0.55 if touches_edge else 1.0)

    def push(self, frame, res):
        """Panggil untuk SETIAP frame dengan FrameResult dari SatpamPipeline."""
        from satpam_pipeline import annotate  # import lokal: hindari import melingkar

        score = res.scene_score if res.new_snippet else None
        vad_hit = score is not None and score >= self.threshold
        zone_hit = bool(getattr(res, "intrusion_ids", None))
        beh_alerts = list(getattr(res, "behavior_alerts", None) or [])
        behavior_hit = bool(beh_alerts)
        hit = vad_hit or zone_hit or behavior_hit

        keep_media = (self._push_count % self.record_stride == 0)
        self._push_count += 1

        if self.cooldown > 0:
            self.cooldown -= 1

        if self.active is None:
            small = None
            if self.pre_frames > 0 and keep_media:
                small = self._shrink(frame)
                ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    self.buffer.append(jpg)
            if hit and self.cooldown == 0:
                if small is None:
                    small = self._shrink(frame)
                self._start(small, res, vad_hit=vad_hit, zone_hit=zone_hit, behavior_hit=behavior_hit)
                self._track_people(res, frame)
                cur_s = float(res.scene_score) if res.scene_score is not None else (
                    1.0 if (zone_hit or behavior_hit) else 0.0
                )
                self.active["snap_rank"] = self._snapshot_rank(res, cur_s)
                self.active["snapshot"] = small.copy()
                self.active["snapshot_annot"] = self._shrink(
                    annotate(frame, res, self.threshold,
                             zone_guard=self.zone_guard, behavior_guard=self.behavior_guard)
                )
            return None

        ev = self.active
        small = None
        if keep_media:
            small = self._shrink(frame)
            ev["writer"].write(small)
        ev["frames"] += 1
        ev["end_s"] = res.time_s
        self._track_people(res, frame)
        if vad_hit:
            ev["triggers"].add("vadclip")
        if zone_hit:
            ev["triggers"].add("fence_roi")
            ev["peak"] = max(ev["peak"], 1.0)
        if behavior_hit:
            ev["triggers"].add("behavior")
            ev["behavior_alerts"].update(beh_alerts)
            ev["peak"] = max(ev["peak"], 1.0)
        if score is not None:
            ev["scores"].append(float(score))
            if res.scene_probs is not None:
                ev["probs"].append(res.scene_probs)
            if score > ev["peak"]:
                ev["peak"] = float(score)

        # Smart Snapshot: selalu pilih frame terbaik saat pelaku/orang benar-benar terlihat
        cur_s = float(res.scene_score) if res.scene_score is not None else (
            1.0 if (zone_hit or behavior_hit) else 0.0
        )
        rank = self._snapshot_rank(res, cur_s)
        if rank > ev["snap_rank"]:
            if small is None:
                small = self._shrink(frame)
            ev["snap_rank"] = rank
            ev["snapshot"] = small.copy()
            ev["snapshot_annot"] = self._shrink(
                annotate(frame, res, self.threshold,
                         zone_guard=self.zone_guard, behavior_guard=self.behavior_guard)
            )

        if hit:
            ev["below"] = 0
        else:
            ev["below"] += 1
        if ev["below"] >= self.post_frames or ev["frames"] >= self.max_frames:
            return self.finish()
        return None

    def _track_people(self, res, frame):
        ev = self.active
        people = ev["people"]
        beh_alerts = getattr(res, "behavior_alerts", None) or []
        if res.suspect_id is not None and (res.new_snippet or getattr(res, "intrusion_ids", None) or beh_alerts):
            ev["votes"][res.suspect_id] += 1
        for tid in getattr(res, "intrusion_ids", []) or []:
            ev["intrusion_votes"][tid] += 1
        for tid in getattr(res, "running_ids", []) or []:
            ev["running_votes"][tid] += 1
        for tid in getattr(res, "loitering_ids", []) or []:
            ev["loitering_votes"][tid] += 1
        if getattr(res, "is_crowded", False):
            ev["max_crowd_count"] = max(ev["max_crowd_count"], int(getattr(res, "crowd_count", 0) or 0))
            for tid in getattr(res, "crowd_ids", []) or []:
                ev["crowd_votes"][tid] += 1

        bst = getattr(res, "behavior_status", None)
        if bst is not None:
            for tid, spd in (bst.speeds or {}).items():
                prev = ev["max_speed_bh"].get(tid)
                if prev is None or spd > prev:
                    ev["max_speed_bh"][tid] = float(spd)
            for tid, dur in (bst.loiter_durations or {}).items():
                prev = ev["max_loiter_s"].get(tid)
                if prev is None or dur > prev:
                    ev["max_loiter_s"][tid] = float(dur)

        for p in res.people:
            e = people.setdefault(p.track_id, {
                "first_seen_s": res.time_s, "max_score": None,
                "probs": [], "crop": None, "best_crop_q": -1.0})
            e["last_seen_s"] = res.time_s

            # Smart Best-Crop: ambil crop tubuh yang paling besar & paling utuh selama event
            q = self._box_crop_quality(p.box, frame.shape)
            if e["crop"] is None or q > e["best_crop_q"] * 1.15:
                e["crop"] = p.crop if p.crop is not None else crop_person(frame, p.box)
                e["best_crop_q"] = q

            if p.score is not None and res.new_snippet:
                if e["max_score"] is None or p.score > e["max_score"]:
                    e["max_score"] = p.score
                if p.probs is not None:
                    e["probs"].append(p.probs)

    def _start(self, frame, res, vad_hit=False, zone_hit=False, behavior_hit=False):
        when = datetime.now()
        h, w = frame.shape[:2]
        tmp = self.events_dir / f"_recording_{when:%Y%m%d_%H%M%S_%f}"
        tmp.mkdir(parents=True, exist_ok=True)
        writer = open_writer(tmp / "clip.mp4", self.record_fps, (w, h))
        n_pre = 0
        for jpg in self.buffer:  # tulis dulu beberapa detik sebelum kejadian
            img = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
            if img is not None and img.shape[:2] == (h, w):
                writer.write(img)
                n_pre += 1
        self.buffer.clear()
        writer.write(frame)
        init_score = float(res.scene_score) if res.scene_score is not None else (
            1.0 if (zone_hit or behavior_hit) else 0.0
        )
        triggers = set()
        if vad_hit:
            triggers.add("vadclip")
        if zone_hit:
            triggers.add("fence_roi")
        if behavior_hit:
            triggers.add("behavior")
        beh_set = set(getattr(res, "behavior_alerts", None) or [])
        self.active = {
            "tmp": tmp, "writer": writer, "when": when, "frames": 1, "below": 0,
            "peak": max(init_score, 1.0 if (zone_hit or behavior_hit) else 0.0),
            "snap_rank": (-1, -1.0),
            "scores": [float(res.scene_score)] if res.scene_score is not None else [],
            "probs": [res.scene_probs] if res.scene_probs is not None else [],
            "people": {}, "votes": collections.Counter(),
            "intrusion_votes": collections.Counter(),
            "running_votes": collections.Counter(),
            "loitering_votes": collections.Counter(),
            "crowd_votes": collections.Counter(),
            "behavior_alerts": beh_set,
            "max_crowd_count": int(getattr(res, "crowd_count", 0) or 0) if getattr(res, "is_crowded", False) else 0,
            "max_speed_bh": {},
            "max_loiter_s": {},
            "triggers": triggers,
            "start_s": max(0.0, res.time_s - n_pre / self.record_fps),
            "trigger_s": res.time_s, "end_s": res.time_s,
        }
        parts = []
        if zone_hit:
            parts.append("ZONA PAGAR")
        if vad_hit:
            parts.append(f"VadCLIP {init_score:.2f}")
        if behavior_hit:
            parts.append("PERILAKU(" + "+".join(label_id(b) for b in getattr(res, "behavior_alerts", [])) + ")")
        src_desc = " + ".join(parts) or f"skor adegan {init_score:.2f}"
        print(f"[EVENT] Mulai merekam ({src_desc})")

    def finish(self):
        from behavior_guard import BEHAVIOR_PRIORITY
        from satpam_pipeline import combine_trigger_source

        ev = self.active
        if ev is None:
            return None
        self.active = None
        self.cooldown = self.cooldown_frames
        ev["writer"].release()

        triggers = ev["triggers"]
        has_zone = "fence_roi" in triggers
        has_vad = "vadclip" in triggers
        has_beh = "behavior" in triggers
        trigger_source = combine_trigger_source(has_vad, has_zone, has_beh) or "vadclip"

        beh_ordered = [b for b in BEHAVIOR_PRIORITY if b in ev["behavior_alerts"]]

        probs = np.array(ev["probs"]) if ev["probs"] else np.eye(len(LABELS))[0:1]
        # Prioritas kelas utama: Zona Pagar > VadCLIP > Behavior (Running > Loitering > Crowded)
        if has_zone:
            crime, share, raw_crime = "Burglary", 1.0, "FenceIntrusion"
        elif has_vad:
            crime, share, raw_crime = top_group(probs, active_groups=self.active_groups)
        elif beh_ordered:
            crime = beh_ordered[0]
            share, raw_crime = 1.0, crime
        else:
            crime, share, raw_crime = top_group(probs, active_groups=self.active_groups)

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
            if e["probs"]:
                p_crime, p_share, _ = top_group(np.array(e["probs"]), active_groups=self.active_groups)
            else:
                p_crime, p_share = (None, 0.0)
            if e["crop"] is not None:
                cv2.imwrite(str(out / f"person_{tid}.jpg"), e["crop"])
            persons.append({
                "track_id": tid,
                "max_score": round(e["max_score"], 4) if e["max_score"] is not None else None,
                "predicted_class": p_crime,
                "predicted_class_share": round(p_share, 4),
                "suspect_votes": ev["votes"].get(tid, 0),
                "intrusion_frames": ev["intrusion_votes"].get(tid, 0),
                "running_frames": ev["running_votes"].get(tid, 0),
                "loitering_frames": ev["loitering_votes"].get(tid, 0),
                "crowd_frames": ev["crowd_votes"].get(tid, 0),
                "max_speed_bh": round(ev["max_speed_bh"][tid], 2) if tid in ev["max_speed_bh"] else None,
                "max_loiter_s": round(ev["max_loiter_s"][tid], 1) if tid in ev["max_loiter_s"] else None,
                "first_seen_s": round(e["first_seen_s"], 2),
                "last_seen_s": round(e["last_seen_s"], 2),
                "crop": f"person_{tid}.jpg" if e["crop"] is not None else None,
                "role": roles.get(tid),   # None = terlihat terlalu singkat untuk dinilai
            })

        intrusion_ids = [tid for tid, _ in ev["intrusion_votes"].most_common()]
        running_ids = [tid for tid, _ in ev["running_votes"].most_common()]
        loitering_ids = [tid for tid, _ in ev["loitering_votes"].most_common()]
        crowd_ids = [tid for tid, _ in ev["crowd_votes"].most_common()]

        if intrusion_ids:
            # Pelanggar zona pagar dipastikan sebagai pelaku utama
            intr_rank = {tid: i for i, tid in enumerate(intrusion_ids)}
            persons.sort(key=lambda p: (intr_rank.get(p["track_id"], len(intr_rank)), -(p["suspect_votes"])))
            suspect = intrusion_ids[0]
            suspect_method = "fence_roi"
        elif has_vad and roles:
            # Dugaan pelaku dari peran (role_cues.pick_suspects); cadangan perilaku jika belum jelas.
            from role_cues import pick_suspects
            order, suspect = pick_suspects({p["track_id"]: p["role"] for p in persons if p["role"]})
            rank = {tid: i for i, tid in enumerate(order)}
            persons.sort(key=lambda p: rank.get(p["track_id"], len(rank)))
            suspect_method = "role_cues"
            if suspect is None and (running_ids or loitering_ids):
                suspect = running_ids[0] if running_ids else loitering_ids[0]
                suspect_method = "behavior_fallback"
        elif has_beh and not has_vad:
            # Event murni BehaviorGuard: Running > Loitering > Crowded (Crowded murni: suspect = None)
            if running_ids:
                r_rank = {tid: i for i, tid in enumerate(running_ids)}
                persons.sort(key=lambda p: (r_rank.get(p["track_id"], len(r_rank)), -(p["running_frames"])))
                suspect = running_ids[0]
                suspect_method = "behavior_running"
            elif loitering_ids:
                l_rank = {tid: i for i, tid in enumerate(loitering_ids)}
                persons.sort(key=lambda p: (l_rank.get(p["track_id"], len(l_rank)), -(p["loitering_frames"])))
                suspect = loitering_ids[0]
                suspect_method = "behavior_loitering"
            else:
                persons.sort(key=lambda p: (p["crowd_frames"], p["track_id"]), reverse=True)
                suspect = None
                suspect_method = "behavior_crowd"
        elif roles:
            from role_cues import pick_suspects
            order, suspect = pick_suspects({p["track_id"]: p["role"] for p in persons if p["role"]})
            rank = {tid: i for i, tid in enumerate(order)}
            persons.sort(key=lambda p: rank.get(p["track_id"], len(rank)))
            suspect_method = "role_cues"
        else:
            # Cadangan tanpa role_fn: ID yang paling sering dicurigai, lalu skor per ID.
            persons.sort(key=lambda p: (p["suspect_votes"], p["max_score"] or -1), reverse=True)
            suspect = None
            if persons and (persons[0]["suspect_votes"] > 0 or persons[0]["max_score"] is not None):
                suspect = persons[0]["track_id"]
            suspect_method = "vadclip_votes"

        meta = _base_meta(self.source_name, crime, raw_crime, share, ev["peak"],
                          self.threshold, probs.mean(axis=0), ev["scores"],
                          trigger_source=trigger_source)
        meta.update({
            "detected_at": ev["when"].isoformat(timespec="seconds"),
            "duration_s": round(ev["frames"] / self.fps, 1),
            "stream_time_start_s": round(ev["start_s"], 2),
            "stream_time_trigger_s": round(ev["trigger_s"], 2),
            "stream_time_end_s": round(ev["end_s"], 2),
            "triggers": sorted(triggers),
            "behavior_alerts": beh_ordered,
            "suspect_track_id": suspect,
            "intrusion_track_ids": intrusion_ids,
            "running_track_ids": running_ids,
            "loitering_track_ids": loitering_ids,
            "crowd_track_ids": crowd_ids,
            "max_crowd_count": ev["max_crowd_count"],
            "persons": persons,
            "true_suspect_track_id": None,   # diisi validator di label_app
            "tracker": self.tracker_name,
            "active_groups": self.active_groups,
            "suspect_method": suspect_method,
        })
        _write_meta(out, meta)
        self.saved.append(out)
        who = f"ID {suspect}" if suspect is not None else "belum jelas"
        print(f"[EVENT] Disimpan: {out}  ({label_id(crime)} [{trigger_source}], puncak {ev['peak']:.2f}, pelaku? {who})")
        return out


