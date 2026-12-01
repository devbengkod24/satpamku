"""Deteksi perilaku anomali berbasis lintasan & kepadatan (Loitering, Running, Crowded).

Dirancang native untuk arsitektur Satpamku (CPU 4-8 FPS maupun GPU 30 FPS):
- Scale-invariant & FPS-invariant: kecepatan (Running) dan radius (Loitering /
  proximity Crowded) diukur dalam satuan tinggi badan (body-height) dengan
  timestamp nyata `time_s`, bukan piksel/frame.
- Anti-jitter & anti-false-alarm:
  - Running memerlukan sustain minimal (default 0,5 dtk) dan menyaring lonjakan
    tinggi bbox akibat oklusi/terpotong.
  - Loitering adaptif: jika poligon Zona Pantau aktif -> menghitung durasi kaki
    di dalam poligon (menangkap diam maupun mondar-mandir); jika seluruh frame ->
    radius relatif <= 2,5x tinggi badan + grace period + Re-ID `merge_id()`.
  - Crowded memerlukan dwell minimal (default 2,0 dtk) dan mendukung opsi
    proximity clustering ("kerumunan rapat saja") agar orang yang tersebar jauh
    tidak memicu false alarm.
- Aman untuk CCTV live 24/7: pembersihan state otomatis (tanpa memory leak)
  dan dukungan jadwal jam aktif `HH:MM-HH:MM` (termasuk lintas tengah malam).
"""

from __future__ import annotations

import collections
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from vad_engine import REPO_ROOT
from zone_guard import (
    _normalize_points,
    _safe_zone_name,
    is_within_hours,
    parse_hours,
)

BEHAVIOR_ZONES_DIR = REPO_ROOT / "configs" / "behavior_zones"

# Urutan prioritas kelas perilaku ketika beberapa perilaku terjadi bersamaan.
BEHAVIOR_PRIORITY = ("Running", "Loitering", "Crowded")
BEHAVIOR_LABELS_ID = {
    "Running": "Berlari Cepat",
    "Loitering": "Berlama-lama",
    "Crowded": "Kerumunan",
}


@dataclass
class BehaviorStatus:
    """Hasil evaluasi BehaviorGuard pada satu frame."""

    running_ids: list[int] = field(default_factory=list)
    loitering_ids: list[int] = field(default_factory=list)
    crowd_ids: list[int] = field(default_factory=list)
    crowd_count: int = 0
    is_crowded: bool = False
    active_alerts: list[str] = field(default_factory=list)
    speeds: dict[int, float] = field(default_factory=dict)
    loiter_durations: dict[int, float] = field(default_factory=dict)
    primary_alert: str | None = None
    primary_suspect_id: int | None = None

    @property
    def has_alert(self) -> bool:
        return bool(self.active_alerts)

    def copy(self) -> BehaviorStatus:
        return BehaviorStatus(
            running_ids=list(self.running_ids),
            loitering_ids=list(self.loitering_ids),
            crowd_ids=list(self.crowd_ids),
            crowd_count=self.crowd_count,
            is_crowded=self.is_crowded,
            active_alerts=list(self.active_alerts),
            speeds=dict(self.speeds),
            loiter_durations=dict(self.loiter_durations),
            primary_alert=self.primary_alert,
            primary_suspect_id=self.primary_suspect_id,
        )


class BehaviorGuard:
    """Pemantau perilaku Loitering, Running, dan Crowded berbasis track ID."""

    def __init__(
        self,
        *,
        enable_loitering: bool = False,
        enable_running: bool = False,
        enable_crowd: bool = False,
        # Loitering
        loiter_seconds: float = 12.0,
        loiter_radius_bh: float = 2.5,
        loiter_grace_seconds: float = 2.0,
        # Running
        run_speed_bh: float = 1.8,
        run_sustain_seconds: float = 0.5,
        run_window_seconds: float = 0.45,
        run_grace_seconds: float = 0.30,
        max_height_jump_ratio: float = 0.45,
        # Crowded
        crowd_min_people: int = 5,
        crowd_dwell_seconds: float = 2.0,
        crowd_grace_seconds: float = 0.5,
        crowd_cluster_only: bool = False,
        crowd_cluster_radius_bh: float = 2.5,
        # Opsional Zona Pantau (poligon khusus untuk Loitering & Crowded)
        polygon_norm=None,
        name: str = "Zona Pantau",
        # Jadwal & filter kualitas
        active_hours: str | None = None,
        enforce_schedule: bool = True,
        min_box_height_ratio: float = 0.04,
    ):
        self.enable_loitering = bool(enable_loitering)
        self.enable_running = bool(enable_running)
        self.enable_crowd = bool(enable_crowd)

        self.loiter_seconds = max(1.0, float(loiter_seconds))
        self.loiter_radius_bh = max(0.3, float(loiter_radius_bh))
        self.loiter_grace_seconds = max(0.0, float(loiter_grace_seconds))

        self.run_speed_bh = max(0.3, float(run_speed_bh))
        self.run_sustain_seconds = max(0.0, float(run_sustain_seconds))
        self.run_window_seconds = max(0.20, float(run_window_seconds))
        self.run_grace_seconds = max(0.0, float(run_grace_seconds))
        self.max_height_jump_ratio = float(np.clip(float(max_height_jump_ratio), 0.1, 1.0))

        self.crowd_min_people = max(2, int(crowd_min_people))
        self.crowd_dwell_seconds = max(0.0, float(crowd_dwell_seconds))
        self.crowd_grace_seconds = max(0.0, float(crowd_grace_seconds))
        self.crowd_cluster_only = bool(crowd_cluster_only)
        self.crowd_cluster_radius_bh = max(0.5, float(crowd_cluster_radius_bh))

        self.polygon_norm = _normalize_points(polygon_norm)
        self.name = (name or "").strip() or "Zona Pantau"
        self.active_hours = (
            active_hours.strip()
            if isinstance(active_hours, str) and active_hours.strip()
            else None
        )
        if self.active_hours is not None:
            parse_hours(self.active_hours)
        self.enforce_schedule = bool(enforce_schedule)
        self.min_box_height_ratio = max(0.0, float(min_box_height_ratio))

        # State per track ID (dibersihkan berkala agar aman 24/7)
        self._vel_hist: dict[int, collections.deque] = {}      # tid -> deque[(t, cx, cy, h)]
        self._heights: dict[int, collections.deque] = {}       # tid -> deque[h]
        self._run_started_at: dict[int, float] = {}
        self._run_last_fast_at: dict[int, float] = {}

        # Loitering: mode poligon pakai _zone_entered_at; mode full-frame pakai _anchor
        self._zone_entered_at: dict[int, float] = {}
        self._zone_last_in_at: dict[int, float] = {}
        self._anchor: dict[int, tuple[float, float, float]] = {}   # tid -> (anchor_t, fx, fy)
        self._loiter_last_seen_at: dict[int, float] = {}
        self._last_seen_at: dict[int, float] = {}

        # State kerumunan global/zona
        self._crowd_started_at: float | None = None
        self._crowd_last_met_at: float | None = None
        self._last_status = BehaviorStatus()

    @property
    def enabled(self) -> bool:
        return self.enable_loitering or self.enable_running or self.enable_crowd

    @property
    def has_zone(self) -> bool:
        return len(self.polygon_norm) >= 3

    def is_armed(self, now: datetime | None = None) -> bool:
        if not self.enabled:
            return False
        if not self.enforce_schedule:
            return True
        return is_within_hours(self.active_hours, now)

    def reset(self) -> None:
        self._vel_hist.clear()
        self._heights.clear()
        self._run_started_at.clear()
        self._run_last_fast_at.clear()
        self._zone_entered_at.clear()
        self._zone_last_in_at.clear()
        self._anchor.clear()
        self._loiter_last_seen_at.clear()
        self._last_seen_at.clear()
        self._crowd_started_at = None
        self._crowd_last_met_at = None
        self._last_status = BehaviorStatus()

    def pixel_polygon(self, frame_shape) -> np.ndarray:
        h, w = frame_shape[:2]
        pts = [[int(round(x * w)), int(round(y * h))] for x, y in self.polygon_norm]
        return np.array(pts, dtype=np.int32)

    def merge_id(self, old_id: int, new_id: int) -> None:
        """Satukan timer loitering & riwayat gerak saat Layer 2 Re-ID menggabungkan ID."""
        if old_id == new_id:
            return

        old_vh = self._vel_hist.pop(old_id, None)
        if old_vh:
            merged = sorted(list(self._vel_hist.get(new_id, ())) + list(old_vh), key=lambda x: x[0])
            self._vel_hist[new_id] = collections.deque(merged[-64:], maxlen=64)

        old_hs = self._heights.pop(old_id, None)
        if old_hs:
            dq = self._heights.setdefault(new_id, collections.deque(maxlen=25))
            dq.extend(old_hs)

        old_rs = self._run_started_at.pop(old_id, None)
        if old_rs is not None:
            prev = self._run_started_at.get(new_id)
            self._run_started_at[new_id] = min(prev, old_rs) if prev is not None else old_rs
        old_rf = self._run_last_fast_at.pop(old_id, None)
        if old_rf is not None:
            prev = self._run_last_fast_at.get(new_id)
            self._run_last_fast_at[new_id] = max(prev, old_rf) if prev is not None else old_rf

        old_ze = self._zone_entered_at.pop(old_id, None)
        if old_ze is not None:
            prev = self._zone_entered_at.get(new_id)
            self._zone_entered_at[new_id] = min(prev, old_ze) if prev is not None else old_ze
        old_zl = self._zone_last_in_at.pop(old_id, None)
        if old_zl is not None:
            prev = self._zone_last_in_at.get(new_id)
            self._zone_last_in_at[new_id] = max(prev, old_zl) if prev is not None else old_zl

        old_anc = self._anchor.pop(old_id, None)
        if old_anc is not None:
            prev_anc = self._anchor.get(new_id)
            if prev_anc is None or old_anc[0] < prev_anc[0]:
                self._anchor[new_id] = old_anc
        old_ll = self._loiter_last_seen_at.pop(old_id, None)
        if old_ll is not None:
            prev = self._loiter_last_seen_at.get(new_id)
            self._loiter_last_seen_at[new_id] = max(prev, old_ll) if prev is not None else old_ll

        old_seen = self._last_seen_at.pop(old_id, None)
        if old_seen is not None:
            prev = self._last_seen_at.get(new_id)
            self._last_seen_at[new_id] = max(prev, old_seen) if prev is not None else old_seen

    def forget_ids(self, stale_ids) -> None:
        """Hapus state untuk ID yang sudah lama tidak terlihat."""
        for tid in stale_ids:
            self._vel_hist.pop(tid, None)
            self._heights.pop(tid, None)
            self._run_started_at.pop(tid, None)
            self._run_last_fast_at.pop(tid, None)
            self._zone_entered_at.pop(tid, None)
            self._zone_last_in_at.pop(tid, None)
            self._anchor.pop(tid, None)
            self._loiter_last_seen_at.pop(tid, None)
            self._last_seen_at.pop(tid, None)

    def _ref_height(self, tid: int, cur_h: float) -> float:
        hs = self._heights.get(tid)
        if not hs:
            return max(cur_h, 1.0)
        return max(float(np.median(hs)), 1.0)

    def _compute_speed_bh(self, tid: int, time_s: float, cx: float, cy: float, bh: float) -> tuple[float, bool]:
        """Hitung kecepatan dalam body_height/detik. Kembalikan (speed, is_glitch)."""
        dq = self._vel_hist.setdefault(tid, collections.deque(maxlen=64))
        # Hindari sampel duplikat dengan timestamp sama
        if dq and time_s <= dq[-1][0]:
            return 0.0, False
        dq.append((time_s, cx, cy, bh))

        if len(dq) < 2:
            return 0.0, False

        min_dt = 0.18
        max_dt = max(1.5, self.run_window_seconds * 3.0)

        # Cari sampel referensi yang paling mendekati `time_s - run_window_seconds`
        # dengan syarat dt >= min_dt dan dt <= max_dt.
        ref_sample = None
        best_err = float("inf")
        for s_t, s_cx, s_cy, s_h in dq:
            dt = time_s - s_t
            if dt < min_dt or dt > max_dt:
                continue
            err = abs(dt - self.run_window_seconds)
            if err < best_err:
                best_err = err
                ref_sample = (s_t, s_cx, s_cy, s_h)

        if ref_sample is None:
            return 0.0, False

        t0, x0, y0, h0 = ref_sample
        dt = time_s - t0
        if dt <= 1e-6:
            return 0.0, False

        # Anti-jitter: lonjakan tinggi bbox mendadak (mis. kaki baru muncul/tertutup)
        # jangan langsung dianggap berlari.
        h_max = max(h0, bh, 1.0)
        if abs(bh - h0) / h_max > self.max_height_jump_ratio:
            return 0.0, True

        ref_h = self._ref_height(tid, bh)
        dist = float(np.hypot(cx - x0, cy - y0))
        speed_bh = (dist / dt) / ref_h
        return speed_bh, False

    def _evaluate_crowd_cluster(self, candidates: list[tuple[int, float, float, float]]) -> tuple[int, list[int]]:
        """Connected-components clustering berbasis jarak relatif tinggi badan."""
        n = len(candidates)
        if n == 0:
            return 0, []
        if not self.crowd_cluster_only:
            return n, [c[0] for c in candidates]

        adj: list[list[int]] = [[] for _ in range(n)]
        for i in range(n):
            _, x1, y1, h1 = candidates[i]
            for j in range(i + 1, n):
                _, x2, y2, h2 = candidates[j]
                avg_h = max(0.5 * (h1 + h2), 1.0)
                dist_bh = float(np.hypot(x2 - x1, y2 - y1)) / avg_h
                if dist_bh <= self.crowd_cluster_radius_bh:
                    adj[i].append(j)
                    adj[j].append(i)

        visited = [False] * n
        best_size = 0
        qualifying_ids: list[int] = []
        largest_ids: list[int] = []

        for start in range(n):
            if visited[start]:
                continue
            comp = []
            stack = [start]
            visited[start] = True
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        stack.append(v)
            if len(comp) > best_size:
                best_size = len(comp)
                largest_ids = [candidates[idx][0] for idx in comp]
            if len(comp) >= self.crowd_min_people:
                qualifying_ids.extend(candidates[idx][0] for idx in comp)

        if qualifying_ids:
            return best_size, qualifying_ids
        return best_size, largest_ids

    def _prune_stale(self, time_s: float, seen_now: set[int]) -> None:
        # Bersihkan timer running yang sudah melewati grace period
        for tid in list(self._run_last_fast_at):
            if (time_s - self._run_last_fast_at[tid]) > self.run_grace_seconds:
                self._run_started_at.pop(tid, None)
                self._run_last_fast_at.pop(tid, None)

        # Bersihkan timer loitering (poligon & full-frame) yang melewati grace period
        for tid in list(self._zone_last_in_at):
            if (time_s - self._zone_last_in_at[tid]) > self.loiter_grace_seconds:
                self._zone_entered_at.pop(tid, None)
                self._zone_last_in_at.pop(tid, None)

        for tid in list(self._loiter_last_seen_at):
            if tid not in seen_now and (time_s - self._loiter_last_seen_at[tid]) > self.loiter_grace_seconds:
                self._anchor.pop(tid, None)
                self._loiter_last_seen_at.pop(tid, None)

        # Pembersihan state jangka panjang agar RAM stabil 24/7
        hard_ttl = max(self.loiter_grace_seconds + 15.0, 30.0)
        stale = [
            tid for tid, last_t in self._last_seen_at.items()
            if tid not in seen_now and (time_s - last_t) > hard_ttl
        ]
        if stale:
            self.forget_ids(stale)

    def update(
        self,
        people,
        frame_shape,
        time_s: float,
        *,
        is_det_frame: bool = True,
        now: datetime | None = None,
    ) -> BehaviorStatus:
        """Evaluasi perilaku seluruh Person pada frame saat ini.

        Pada frame non-deteksi (`is_det_frame=False`, saat CPU memakai det_stride > 1),
        mengembalikan status terakhir tanpa mencemari buffer kecepatan dengan kotak duplikat.
        """
        if not self.enabled:
            self._last_status = BehaviorStatus()
            return self._last_status

        if not is_det_frame:
            return self._last_status.copy()

        armed = self.is_armed(now)
        h, w = frame_shape[:2]
        poly = self.pixel_polygon(frame_shape) if self.has_zone else None

        running_ids: list[int] = []
        loitering_ids: list[int] = []
        speeds: dict[int, float] = {}
        loiter_durations: dict[int, float] = {}
        crowd_candidates: list[tuple[int, float, float, float]] = []
        seen_now: set[int] = set()

        for p in people:
            x1, y1, x2, y2 = p.box
            bh = float(y2 - y1)
            if bh <= 1.0 or (h > 0 and (bh / h) < self.min_box_height_ratio):
                continue

            tid = int(p.track_id)
            seen_now.add(tid)
            self._last_seen_at[tid] = time_s
            self._heights.setdefault(tid, collections.deque(maxlen=25)).append(bh)
            ref_h = self._ref_height(tid, bh)

            cx = float((x1 + x2) * 0.5)
            cy = float((y1 + y2) * 0.5)
            fx, fy = cx, float(y2)  # titik kaki (bottom-center)

            in_zone = True
            if poly is not None:
                in_zone = cv2.pointPolygonTest(poly, (fx, fy), False) >= 0

            # 1. RUNNING (selalu pantau seluruh frame, scale-invariant BH/detik + sustain)
            if self.enable_running:
                spd, is_glitch = self._compute_speed_bh(tid, time_s, cx, cy, bh)
                speeds[tid] = round(spd, 3)
                if not is_glitch:
                    if spd >= self.run_speed_bh:
                        if tid not in self._run_started_at:
                            self._run_started_at[tid] = time_s
                        self._run_last_fast_at[tid] = time_s
                        if armed and (time_s - self._run_started_at[tid]) >= self.run_sustain_seconds:
                            running_ids.append(tid)
                    elif tid in self._run_last_fast_at:
                        if (time_s - self._run_last_fast_at[tid]) <= self.run_grace_seconds:
                            if armed and (time_s - self._run_started_at[tid]) >= self.run_sustain_seconds:
                                running_ids.append(tid)
                        else:
                            self._run_started_at.pop(tid, None)
                            self._run_last_fast_at.pop(tid, None)

            # 2. LOITERING (adaptif: poligon Zona Pantau vs radius relatif tinggi badan)
            if self.enable_loitering:
                if poly is not None:
                    if in_zone:
                        if tid not in self._zone_entered_at:
                            self._zone_entered_at[tid] = time_s
                        self._zone_last_in_at[tid] = time_s
                        dur = time_s - self._zone_entered_at[tid]
                        loiter_durations[tid] = round(dur, 2)
                        if armed and dur >= self.loiter_seconds:
                            loitering_ids.append(tid)
                    elif tid in self._zone_last_in_at:
                        if (time_s - self._zone_last_in_at[tid]) > self.loiter_grace_seconds:
                            self._zone_entered_at.pop(tid, None)
                            self._zone_last_in_at.pop(tid, None)
                else:
                    self._loiter_last_seen_at[tid] = time_s
                    anc = self._anchor.get(tid)
                    if anc is None:
                        self._anchor[tid] = (time_s, fx, fy)
                        dur = 0.0
                    else:
                        anc_t, anc_x, anc_y = anc
                        dist_bh = float(np.hypot(fx - anc_x, fy - anc_y)) / ref_h
                        if dist_bh > self.loiter_radius_bh:
                            self._anchor[tid] = (time_s, fx, fy)
                            dur = 0.0
                        else:
                            dur = time_s - anc_t
                    loiter_durations[tid] = round(dur, 2)
                    if armed and dur >= self.loiter_seconds:
                        loitering_ids.append(tid)

            # 3. Kandidat CROWDED (di dalam Zona Pantau jika ada, atau seluruh frame)
            if self.enable_crowd and in_zone:
                crowd_candidates.append((tid, fx, fy, ref_h))

        # Evaluasi CROWDED dengan dwell + grace period
        crowd_count = 0
        crowd_ids: list[int] = []
        is_crowded = False
        if self.enable_crowd:
            crowd_count, crowd_ids = self._evaluate_crowd_cluster(crowd_candidates)
            if crowd_count >= self.crowd_min_people:
                if self._crowd_started_at is None:
                    self._crowd_started_at = time_s
                self._crowd_last_met_at = time_s
                if armed and (time_s - self._crowd_started_at) >= self.crowd_dwell_seconds:
                    is_crowded = True
            elif self._crowd_last_met_at is not None:
                if (time_s - self._crowd_last_met_at) <= self.crowd_grace_seconds:
                    if armed and self._crowd_started_at is not None and (time_s - self._crowd_started_at) >= self.crowd_dwell_seconds:
                        is_crowded = True
                else:
                    self._crowd_started_at = None
                    self._crowd_last_met_at = None

        self._prune_stale(time_s, seen_now)

        if not armed:
            running_ids.clear()
            loitering_ids.clear()
            is_crowded = False

        # Urutkan ID secara deterministik (paling cepat / paling lama di depan)
        running_ids.sort(key=lambda t: (-speeds.get(t, 0.0), t))
        loitering_ids.sort(key=lambda t: (-loiter_durations.get(t, 0.0), t))

        active_alerts: list[str] = []
        if running_ids:
            active_alerts.append("Running")
        if loitering_ids:
            active_alerts.append("Loitering")
        if is_crowded:
            active_alerts.append("Crowded")

        primary_alert = active_alerts[0] if active_alerts else None
        if primary_alert == "Running":
            primary_suspect = running_ids[0]
        elif primary_alert == "Loitering":
            primary_suspect = loitering_ids[0]
        else:
            primary_suspect = None  # Crowded murni tidak menunjuk 1 pelaku tunggal

        self._last_status = BehaviorStatus(
            running_ids=running_ids,
            loitering_ids=loitering_ids,
            crowd_ids=crowd_ids if is_crowded else [],
            crowd_count=crowd_count,
            is_crowded=is_crowded,
            active_alerts=active_alerts,
            speeds=speeds,
            loiter_durations=loiter_durations,
            primary_alert=primary_alert,
            primary_suspect_id=primary_suspect,
        )
        return self._last_status.copy()

    def draw(
        self,
        frame_bgr: np.ndarray,
        status: BehaviorStatus | None = None,
        armed: bool | None = None,
    ) -> np.ndarray:
        """Gambar poligon Zona Pantau (jika ada) dan badge kerumunan pada frame BGR."""
        if not self.enabled:
            return frame_bgr
        if armed is None:
            armed = self.is_armed()
        st = status or self._last_status

        if self.has_zone:
            poly = self.pixel_polygon(frame_bgr.shape)
            zone_triggered = bool(st.loitering_ids) or st.is_crowded
            if zone_triggered:
                color = (230, 60, 210)   # magenta-ungu: perilaku terdeteksi di Zona Pantau
                alpha = 0.24
                tag = f"{self.name.upper()} - PERINGATAN!"
            elif armed:
                color = (235, 165, 40)   # biru-sian: Zona Pantau aktif
                alpha = 0.14
                tag = f"{self.name} ({self.active_hours or '24 jam'})"
            else:
                color = (150, 150, 150)
                alpha = 0.08
                tag = f"{self.name} (nonaktif di luar {self.active_hours})"

            overlay = frame_bgr.copy()
            cv2.fillPoly(overlay, [poly], color)
            cv2.addWeighted(overlay, alpha, frame_bgr, 1.0 - alpha, 0, dst=frame_bgr)
            cv2.polylines(frame_bgr, [poly], isClosed=True, color=color, thickness=3 if zone_triggered else 2)

            tx, ty = int(poly[:, 0].min()), max(24, int(poly[:, 1].min()) - 8)
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(frame_bgr, (tx, max(0, ty - th - 6)), (tx + tw + 8, ty + 4), color, -1)
            txt_color = (255, 255, 255) if zone_triggered else (0, 0, 0)
            cv2.putText(frame_bgr, tag, (tx + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, txt_color, 2)

        if st.is_crowded:
            badge = f"KERUMUNAN: {st.crowd_count} orang"
            if self.crowd_cluster_only:
                badge += " (rapat)"
            (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(frame_bgr, (12, 12), (24 + tw, 22 + th), (190, 40, 180), -1)
            cv2.putText(frame_bgr, badge, (18, 17 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        return frame_bgr


def save_behavior_zone(
    name_or_path,
    polygon_norm,
    *,
    active_hours: str | None = None,
    loiter_seconds: float | None = None,
    crowd_min_people: int | None = None,
) -> Path:
    """Simpan konfigurasi poligon Zona Pantau Perilaku ke file JSON."""
    pts = _normalize_points(polygon_norm)
    if len(pts) < 3:
        raise ValueError("Zona Pantau butuh minimal 3 titik sudut.")
    if active_hours:
        parse_hours(active_hours)

    p = Path(name_or_path)
    if p.suffix.lower() != ".json":
        BEHAVIOR_ZONES_DIR.mkdir(parents=True, exist_ok=True)
        name = str(name_or_path).strip() or "zona_pantau"
        p = BEHAVIOR_ZONES_DIR / f"{_safe_zone_name(name)}.json"
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        name = p.stem

    data = {
        "name": name,
        "polygon_norm": pts,
        "active_hours": active_hours.strip() if isinstance(active_hours, str) and active_hours.strip() else None,
    }
    if loiter_seconds is not None:
        data["loiter_seconds"] = round(float(loiter_seconds), 1)
    if crowd_min_people is not None:
        data["crowd_min_people"] = int(crowd_min_people)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def load_behavior_zone(path_or_name) -> dict:
    """Muat konfigurasi Zona Pantau Perilaku dari file JSON (atau preset di configs/behavior_zones/)."""
    p = Path(path_or_name)
    if not p.is_file() and (BEHAVIOR_ZONES_DIR / f"{p.stem}.json").is_file():
        p = BEHAVIOR_ZONES_DIR / f"{p.stem}.json"
    if not p.is_file():
        raise FileNotFoundError(f"File Zona Pantau tidak ditemukan: {path_or_name}")
    data = json.loads(p.read_text(encoding="utf-8"))
    return {
        "name": data.get("name") or p.stem,
        "polygon_norm": _normalize_points(data.get("polygon_norm") or []),
        "active_hours": data.get("active_hours") or None,
        "loiter_seconds": data.get("loiter_seconds"),
        "crowd_min_people": data.get("crowd_min_people"),
    }


def list_saved_behavior_zones() -> list[str]:
    """Daftar nama file preset Zona Pantau di configs/behavior_zones/."""
    if not BEHAVIOR_ZONES_DIR.is_dir():
        return []
    return sorted(p.name for p in BEHAVIOR_ZONES_DIR.glob("*.json"))
