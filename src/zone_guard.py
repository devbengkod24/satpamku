"""Zona Pagar (Polygon ROI) untuk deteksi akurat orang masuk area terlarang.

Dirancang siap untuk multi-cam:
- Koordinat poligon disimpan ternormalisasi [0.0..1.0] agar independen terhadap
  resolusi stream (substream 360p vs mainstream 1080p vs frame yang di-resize).
- Titik uji memakai posisi kaki (bottom-center kotak YOLO), bukan tengah badan,
  sehingga orang di luar pagar yang kepalanya tumpang tindih secara perspektif
  tidak memicu false alarm.
- Dilengkapi timer dwell_seconds (default 0,5 dtk) untuk menyaring glitch 1 frame
  serta opsi jadwal jam aktif (mis. 22:00-06:00) untuk CCTV live.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from vad_engine import REPO_ROOT

ZONES_DIR = REPO_ROOT / "configs" / "zones"


def _safe_zone_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "").strip())[:50] or "zona_pagar"


def parse_hours(spec: str | None) -> tuple[int, int] | None:
    """Ubah string jadwal 'HH:MM-HH:MM' menjadi (menit_mulai, menit_selesai).

    Mengembalikan None bila kosong (artinya aktif 24 jam).
    Mendukung rentang lintas tengah malam, mis. '22:00-06:00'.
    """
    if not spec or not str(spec).strip():
        return None
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*", str(spec))
    if not m:
        raise ValueError(f"Format jam zona tidak valid: {spec!r}. Gunakan format HH:MM-HH:MM (mis. 22:00-06:00).")
    h1, m1, h2, m2 = (int(v) for v in m.groups())
    if not (0 <= h1 <= 23 and 0 <= m1 <= 59 and 0 <= h2 <= 23 and 0 <= m2 <= 59):
        raise ValueError(f"Nilai jam/menit di luar rentang pada {spec!r}.")
    return h1 * 60 + m1, h2 * 60 + m2


def is_within_hours(spec: str | None, now: datetime | None = None) -> bool:
    """True bila waktu saat ini berada di dalam jadwal aktif (atau jadwal 24 jam)."""
    parsed = parse_hours(spec)
    if parsed is None:
        return True
    start_m, end_m = parsed
    if start_m == end_m:
        return True
    t = now or datetime.now()
    cur_m = t.hour * 60 + t.minute
    if start_m < end_m:
        return start_m <= cur_m < end_m
    # Lintas tengah malam (mis. 22:00 - 06:00)
    return cur_m >= start_m or cur_m < end_m


def _normalize_points(points) -> list[list[float]]:
    out = []
    for pt in points or []:
        if len(pt) != 2:
            continue
        x = float(np.clip(float(pt[0]), 0.0, 1.0))
        y = float(np.clip(float(pt[1]), 0.0, 1.0))
        out.append([round(x, 5), round(y, 5)])
    return out


class ZoneGuard:
    """Penjaga poligon area pagar berbasis track YOLO/BoxMOT."""

    def __init__(
        self,
        polygon_norm=None,
        dwell_seconds: float = 0.5,
        active_hours: str | None = None,
        min_box_height_ratio: float = 0.04,
        name: str = "Zona Pagar",
        enforce_schedule: bool = True,
        grace_seconds: float = 0.35,
    ):
        self.polygon_norm = _normalize_points(polygon_norm)
        self.dwell_seconds = max(0.0, float(dwell_seconds))
        self.active_hours = active_hours.strip() if isinstance(active_hours, str) and active_hours.strip() else None
        if self.active_hours is not None:
            parse_hours(self.active_hours)  # validasi sejak awal
        self.min_box_height_ratio = float(min_box_height_ratio)
        self.name = name or "Zona Pagar"
        self.enforce_schedule = bool(enforce_schedule)
        self.grace_seconds = max(0.0, float(grace_seconds))
        self._entered_at: dict[int, float] = {}
        self._last_inside_at: dict[int, float] = {}

    @property
    def enabled(self) -> bool:
        return len(self.polygon_norm) >= 3

    def is_armed(self, now: datetime | None = None) -> bool:
        if not self.enabled:
            return False
        if not self.enforce_schedule:
            return True
        return is_within_hours(self.active_hours, now)

    def reset(self):
        self._entered_at.clear()
        self._last_inside_at.clear()

    def merge_id(self, old_id: int, new_id: int) -> None:
        """Pindahkan timer dwell saat Layer 2 Re-ID menyatukan ID tentatif ke ID lama."""
        if old_id == new_id:
            return
        old_enter = self._entered_at.pop(old_id, None)
        old_last = self._last_inside_at.pop(old_id, None)
        if old_enter is not None:
            prev_enter = self._entered_at.get(new_id)
            self._entered_at[new_id] = min(prev_enter, old_enter) if prev_enter is not None else old_enter
        if old_last is not None:
            prev_last = self._last_inside_at.get(new_id)
            self._last_inside_at[new_id] = max(prev_last, old_last) if prev_last is not None else old_last

    def pixel_polygon(self, frame_shape) -> np.ndarray:
        h, w = frame_shape[:2]
        pts = [[int(round(x * w)), int(round(y * h))] for x, y in self.polygon_norm]
        return np.array(pts, dtype=np.int32)

    def update(self, people, frame_shape, time_s: float, now: datetime | None = None) -> tuple[list[int], list[int]]:
        """Periksa daftar Person pada frame saat ini.

        Mengembalikan (triggered_ids, inside_ids):
        - triggered_ids: track_id yang sudah berada di dalam zona >= dwell_seconds
          saat jadwal aktif.
        - inside_ids: semua track_id yang titik kakinya sedang berada di dalam poligon.
        """
        if not self.enabled:
            return [], []

        armed = self.is_armed(now)
        h, w = frame_shape[:2]
        poly = self.pixel_polygon(frame_shape)

        inside_ids: list[int] = []
        triggered_ids: list[int] = []
        seen_inside: set[int] = set()

        for p in people:
            x1, y1, x2, y2 = p.box
            bh = y2 - y1
            if h > 0 and (bh / h) < self.min_box_height_ratio:
                continue
            foot = (float((x1 + x2) * 0.5), float(y2))
            if cv2.pointPolygonTest(poly, foot, False) >= 0:
                tid = p.track_id
                inside_ids.append(tid)
                seen_inside.add(tid)
                if tid not in self._entered_at:
                    self._entered_at[tid] = time_s
                self._last_inside_at[tid] = time_s
                if armed and (time_s - self._entered_at[tid]) >= self.dwell_seconds:
                    triggered_ids.append(tid)

        # Bersihkan track yang sudah keluar lebih lama dari grace_seconds
        stale = [
            tid for tid, last_t in self._last_inside_at.items()
            if tid not in seen_inside and (time_s - last_t) > self.grace_seconds
        ]
        for tid in stale:
            self._entered_at.pop(tid, None)
            self._last_inside_at.pop(tid, None)

        return triggered_ids, inside_ids

    def draw(self, frame_bgr: np.ndarray, triggered: bool = False, armed: bool | None = None) -> np.ndarray:
        """Gambar poligon zona pagar transparan langsung pada frame BGR."""
        if not self.enabled:
            return frame_bgr
        if armed is None:
            armed = self.is_armed()

        poly = self.pixel_polygon(frame_bgr.shape)
        if triggered:
            color = (0, 0, 255)      # merah terang: pelanggaran pagar!
            alpha = 0.28
            tag = f"{self.name.upper()} - PELANGGARAN!"
        elif armed:
            color = (0, 215, 255)    # kuning-oranye: zona aktif memantau
            alpha = 0.16
            tag = f"{self.name} ({self.active_hours or '24 jam'})"
        else:
            color = (160, 160, 160)  # abu-abu: di luar jam jadwal
            alpha = 0.10
            tag = f"{self.name} (nonaktif di luar {self.active_hours})"

        overlay = frame_bgr.copy()
        cv2.fillPoly(overlay, [poly], color)
        cv2.addWeighted(overlay, alpha, frame_bgr, 1.0 - alpha, 0, dst=frame_bgr)
        cv2.polylines(frame_bgr, [poly], isClosed=True, color=color, thickness=3 if triggered else 2)

        tx, ty = int(poly[:, 0].min()), max(24, int(poly[:, 1].min()) - 8)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame_bgr, (tx, max(0, ty - th - 6)), (tx + tw + 8, ty + 4), color, -1)
        txt_color = (255, 255, 255) if triggered else (0, 0, 0)
        cv2.putText(frame_bgr, tag, (tx + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, txt_color, 2)
        return frame_bgr


def draw_preview(frame_bgr: np.ndarray, points_norm) -> np.ndarray:
    """Gambar preview interaktif poligon titik-titik pagar untuk UI web."""
    vis = frame_bgr.copy()
    pts_norm = _normalize_points(points_norm)
    if not pts_norm:
        return vis
    h, w = vis.shape[:2]
    pts = np.array([[int(round(x * w)), int(round(y * h))] for x, y in pts_norm], dtype=np.int32)

    if len(pts) >= 3:
        overlay = vis.copy()
        cv2.fillPoly(overlay, [pts], (0, 0, 255))
        cv2.addWeighted(overlay, 0.22, vis, 0.78, 0, dst=vis)
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 215, 255), thickness=2)
    elif len(pts) == 2:
        cv2.line(vis, tuple(pts[0]), tuple(pts[1]), (0, 215, 255), 2)

    for idx, (px, py) in enumerate(pts, 1):
        cv2.circle(vis, (int(px), int(py)), 6, (0, 0, 255), -1)
        cv2.circle(vis, (int(px), int(py)), 6, (255, 255, 255), 2)
        cv2.putText(vis, str(idx), (int(px) + 8, int(py) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return vis


def save_zone(
    name_or_path,
    polygon_norm,
    dwell_seconds: float = 0.5,
    active_hours: str | None = None,
    min_box_height_ratio: float = 0.04,
) -> Path:
    """Simpan konfigurasi zona pagar ke file JSON."""
    pts = _normalize_points(polygon_norm)
    if len(pts) < 3:
        raise ValueError("Zona pagar butuh minimal 3 titik sudut.")
    if active_hours:
        parse_hours(active_hours)

    p = Path(name_or_path)
    if p.suffix.lower() != ".json":
        ZONES_DIR.mkdir(parents=True, exist_ok=True)
        name = str(name_or_path).strip() or "zona_pagar"
        p = ZONES_DIR / f"{_safe_zone_name(name)}.json"
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        name = p.stem

    data = {
        "name": name,
        "polygon_norm": pts,
        "dwell_seconds": round(float(dwell_seconds), 2),
        "active_hours": active_hours.strip() if isinstance(active_hours, str) and active_hours.strip() else None,
        "min_box_height_ratio": round(float(min_box_height_ratio), 4),
    }
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def load_zone(
    path_or_name,
    *,
    dwell_seconds: float | None = None,
    active_hours: str | None = None,
    enforce_schedule: bool = True,
) -> ZoneGuard:
    """Muat konfigurasi zona pagar dari file JSON (atau nama preset di configs/zones/)."""
    p = Path(path_or_name)
    if not p.is_file() and (ZONES_DIR / f"{p.stem}.json").is_file():
        p = ZONES_DIR / f"{p.stem}.json"
    if not p.is_file():
        raise FileNotFoundError(f"File zona pagar tidak ditemukan: {path_or_name}")
    data = json.loads(p.read_text(encoding="utf-8"))
    return ZoneGuard(
        polygon_norm=data.get("polygon_norm") or [],
        dwell_seconds=data.get("dwell_seconds", 0.5) if dwell_seconds is None else dwell_seconds,
        active_hours=data.get("active_hours") if active_hours is None else active_hours,
        min_box_height_ratio=data.get("min_box_height_ratio", 0.04),
        name=data.get("name") or p.stem,
        enforce_schedule=enforce_schedule,
    )


def list_saved_zones() -> list[str]:
    """Daftar nama file zona tersimpan di configs/zones/."""
    if not ZONES_DIR.is_dir():
        return []
    return sorted(p.name for p in ZONES_DIR.glob("*.json"))
