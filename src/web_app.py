"""Halaman web untuk menguji video upload: BoxMOT (ID orang) + VadCLIP, GPU 0.

Jalankan:
    python src/web_app.py
lalu buka http://127.0.0.1:7860 di browser.

Video diproses persis seperti CCTV live (frame demi frame), jadi hasil uji di
sini mencerminkan perilaku di kamera sungguhan. Event bisa langsung disimpan
ke events/pending/ untuk divalidasi nanti.
"""

# Pilih GPU (default 0) SEBELUM torch/model di-import.
import gpu_setup
gpu_setup.select_gpu(gpu_setup.gpu_from_argv())

import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from behavior_guard import (
    BEHAVIOR_ZONES_DIR, BehaviorGuard, list_saved_behavior_zones,
    load_behavior_zone, save_behavior_zone,
)
from event_recorder import LiveRecorder, open_writer
from person_tracker import PersonTracker
from role_cues import describe_person, describe_person_human, summarize_event_human
from satpam_pipeline import FrameResult, SatpamPipeline, annotate
from vad_engine import (
    CLASS_GROUPS, DEFAULT_ACTIVE_GROUPS, DEFAULT_MODEL_PATH, GROUP_LABELS_ID,
    REPO_ROOT, VadEngine, analyze_video, filter_grouped_prediction, label_id,
    normalize_active_groups,
)
from zone_guard import (
    ZONES_DIR, ZoneGuard, draw_preview, list_saved_zones, load_zone,
    parse_hours, save_zone,
)

ENGINE = None
DEVICE = None
ARGS = None
TRACKER_CACHE = {}

# Nilai kalibrasi otomatis terbaik (tanpa perlu mengatur slider manual di UI)
AUTO_VAD_THRESHOLD = 0.50       # Ambang skor anomali VadCLIP optimal (UCF-Crime)
AUTO_ZONE_DWELL_S = 0.5         # Anti-glitch 1 frame untuk Zona Pagar
AUTO_LOITER_SECONDS = 12.0      # Durasi diam / mondar-mandir mencurigakan
AUTO_LOITER_RADIUS_BH = 2.5     # Radius gerak relatif tinggi badan (full-frame)
AUTO_RUN_SPEED_BH = 1.8         # Kecepatan berlari relatif tinggi badan / detik
AUTO_RUN_SUSTAIN_S = 0.5        # Sustain minimal anti-jitter bbox
AUTO_CROWD_MIN_PEOPLE = 5       # Jumlah minimal orang untuk kerumunan
AUTO_CROWD_DWELL_S = 2.0        # Durasi minimal anti-papasan sesaat
PASS2_MAX_FPS = 12.0            # Batas FPS Pass 2 agar video 30/50/60 FPS tidak di-decode & JPEG 60x/dtk

GROUP_CHOICES = [
    (f"{GROUP_LABELS_ID[g]} ({' + '.join(CLASS_GROUPS[g])})", g)
    for g in DEFAULT_ACTIVE_GROUPS
]

BEHAVIOR_CHOICES = [
    ("🟨 Berlama-lama (Loitering)", "Loitering"),
    ("🟥 Berlari Cepat (Running)", "Running"),
    ("🟪 Kerumunan (Crowded)", "Crowded"),
]

TRIGGER_LABELS = {
    "vadclip": "VadCLIP",
    "fence_roi": "Zona Pagar",
    "behavior": "Perilaku",
    "both": "VadCLIP + Zona Pagar",
    "fence_roi+behavior": "Zona Pagar + Perilaku",
    "vadclip+behavior": "VadCLIP + Perilaku",
    "all": "Zona Pagar + VadCLIP + Perilaku",
}


def _fmt_time(s):
    s = int(round(s))
    return f"{s // 60:02d}:{s % 60:02d}"


def make_plot(times, scene, id_series, events, threshold, duration_s=1.0):
    fig, ax = plt.subplots(figsize=(10, 3.4), dpi=100)
    if times:
        ax.plot(times, scene, color="#1f77b4", lw=2, label="Skor adegan (4 kategori)")
    top = sorted(id_series.items(), key=lambda kv: max(v for _, v in kv[1]), reverse=True)[:5]
    for tid, pts in top:
        ax.plot([t for t, _ in pts], [v for _, v in pts], lw=1, alpha=0.8, label=f"ID {tid}")
    ax.axhline(threshold, color="#d62728", ls="--", lw=1, label=f"Batas {threshold:.2f}")
    labeled_vad, labeled_zone, labeled_beh = False, False, False
    for m in events:
        src = m.get("trigger_source", "vadclip")
        if src in ("fence_roi", "fence_roi+behavior"):
            lbl = "Event Zona Pagar" if not labeled_zone else None
            labeled_zone = True
            ax.axvspan(m["stream_time_trigger_s"], m["stream_time_end_s"], color="#ff7f0e", alpha=0.22, label=lbl)
        elif src == "behavior":
            lbl = "Event Perilaku" if not labeled_beh else None
            labeled_beh = True
            ax.axvspan(m["stream_time_trigger_s"], m["stream_time_end_s"], color="#9467bd", alpha=0.20, label=lbl)
        else:
            lbl = "Event VadCLIP" if not labeled_vad else None
            labeled_vad = True
            ax.axvspan(m["stream_time_trigger_s"], m["stream_time_end_s"], color="#d62728", alpha=0.14, label=lbl)
    ax.set_ylim(0, 1.02)
    max_t = max(times[-1] if times else 0.0, duration_s, 1e-3)
    ax.set_xlim(0, max_t)
    ax.set_xlabel("Waktu video (detik)")
    ax.set_ylabel("Skor")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


def _get_tracker(eff_track_fps, tracker_type, imgsz, gallery_ttl_seconds, gallery_sim_thresh):
    key = (
        ARGS.det_model,
        ARGS.reid_model,
        ARGS.det_conf,
        tracker_type,
        imgsz,
        round(float(eff_track_fps), 1),
        round(float(gallery_ttl_seconds), 1),
        round(float(gallery_sim_thresh), 3),
        str(DEVICE),
    )
    tracker = TRACKER_CACHE.get(key)
    if tracker is None:
        tracker = PersonTracker(
            fps=eff_track_fps,
            device=DEVICE,
            det_model=ARGS.det_model,
            reid_model=ARGS.reid_model,
            det_conf=ARGS.det_conf,
            imgsz=imgsz,
            tracker_type=tracker_type,
            gallery_ttl_seconds=gallery_ttl_seconds,
            gallery_sim_thresh=gallery_sim_thresh,
            enable_gallery=gallery_ttl_seconds > 0,
        )
        TRACKER_CACHE[key] = tracker
    return tracker


def _fmt_trigger(src: str | None) -> str:
    return TRIGGER_LABELS.get(src or "vadclip", src or "VadCLIP")


def _zone_status_text(pts) -> str:
    n = len(pts or [])
    if n == 0:
        return "Belum ada zona pagar. Klik titik-titik sudut area dalam pagar pada gambar di atas (minimal 3 titik)."
    if n < 3:
        return f"{n} titik dipilih — tambahkan minimal {3 - n} titik lagi agar poligon Zona Pagar aktif."
    return f"✅ Zona Pagar aktif ({n} titik sudut). Orang dengan kaki di dalam area merah akan memicu Pembobolan."


def _read_first_frame(video_path):
    if not video_path:
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def _render_zone_rgb(frame_bgr, pts):
    if frame_bgr is None:
        return None
    vis = draw_preview(frame_bgr, pts)
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def _bzone_status_text(pts) -> str:
    n = len(pts or [])
    if n == 0:
        return "Opsional: kosong = Loitering & Crowded memantau **seluruh layar**. Klik min. 3 titik untuk membatasi area pantau."
    if n < 3:
        return f"{n} titik dipilih — tambahkan minimal {3 - n} titik lagi agar poligon Zona Pantau aktif."
    return f"✅ Zona Pantau aktif ({n} titik sudut). Loitering & Crowded dibatasi pada area ini (Running tetap seluruh layar)."


def on_video_change(video_path, pts, bpts):
    frame = _read_first_frame(video_path)
    return (
        frame,
        _render_zone_rgb(frame, pts),
        _zone_status_text(pts),
        _render_zone_rgb(frame, bpts),
        _bzone_status_text(bpts),
    )


def on_bzone_click(frame_bgr, pts, evt: gr.SelectData):
    if frame_bgr is None or evt is None or evt.index is None:
        return None, pts, "Upload video terlebih dahulu sebelum menggambar Zona Pantau."
    h, w = frame_bgr.shape[:2]
    x, y = evt.index[0], evt.index[1]
    new_pts = list(pts or []) + [[round(x / max(w, 1), 5), round(y / max(h, 1), 5)]]
    return _render_zone_rgb(frame_bgr, new_pts), new_pts, _bzone_status_text(new_pts)


def on_bzone_undo(frame_bgr, pts):
    new_pts = list(pts or [])[:-1]
    return _render_zone_rgb(frame_bgr, new_pts), new_pts, _bzone_status_text(new_pts)


def on_bzone_clear(frame_bgr):
    return _render_zone_rgb(frame_bgr, []), [], _bzone_status_text([])


def on_bzone_save(pts, name, hours):
    if len(pts or []) < 3:
        raise gr.Error("Gambar minimal 3 titik Zona Pantau dulu sebelum menyimpan.")
    if hours and hours.strip():
        try:
            parse_hours(hours)
        except ValueError as e:
            raise gr.Error(str(e))
    saved_path = save_behavior_zone(
        name or "zona_pantau",
        pts,
        active_hours=hours,
        loiter_seconds=AUTO_LOITER_SECONDS,
        crowd_min_people=AUTO_CROWD_MIN_PEOPLE,
    )
    zones = list_saved_behavior_zones()
    gr.Info(f"Zona Pantau disimpan ke {saved_path.name}")
    return (
        gr.Dropdown(choices=zones, value=saved_path.name),
        f"💾 Disimpan ke `{saved_path.relative_to(REPO_ROOT)}` (pakai di `cctv_live.py --behavior-zone {saved_path.name}`).",
    )


def on_bzone_load(zone_file, frame_bgr):
    if not zone_file:
        raise gr.Error("Pilih preset Zona Pantau dulu.")
    bz = load_behavior_zone(BEHAVIOR_ZONES_DIR / zone_file)
    pts = bz["polygon_norm"]
    return (
        _render_zone_rgb(frame_bgr, pts),
        pts,
        bz.get("active_hours") or "",
        bz["name"],
        f"📂 Zona Pantau `{zone_file}` dimuat ({len(pts)} titik).",
    )


def on_zone_click(frame_bgr, pts, evt: gr.SelectData):
    if frame_bgr is None or evt is None or evt.index is None:
        return None, pts, "Upload video terlebih dahulu sebelum menggambar Zona Pagar."
    h, w = frame_bgr.shape[:2]
    x, y = evt.index[0], evt.index[1]
    new_pts = list(pts or []) + [[round(x / max(w, 1), 5), round(y / max(h, 1), 5)]]
    return _render_zone_rgb(frame_bgr, new_pts), new_pts, _zone_status_text(new_pts)


def on_zone_undo(frame_bgr, pts):
    new_pts = list(pts or [])[:-1]
    return _render_zone_rgb(frame_bgr, new_pts), new_pts, _zone_status_text(new_pts)


def on_zone_clear(frame_bgr):
    return _render_zone_rgb(frame_bgr, []), [], _zone_status_text([])


def on_zone_save(pts, name, hours):
    if len(pts or []) < 3:
        raise gr.Error("Gambar minimal 3 titik Zona Pagar dulu sebelum menyimpan.")
    if hours and hours.strip():
        try:
            parse_hours(hours)
        except ValueError as e:
            raise gr.Error(str(e))
    saved_path = save_zone(name or "pagar_depan", pts, dwell_seconds=AUTO_ZONE_DWELL_S, active_hours=hours)
    zones = list_saved_zones()
    gr.Info(f"Zona disimpan ke {saved_path.name}")
    return (
        gr.Dropdown(choices=zones, value=saved_path.name),
        f"💾 Disimpan ke `{saved_path.relative_to(REPO_ROOT)}` (siap dipakai di `cctv_live.py --zone {saved_path.name}`).",
    )


def on_zone_load(zone_file, frame_bgr):
    if not zone_file:
        raise gr.Error("Pilih preset zona dulu.")
    zg = load_zone(ZONES_DIR / zone_file, enforce_schedule=False)
    pts = zg.polygon_norm
    return (
        _render_zone_rgb(frame_bgr, pts),
        pts,
        zg.active_hours or "",
        zg.name,
        f"📂 Zona `{zone_file}` dimuat ({len(pts)} titik).",
    )


def _cap_imgsz_to_video(requested_imgsz: int, width: int, height: int) -> int:
    """Jangan membesarkan frame kecil (mis. CCTV 320x240) melebihi ukuran aslinya."""
    longer = max(int(width or 0), int(height or 0))
    if longer <= 0:
        return int(requested_imgsz)
    native = max(320, int(math.ceil(longer / 32.0)) * 32)
    return int(min(int(requested_imgsz), native))


def _compute_pass2_step(fps: float, max_fps: float = PASS2_MAX_FPS, min_fps: float | None = None) -> int:
    """Hitung interval skip frame Pass 2 untuk video FPS tinggi (mis. 30/50/60 FPS).

    Video CCTV standar (<= 15 FPS) tetap diproses penuh (step=1). Untuk video
    FPS tinggi, hanya ~10-12.5 FPS yang di-decode & direkam (sisanya dilewati
    dengan `cap.grab()`) tanpa mengurangi FPS deteksi YOLO (`min_fps`).
    """
    if not fps or fps <= 15.0:
        return 1
    floor_fps = max(1.0, float(min_fps or 0.0))
    target = max(float(max_fps), floor_fps)
    if fps <= target * 1.25:
        return 1
    step = max(1, int(math.floor(fps / target + 0.5)))
    while step > 1 and (fps / step) < floor_fps:
        step -= 1
    return step


def _build_precomputed_snippets(scan: dict, active_groups: list[str], warmup: int = 8):
    """Hitung skor adegan terfilter untuk semua snippet dalam 1x pass."""
    anomaly = scan["anomaly"]
    probs = scan["class_probs"]
    stride = scan["stride"]
    fps = scan["fps"]

    precomputed = {}
    times, scene = [], []
    n = len(anomaly)
    for k in range(n):
        if k + 1 < warmup:
            continue
        p_win = probs[max(0, k - 3): k + 1]
        eff_score, crime, share, raw_crime = filter_grouped_prediction(
            float(anomaly[k]), p_win, active_groups
        )
        precomputed[k] = (eff_score, probs[k], crime, share, raw_crime)
        times.append((k * stride) / fps)
        scene.append(eff_score)
    return precomputed, times, scene


def _find_tracking_windows(
    precomputed: dict,
    n_frames: int,
    fps: float,
    stride: int,
    threshold: float,
    pre_seconds: float = 3.0,
    post_seconds: float = 3.0,
    max_seconds: float = 60.0,
    cooldown_seconds: float = 10.0,
    role_lookback: float = 5.0,
) -> list[tuple[int, int]]:
    """Tentukan rentang frame [start, end] yang perlu dipindai YOLO+BoxMOT pada Pass 2."""
    post_frames = int(post_seconds * fps)
    max_frames = int(max_seconds * fps)
    cooldown_frames = int(cooldown_seconds * fps)
    pad_before = int(math.ceil((pre_seconds + role_lookback + 2.0) * fps))
    pad_after = int(math.ceil((post_seconds + 1.5) * fps))

    raw_windows: list[tuple[int, int]] = []
    active = False
    ev_start = 0
    ev_frames = 0
    below = 0
    cooldown = 0

    for fi in range(n_frames):
        if cooldown > 0:
            cooldown -= 1
        hit = False
        if fi % stride == 0:
            item = precomputed.get(fi // stride)
            if item is not None and item[0] >= threshold:
                hit = True

        if not active:
            if hit and cooldown == 0:
                active = True
                ev_start = fi
                ev_frames = 1
                below = 0
        else:
            ev_frames += 1
            below = 0 if hit else (below + 1)
            if below >= post_frames or ev_frames >= max_frames:
                raw_windows.append((max(0, ev_start - pad_before), min(n_frames - 1, fi + pad_after)))
                active = False
                cooldown = cooldown_frames

    if active:
        raw_windows.append((max(0, ev_start - pad_before), n_frames - 1))

    if not raw_windows:
        return []

    merged: list[tuple[int, int]] = [raw_windows[0]]
    merge_gap = int(2.0 * fps)
    for ws, we in raw_windows[1:]:
        ps, pe = merged[-1]
        if ws <= pe + merge_gap:
            merged[-1] = (ps, max(pe, we))
        else:
            merged.append((ws, we))
    return merged


def _prob_bar(p: float, width: int = 12) -> str:
    n = int(round(max(0.0, min(1.0, float(p))) * width))
    return "█" * n + "░" * (width - n)


def _format_event_inspector(ev_idx: int, event_items: list):
    """Susun tampilan Inspeksi Event yang ramah operator untuk event terpilih."""
    if not event_items or ev_idx < 0 or ev_idx >= len(event_items):
        return (
            None,
            None,
            "_Belum ada event terdeteksi._",
            [],
            "_Tidak ada detail teknis._",
        )

    ev_dir_str, m = event_items[ev_idx]
    d = Path(ev_dir_str)
    n = ev_idx + 1
    sid = m.get("suspect_track_id")
    intruders = set(m.get("intrusion_track_ids") or [])
    trig = _fmt_trigger(m.get("trigger_source"))
    who = f"ID {sid}" if sid is not None else (
        "Kerumunan (banyak orang)" if m.get("predicted_class") == "Crowded" else "Belum jelas"
    )
    t_start = _fmt_time(m.get("stream_time_trigger_s", 0))
    t_end = _fmt_time(m.get("stream_time_end_s", 0))
    dur = m.get("duration_s", 0)
    peak_pct = f"{float(m.get('peak_score', 0)) * 100:.0f}%"

    # Snapshot utama (tanpa crop di gr.Image) + klip event langsung putar
    snap = d / "snapshot_annotated.jpg"
    if not snap.is_file():
        snap = d / "snapshot.jpg"
    clip = d / "clip.mp4"

    # Perbandingan 4 kategori
    gprobs = m.get("group_probs") or {}
    if gprobs:
        g_sorted = sorted(gprobs.items(), key=lambda kv: kv[1], reverse=True)
        g_lines = [
            f"- **{label_id(k)}**: `{_prob_bar(v)}` **{v * 100:.1f}%**"
            for k, v in g_sorted
        ]
        g_block = "\n".join(g_lines)
    else:
        g_block = "- _(tidak tersedia)_"

    # Daftar orang bahasa manusia + galeri crop (object_fit='contain')
    persons = m.get("persons") or []
    p_lines = []
    people_gallery = []
    for p in persons:
        tid = p["track_id"]
        is_sus = tid == sid
        is_intr = tid in intruders
        desc_h = describe_person_human(p, is_suspect=is_sus, is_intruder=is_intr)
        p_lines.append(f"- {desc_h}")
        crop_name = p.get("crop")
        if crop_name:
            crop_p = d / crop_name
            if crop_p.is_file():
                people_gallery.append((str(crop_p), desc_h))

    beh_alerts = m.get("behavior_alerts") or []
    beh_line = ""
    if beh_alerts:
        beh_txt = ", ".join(label_id(b) for b in beh_alerts)
        if "Crowded" in beh_alerts and m.get("max_crowd_count"):
            beh_txt += f" (maks. {m['max_crowd_count']} orang)"
        beh_line = f"- **Perilaku terdeteksi:** `{beh_txt}`"

    card_lines = [
        f"### Event #{n} — {m.get('predicted_class_id', '-')} ({peak_pct})",
        "",
        f"- **Waktu:** `{t_start} – {t_end}` ({dur} detik)  ·  **Pemicu:** `{trig}`",
        f"- **Dugaan pelaku:** **{who}** — {summarize_event_human(m)}",
    ]
    if beh_line:
        card_lines.append(beh_line)
    card_lines.extend([
        "",
        "**Perbandingan 4 Kategori:**",
        g_block,
        "",
        "**Orang di Lokasi:**",
        *(p_lines or ["- _Tidak ada orang terdeteksi jelas pada event ini._"]),
    ])
    card_md = "\n".join(card_lines)

    # Detail teknis (di accordion tertutup)
    raw_probs = m.get("class_probs") or {}
    top_raw = sorted(((v, k) for k, v in raw_probs.items() if k != "Normal"), reverse=True)[:5]
    top_raw_txt = ", ".join(f"`{k}` {v * 100:.1f}%" for v, k in top_raw) or "-"
    tech_persons = "\n".join(f"- {describe_person(p)}" for p in persons) or "-"
    tech_md = "\n".join([
        f"- **Folder event:** `{d}`",
        f"- **Kelas mentah / perilaku:** `{m.get('predicted_raw_class') or m.get('predicted_class')}`  ·  "
        f"**Pemicu aktif:** `{', '.join(m.get('triggers') or [m.get('trigger_source', '-')])}`",
        f"- **Metode penentu pelaku:** `{m.get('suspect_method', '-')}`  ·  **Skor puncak:** `{m.get('peak_score')}`",
        f"- **Top 5 kelas mentah UCF-Crime:** {top_raw_txt}",
        "",
        "**Metrik `role_cues` & perilaku per ID:**",
        tech_persons,
    ])

    return (
        str(snap) if snap.is_file() else None,
        str(clip) if clip.is_file() else None,
        card_md,
        people_gallery,
        tech_md,
    )


def on_select_event_dropdown(choice, event_items):
    if not choice or not event_items:
        return _format_event_inspector(-1, [])
    try:
        idx = int(str(choice).split(":", 1)[0].lstrip("#").strip()) - 1
    except ValueError:
        idx = 0
    return _format_event_inspector(idx, event_items)


def on_select_event_row(event_items, evt: gr.SelectData):
    if not event_items or evt is None or evt.index is None:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else int(evt.index)
    if row_idx < 0 or row_idx >= len(event_items):
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    _, m = event_items[row_idx]
    label = f"#{row_idx + 1}: {m.get('predicted_class_id', '-')} ({_fmt_time(m.get('stream_time_trigger_s', 0))})"
    return label, *_format_event_inspector(row_idx, event_items)


def run(
    video_path,
    active_groups,
    active_behaviors,
    zone_pts,
    bzone_pts,
    render_video,
    save_events,
    progress=gr.Progress(),
):
    if not video_path:
        raise gr.Error("Upload video dulu.")
    beh_set = set(active_behaviors or [])
    enable_loitering = "Loitering" in beh_set
    enable_running = "Running" in beh_set
    enable_crowd = "Crowded" in beh_set
    any_behavior = enable_loitering or enable_running or enable_crowd

    if not active_groups and len(zone_pts or []) < 3 and not any_behavior:
        raise gr.Error("Pilih minimal 1 jenis deteksi atau gambar Zona Pagar (min. 3 titik).")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise gr.Error("Video tidak bisa dibuka.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0

    threshold = float(getattr(ARGS, "threshold", AUTO_VAD_THRESHOLD))
    zone_dwell = AUTO_ZONE_DWELL_S
    loiter_sec = AUTO_LOITER_SECONDS
    run_speed = AUTO_RUN_SPEED_BH
    crowd_min = AUTO_CROWD_MIN_PEOPLE
    crowd_dwell = AUTO_CROWD_DWELL_S

    selected = normalize_active_groups(active_groups)
    zone_guard = (
        ZoneGuard(zone_pts, dwell_seconds=zone_dwell, enforce_schedule=False)
        if len(zone_pts or []) >= 3 else None
    )
    behavior_guard = (
        BehaviorGuard(
            enable_loitering=enable_loitering,
            enable_running=enable_running,
            enable_crowd=enable_crowd,
            loiter_seconds=loiter_sec,
            loiter_radius_bh=AUTO_LOITER_RADIUS_BH,
            run_speed_bh=run_speed,
            run_sustain_seconds=AUTO_RUN_SUSTAIN_S,
            crowd_min_people=crowd_min,
            crowd_dwell_seconds=crowd_dwell,
            crowd_cluster_only=False,
            polygon_norm=bzone_pts if len(bzone_pts or []) >= 3 else None,
            enforce_schedule=False,
        )
        if any_behavior else None
    )
    is_cpu = str(DEVICE) == "cpu"
    cli_mode = getattr(ARGS, "speed_mode", "auto")
    mode = cli_mode if cli_mode in ("kilat", "seimbang", "penuh") else ("kilat" if is_cpu else "penuh")

    if mode == "kilat":
        tracker_type = "bytetrack" if ARGS.tracker == "auto" else ARGS.tracker
        req_imgsz = ARGS.imgsz or 320
        process_fps = ARGS.process_fps if ARGS.process_fps is not None else 4.0
        enable_id_vad = False
        snippet_step = 2
    elif mode == "seimbang":
        tracker_type = ("bytetrack" if is_cpu else "occluboost") if ARGS.tracker == "auto" else ARGS.tracker
        req_imgsz = ARGS.imgsz or 480
        process_fps = ARGS.process_fps if ARGS.process_fps is not None else 5.0
        enable_id_vad = False
        snippet_step = 1
    else:
        tracker_type = ("bytetrack" if is_cpu else "occluboost") if ARGS.tracker == "auto" else ARGS.tracker
        req_imgsz = ARGS.imgsz or (640 if is_cpu else 960)
        process_fps = ARGS.process_fps
        enable_id_vad = not is_cpu
        snippet_step = 1

    imgsz = _cap_imgsz_to_video(req_imgsz, vid_w, vid_h) if ARGS.imgsz is None else int(ARGS.imgsz)
    eff_fps_base = fps if fps and 1 < fps <= 120 else 25.0
    eff_pfps = process_fps if process_fps is not None else (8.0 if is_cpu else None)
    det_stride = max(1, int(round(eff_fps_base / eff_pfps))) if eff_pfps and eff_pfps > 0 else 1
    eff_track_fps = eff_fps_base / det_stride
    gallery_ttl_s = max(0.0, float(getattr(ARGS, "reid_ttl", 600.0)))

    work = Path(tempfile.mkdtemp(prefix="satpamku_"))
    events_dir = None if save_events else work / "events"
    out_video = work / f"{Path(video_path).stem}_hasil.mp4" if render_video else None
    writer = None
    times, scene, id_series, all_ids = [], [], {}, set()
    dev_label = (
        f"Intel {ENGINE._ov_device} (OpenVINO)"
        if getattr(ENGINE, "_ov_visual", None) is not None
        else ("CPU" if is_cpu else "GPU")
    )
    t0 = time.perf_counter()

    fi = 0
    tracker_label = "-"
    reid_merges = 0
    saved_dirs = []
    skipped_yolo = False
    pass2_step = 1
    pass2_fps = eff_fps_base

    if mode in ("kilat", "seimbang"):
        cap.release()
        progress(0.02, desc=f"Tahap 1/2: Pindai cepat VadCLIP di {dev_label}...")

        def _scan_prog(frac, done_n, est_n):
            elapsed = max(time.perf_counter() - t0, 1e-3)
            # Pass 1 mengambil porsi 0..0.60 pada progress bar
            progress(
                min(0.60, 0.02 + 0.58 * frac),
                desc=f"Tahap 1/2: Pindai VadCLIP di {dev_label}... ({done_n}/{est_n} sampel · {elapsed:.1f} dtk)",
            )

        scan = analyze_video(
            ENGINE,
            video_path,
            batch_size=16,
            snippet_step=snippet_step,
            progress=_scan_prog,
        )
        fps = scan["fps"]
        fi = scan["n_frames"]
        total = fi
        precomputed, times, scene = _build_precomputed_snippets(scan, selected, warmup=8)

        need_full_pass2 = (
            (zone_guard is not None)
            or (behavior_guard is not None and behavior_guard.enabled)
            or bool(render_video)
        )
        windows = (
            [(0, max(0, fi - 1))]
            if need_full_pass2
            else _find_tracking_windows(
                precomputed, fi, fps, scan["stride"], threshold,
                pre_seconds=3.0, post_seconds=3.0,
            )
        )

        if not windows:
            skipped_yolo = True
            tracker_label = "Dilewati (tidak ada indikasi anomali)"
            progress(1.0, desc="Selesai — tidak ada anomali terdeteksi.")
        else:
            pass2_step = _compute_pass2_step(fps, max_fps=PASS2_MAX_FPS, min_fps=eff_pfps)
            pass2_fps = fps / pass2_step
            pass2_det_stride = max(1, int(round(pass2_fps / eff_pfps))) if eff_pfps and eff_pfps > 0 else 1
            pass2_track_fps = pass2_fps / pass2_det_stride
            total_win_samples = sum(((we - ws) // pass2_step) + 1 for ws, we in windows)
            tracker = _get_tracker(pass2_track_fps, tracker_type, imgsz, gallery_ttl_s, ARGS.reid_thresh)
            pipeline = SatpamPipeline(
                ENGINE, pass2_fps, DEVICE, threshold=threshold, det_model=ARGS.det_model,
                reid_model=ARGS.reid_model, det_conf=ARGS.det_conf,
                imgsz=imgsz, tracker_type=tracker_type, process_fps=process_fps,
                enable_id_vad=enable_id_vad, active_groups=selected,
                zone_guard=zone_guard, behavior_guard=behavior_guard, tracker=tracker,
                gallery_ttl_seconds=gallery_ttl_s,
                gallery_sim_thresh=ARGS.reid_thresh,
                enable_gallery=gallery_ttl_s > 0,
                precomputed_snippets=precomputed,
                precomputed_snippet_seconds=scan["stride"] / fps,
            )
            recorder = LiveRecorder(
                Path(video_path).stem, pass2_fps, threshold=threshold,
                pre_seconds=3.0, post_seconds=3.0, events_dir=events_dir,
                role_fn=pipeline.role_scores, active_groups=selected,
                tracker_name=pipeline.tracker.tracker_name,
                zone_guard=zone_guard, behavior_guard=behavior_guard,
            )
            tracker_label = pipeline.tracker.tracker_name

            cap2 = cv2.VideoCapture(str(video_path))
            win_idx = 0
            cur_fi = 0
            proc_done = 0
            in_win = False
            prev_win_end = -1
            t_p2 = time.perf_counter()

            while win_idx < len(windows):
                ws, we = windows[win_idx]
                if cur_fi < ws:
                    if not cap2.grab():
                        break
                    cur_fi += 1
                    continue

                if not in_win:
                    in_win = True
                    if prev_win_end >= 0:
                        gap_p2 = max(0, (cur_fi - prev_win_end - 1) // pass2_step)
                        recorder.cooldown = max(0, recorder.cooldown - gap_p2)
                        recorder.buffer.clear()
                        pipeline.tracker.configure_stream(pass2_track_fps)
                        pipeline.frame_index += gap_p2
                    pipeline.reset_precomputed_cursor()
                    pipeline.last = FrameResult(pipeline.frame_index, cur_fi / fps)

                if (cur_fi - ws) % pass2_step != 0:
                    if not cap2.grab():
                        break
                    cur_fi += 1
                    if cur_fi > we:
                        recorder.finish()
                        prev_win_end = we
                        in_win = False
                        win_idx += 1
                    continue

                ok, frame = cap2.read()
                if not ok:
                    break
                res = pipeline.process(frame, timestamp_s=cur_fi / fps)
                recorder.push(frame, res)
                all_ids.update(p.track_id for p in res.people)
                if render_video:
                    out = annotate(frame, res, threshold, zone_guard=zone_guard, behavior_guard=behavior_guard)
                    if writer is None:
                        h, w = out.shape[:2]
                        writer = open_writer(out_video, pass2_fps, (w, h))
                    writer.write(out)

                cur_fi += 1
                proc_done += 1
                if (proc_done % 10 == 0 or proc_done == total_win_samples) and total_win_samples > 0:
                    elapsed_p2 = max(time.perf_counter() - t_p2, 1e-3)
                    progress(
                        min(0.99, 0.60 + 0.39 * (proc_done / total_win_samples)),
                        desc=f"Tahap 2/2: Lacak pelaku di {dev_label}... "
                             f"({proc_done}/{total_win_samples} sampel · {proc_done / elapsed_p2:.1f} fps)",
                    )

                if cur_fi > we:
                    recorder.finish()
                    prev_win_end = we
                    in_win = False
                    win_idx += 1

            cap2.release()
            recorder.finish()
            if writer is not None:
                writer.release()
            saved_dirs = list(recorder.saved)
            reid_merges = pipeline.tracker.gallery_stats()["reid_merges"]
    else:
        tracker = _get_tracker(eff_track_fps, tracker_type, imgsz, gallery_ttl_s, ARGS.reid_thresh)
        pipeline = SatpamPipeline(
            ENGINE, fps, DEVICE, threshold=threshold, det_model=ARGS.det_model,
            reid_model=ARGS.reid_model, det_conf=ARGS.det_conf,
            imgsz=imgsz, tracker_type=tracker_type, process_fps=process_fps,
            enable_id_vad=enable_id_vad, active_groups=selected,
            zone_guard=zone_guard, behavior_guard=behavior_guard, tracker=tracker,
            gallery_ttl_seconds=gallery_ttl_s,
            gallery_sim_thresh=ARGS.reid_thresh,
            enable_gallery=gallery_ttl_s > 0,
        )
        recorder = LiveRecorder(
            Path(video_path).stem, fps, threshold=threshold,
            pre_seconds=3.0, post_seconds=3.0, events_dir=events_dir,
            role_fn=pipeline.role_scores, active_groups=selected,
            tracker_name=pipeline.tracker.tracker_name,
            zone_guard=zone_guard, behavior_guard=behavior_guard,
            max_record_fps=PASS2_MAX_FPS if is_cpu else None,
        )
        tracker_label = pipeline.tracker.tracker_name

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = pipeline.process(frame)
            recorder.push(frame, res)
            all_ids.update(p.track_id for p in res.people)
            if res.new_snippet and res.scene_score is not None:
                times.append(res.time_s)
                scene.append(res.scene_score)
                for p in res.people:
                    if p.score is not None:
                        id_series.setdefault(p.track_id, []).append((res.time_s, p.score))
            if render_video:
                out = annotate(frame, res, threshold, zone_guard=zone_guard, behavior_guard=behavior_guard)
                if writer is None:
                    h, w = out.shape[:2]
                    writer = open_writer(out_video, fps, (w, h))
                writer.write(out)
            fi += 1
            if total and fi % 15 == 0:
                elapsed = max(time.perf_counter() - t0, 1e-3)
                progress(
                    min(fi / total, 1.0),
                    desc=f"Analisis di {dev_label}... ({fi}/{total} frame · {fi / elapsed:.1f} fps)",
                )
        cap.release()
        recorder.finish()
        if writer is not None:
            writer.release()
        saved_dirs = list(recorder.saved)
        reid_merges = pipeline.tracker.gallery_stats()["reid_merges"]

    if not times and not saved_dirs:
        raise gr.Error("Video terlalu pendek: butuh minimal ~5 detik untuk konteks VadCLIP (kecuali ada pelanggaran Zona Pagar).")

    elapsed_total = max(time.perf_counter() - t0, 1e-3)
    events = [json.loads((d / "meta.json").read_text(encoding="utf-8")) for d in saved_dirs]
    event_items = [(str(d), m) for d, m in zip(saved_dirs, events)]
    rows = []
    event_choices = []
    for n, (d, m) in enumerate(zip(saved_dirs, events), 1):
        sid = m.get("suspect_track_id")
        who = f"ID {sid}" if sid is not None else (
            "Kerumunan" if m.get("predicted_class") == "Crowded" else "Belum jelas"
        )
        trig = _fmt_trigger(m.get("trigger_source"))
        waktu_txt = f"{_fmt_time(m['stream_time_trigger_s'])} – {_fmt_time(m['stream_time_end_s'])}"
        dur_txt = f"{m.get('duration_s', 0):.0f} dtk"
        conf_txt = f"{float(m.get('peak_score', 0)) * 100:.0f}%"
        rows.append([
            n, waktu_txt, dur_txt, m["predicted_class_id"], conf_txt,
            trig, who, summarize_event_human(m),
        ])
        event_choices.append(f"#{n}: {m['predicted_class_id']} ({_fmt_time(m['stream_time_trigger_s'])})")

    plot_times = times or [0.0, fi / max(fps, 1.0)]
    plot_scene = scene or [0.0, 0.0]
    fig = make_plot(plot_times, plot_scene, id_series, events, threshold, duration_s=fi / max(fps, 1.0))
    active_txt = ", ".join(label_id(k) for k in selected)
    zone_txt = f"Aktif ({len(zone_pts)} titik, dwell {zone_dwell:.1f} dtk)" if zone_guard else "Tidak dipakai"
    beh_parts = []
    if enable_loitering:
        beh_parts.append(f"Loitering (otomatis >={int(loiter_sec)} dtk)")
    if enable_running:
        beh_parts.append("Running (otomatis)")
    if enable_crowd:
        beh_parts.append(f"Crowded (otomatis >={int(crowd_min)} org)")
    if beh_parts:
        bscope = f"poligon {len(bzone_pts)} titik" if len(bzone_pts or []) >= 3 else "seluruh layar"
        beh_txt = f"{', '.join(beh_parts)} [{bscope}]"
    else:
        beh_txt = "Nonaktif"
    peak_txt = f"{max(scene) * 100:.0f}%" if scene else "-"
    reid_txt = f" · **Re-ID tersambung ulang:** {reid_merges}" if (gallery_ttl_s > 0 and not skipped_yolo) else ""
    ids_txt = "-" if skipped_yolo else str(len(all_ids))
    fps_txt = f"{fps:.1f} (Pass 2: {pass2_fps:.1f} fps)" if pass2_step > 1 else f"{fps:.1f}"
    summary = (
        f"**Durasi:** {_fmt_time(fi / fps)}  ·  **FPS video:** {fps_txt}  ·  "
        f"**Waktu proses:** {elapsed_total:.1f} dtk ({fi / elapsed_total:.1f} fps di {dev_label}, mode `{mode}`)\n\n"
        f"**4 Kategori aktif:** {active_txt}  ·  **Zona Pagar:** {zone_txt}  ·  **Perilaku:** {beh_txt}\n\n"
        f"**Orang (ID unik):** {ids_txt}{reid_txt}  ·  **Skor VadCLIP tertinggi:** {peak_txt}  ·  "
        f"**Event terdeteksi:** {len(events)}  ·  **Tracker:** `{tracker_label}`"
    )
    if save_events and events:
        summary += "\n\nEvent disimpan ke `events/pending/` dengan status *pending* untuk divalidasi."
    if not events:
        summary += "\n\nTidak ada kejadian yang melewati batas pada kategori aktif, Zona Pagar, maupun Perilaku Anomali."

    dd_update = gr.Dropdown(
        choices=event_choices,
        value=event_choices[0] if event_choices else None,
        label=f"Pilih Event untuk Diperiksa ({len(event_choices)} ditemukan)",
    )
    insp_snap, insp_clip, insp_card, insp_people, insp_tech = _format_event_inspector(0, event_items)
    return (
        summary, fig, rows, event_items, dd_update,
        insp_snap, insp_clip, insp_card, insp_people, insp_tech,
        (str(out_video) if out_video and out_video.is_file() else None),
    )


def build_ui():
    is_cpu = str(DEVICE) == "cpu"
    default_groups = normalize_active_groups(ARGS.groups)
    saved_zones = list_saved_zones()
    saved_bzones = list_saved_behavior_zones()
    with gr.Blocks(title="Satpamku - Uji Video") as demo:
        zone_frame_state = gr.State(None)
        zone_pts_state = gr.State([])
        bzone_pts_state = gr.State([])
        events_state = gr.State([])

        gr.Markdown("# Satpamku — Deteksi Kejahatan & Perilaku CCTV\n"
                    "Upload video lalu langsung klik **Analisis**. Semua ambang batas, kalibrasi skala tinggi badan, "
                    "memori Re-ID (10 menit), dan mode kecepatan disesuaikan **otomatis**.")
        with gr.Row():
            with gr.Column(scale=1):
                video = gr.Video(label="Upload video", sources=["upload"])
                active_groups = gr.CheckboxGroup(
                    choices=GROUP_CHOICES,
                    value=default_groups,
                    label="Deteksi Kejahatan Aktif (VadCLIP)",
                )
                active_behaviors = gr.CheckboxGroup(
                    choices=BEHAVIOR_CHOICES,
                    value=[],
                    label="Deteksi Perilaku Otomatis (Opsional — kalibrasi otomatis tanpa slider)",
                )
                with gr.Accordion("🚧 Zona Pagar (Opsional — area terlarang)", open=False):
                    gr.Markdown("Klik sudut area **dalam pagar** (min. 3 titik). Preset bisa dipakai di `cctv_live.py --zone <file.json>`.")
                    zone_img = gr.Image(label="Klik untuk menambah titik sudut pagar", interactive=False)
                    zone_status = gr.Markdown(_zone_status_text([]))
                    with gr.Row():
                        btn_undo_pt = gr.Button("↩️ Undo Titik", size="sm")
                        btn_clear_pt = gr.Button("🗑️ Reset Zona", size="sm")
                    with gr.Row():
                        zone_name = gr.Textbox(value="pagar_depan", label="Nama preset zona", scale=2)
                        zone_hours = gr.Textbox(value="", placeholder="mis. 22:00-06:00 (kosong = 24 jam)",
                                                label="Jadwal aktif CCTV live", scale=2)
                    with gr.Row():
                        btn_save_zone = gr.Button("💾 Simpan Zona (JSON)", size="sm")
                        zone_preset = gr.Dropdown(choices=saved_zones, label="Muat zona tersimpan", scale=2)
                        btn_load_zone = gr.Button("📂 Muat", size="sm")

                with gr.Accordion("📍 Zona Pantau Perilaku (Opsional — khusus Loitering & Crowded)", open=False):
                    gr.Markdown("Kosong = pantau seluruh layar. Klik min. 3 titik untuk membatasi area Loitering & Crowded "
                                "(Running selalu memantau seluruh layar).")
                    bzone_img = gr.Image(label="Klik untuk membatasi area Loitering & Crowded (opsional)", interactive=False)
                    bzone_status = gr.Markdown(_bzone_status_text([]))
                    with gr.Row():
                        btn_undo_bpt = gr.Button("↩️ Undo Titik", size="sm")
                        btn_clear_bpt = gr.Button("🗑️ Reset Zona Pantau", size="sm")
                    with gr.Row():
                        bzone_name = gr.Textbox(value="teras_depan", label="Nama preset Zona Pantau", scale=2)
                        bzone_hours = gr.Textbox(value="", placeholder="mis. 22:00-06:00 (kosong = 24 jam)",
                                                 label="Jadwal aktif CCTV live", scale=2)
                    with gr.Row():
                        btn_save_bzone = gr.Button("💾 Simpan Zona Pantau (JSON)", size="sm")
                        bzone_preset = gr.Dropdown(choices=saved_bzones, label="Muat Zona Pantau tersimpan", scale=2)
                        btn_load_bzone = gr.Button("📂 Muat", size="sm")

                with gr.Row():
                    save = gr.Checkbox(value=True, label="Simpan ke events/pending")
                    render_video = gr.Checkbox(value=not is_cpu, label="Render video beranotasi")
                btn = gr.Button("🔍 Analisis", variant="primary")
            with gr.Column(scale=2):
                summary = gr.Markdown()
                plot = gr.Plot(label="Skor adegan (4 kategori), Zona Pagar & event Perilaku")

        table = gr.Dataframe(
            headers=["#", "Waktu", "Durasi", "Kejadian", "Keyakinan", "Pemicu", "Dugaan Pelaku", "Ringkasan"],
            label="Event Terdeteksi (klik baris untuk memeriksa detail, foto & video klip di bawah)",
            interactive=False, wrap=True,
        )

        gr.Markdown("## 🔎 Inspeksi Detail Event")
        event_selector = gr.Dropdown(choices=[], value=None, label="Pilih Event untuk Diperiksa")
        with gr.Row():
            ev_snap = gr.Image(
                label="Snapshot Kejadian (utuh tanpa terpotong · kotak merah = pelaku)",
                interactive=False, height=380,
            )
            ev_clip = gr.Video(
                label="Putar Klip Event Langsung",
                interactive=False, height=380,
            )
        with gr.Row():
            with gr.Column(scale=1):
                ev_card = gr.Markdown("_Jalankan analisis untuk melihat ringkasan event._")
            with gr.Column(scale=1):
                ev_people = gr.Gallery(
                    label="Foto Crop Terbaik Tiap Orang di Event",
                    columns=3, object_fit="contain", height="auto",
                )
        with gr.Accordion("🔧 Detail Teknis (untuk Developer / Evaluasi Model)", open=False):
            ev_tech = gr.Markdown("_Tidak ada detail teknis._")

        out_file = gr.File(label="Unduh video beranotasi penuh (kotak + ID + Zona Pagar + Perilaku)")

        video.change(
            on_video_change,
            [video, zone_pts_state, bzone_pts_state],
            [zone_frame_state, zone_img, zone_status, bzone_img, bzone_status],
        )
        zone_img.select(on_zone_click, [zone_frame_state, zone_pts_state], [zone_img, zone_pts_state, zone_status])
        btn_undo_pt.click(on_zone_undo, [zone_frame_state, zone_pts_state], [zone_img, zone_pts_state, zone_status])
        btn_clear_pt.click(on_zone_clear, [zone_frame_state], [zone_img, zone_pts_state, zone_status])
        btn_save_zone.click(on_zone_save, [zone_pts_state, zone_name, zone_hours],
                            [zone_preset, zone_status])
        btn_load_zone.click(on_zone_load, [zone_preset, zone_frame_state],
                            [zone_img, zone_pts_state, zone_hours, zone_name, zone_status])

        bzone_img.select(on_bzone_click, [zone_frame_state, bzone_pts_state], [bzone_img, bzone_pts_state, bzone_status])
        btn_undo_bpt.click(on_bzone_undo, [zone_frame_state, bzone_pts_state], [bzone_img, bzone_pts_state, bzone_status])
        btn_clear_bpt.click(on_bzone_clear, [zone_frame_state], [bzone_img, bzone_pts_state, bzone_status])
        btn_save_bzone.click(
            on_bzone_save,
            [bzone_pts_state, bzone_name, bzone_hours],
            [bzone_preset, bzone_status],
        )
        btn_load_bzone.click(
            on_bzone_load,
            [bzone_preset, zone_frame_state],
            [bzone_img, bzone_pts_state, bzone_hours, bzone_name, bzone_status],
        )

        event_selector.change(
            on_select_event_dropdown,
            [event_selector, events_state],
            [ev_snap, ev_clip, ev_card, ev_people, ev_tech],
        )
        table.select(
            on_select_event_row,
            [events_state],
            [event_selector, ev_snap, ev_clip, ev_card, ev_people, ev_tech],
        )
        btn.click(
            run,
            [
                video, active_groups, active_behaviors,
                zone_pts_state, bzone_pts_state, render_video, save,
            ],
            [summary, plot, table, events_state, event_selector, ev_snap, ev_clip, ev_card, ev_people, ev_tech, out_file],
        )
    return demo


def main():
    global ENGINE, DEVICE, ARGS
    ap = argparse.ArgumentParser(description="Satpamku - web uji video")
    ap.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--host", default="127.0.0.1", help="Host IP server Gradio")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--threshold", type=float, default=AUTO_VAD_THRESHOLD,
                    help="Override ambang skor anomali VadCLIP (default otomatis: 0.50)")
    ap.add_argument("--speed-mode", default="auto", choices=["auto", "kilat", "seimbang", "penuh"],
                    help="Mode kecepatan analisis (auto: kilat di CPU, penuh di GPU)")
    ap.add_argument("--det-model", default="auto",
                    help="Model YOLO deteksi orang (auto: pilih .onnx/yolo26n di CPU, yolo26s.pt di GPU)")
    ap.add_argument("--reid-model", default="auto",
                    help="Model ReID BoxMOT / path .onnx|.pt (auto: osnet_ain di GPU, osnet_x0_25 di CPU)")
    ap.add_argument("--det-conf", type=float, default=0.25)
    ap.add_argument("--tracker", default="auto", choices=["auto", "occluboost", "botsort", "bytetrack"],
                    help="Tracker Layer 1 BoxMOT (auto: occluboost di GPU, bytetrack di CPU)")
    ap.add_argument("--reid-ttl", type=float, default=600.0,
                    help="Durasi memori Global Re-ID keluar-masuk kamera dalam detik (default: 600 = 10 menit)")
    ap.add_argument("--reid-thresh", type=float, default=0.68,
                    help="Ambang cosine similarity Global Re-ID Layer 2 (default: 0.68)")
    ap.add_argument("--imgsz", type=int, default=None,
                    help="Ukuran input YOLO (default: 480 di CPU, 960 di GPU)")
    ap.add_argument("--process-fps", type=float, default=None,
                    help="Target FPS deteksi+tracking (default: 8 di CPU, penuh di GPU)")
    ap.add_argument("--groups", "--classes", dest="groups", default=",".join(DEFAULT_ACTIVE_GROUPS),
                    help="Kategori grup aktif dipisah koma (Fighting,RoadAccidents,Arson,Burglary)")
    ARGS = ap.parse_args()

    DEVICE = gpu_setup.activate_gpu(ARGS.gpu)
    ENGINE = VadEngine(ARGS.model_path, DEVICE)
    build_ui().queue().launch(server_name=ARGS.host, server_port=ARGS.port,
                              allowed_paths=[str(REPO_ROOT / "events")])


if __name__ == "__main__":
    main()
