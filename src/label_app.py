"""Halaman validasi event: beri label "pelaku" / "bukan pelaku".

Jalankan:
    python src/label_app.py
lalu buka http://127.0.0.1:7862 di browser.

Alur:
    events/pending/<event>/   --label-->   events/verified/<event>/
Label ditulis ke meta.json (status, verified_label, true_class, verified_by,
verified_at, notes), dan rekap semua label ditulis ke events/labels.csv
untuk dipakai fine-tune model nanti. Tidak butuh GPU.
"""

import argparse
import csv
import json
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import gradio as gr

from event_recorder import open_writer
from role_cues import describe_person
from vad_engine import BEHAVIOR_CLASSES, DEFAULT_ACTIVE_GROUPS, LABELS_ID, REPO_ROOT, label_id

EVENTS_ROOT = REPO_ROOT / "events"
PENDING = EVENTS_ROOT / "pending"
VERIFIED = EVENTS_ROOT / "verified"
LABELS_CSV = EVENTS_ROOT / "labels.csv"

CLASS_CHOICES = (
    [f"{label_id(k)} ({k})" for k in DEFAULT_ACTIVE_GROUPS]
    + [f"{label_id(k)} ({k})" for k in BEHAVIOR_CLASSES]
    + ["Lainnya (Other)"]
)
NO_EVENT = "(tidak ada event pending)"
NO_ID = "Pelaku tidak terlihat / tidak ada di daftar ID"


# ------------------------------------------------------------------ data
def _event_dir(base: Path, event_id: str) -> Path:
    """Path folder event, ditolak bila id mencoba keluar dari folder dasar."""
    if not event_id or Path(event_id).name != event_id:
        raise gr.Error("ID event tidak valid.")
    path = (base / event_id).resolve()
    if path.parent != base.resolve() or not (path / "meta.json").is_file():
        raise gr.Error(f"Event tidak ditemukan: {event_id}")
    return path


def _read_meta(path: Path) -> dict:
    with open(path / "meta.json", encoding="utf-8") as f:
        return json.load(f)


def _write_meta(path: Path, meta: dict):
    with open(path / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def _move(src: Path, dst: Path):
    """Pindah folder secara atomik (satu drive): berhasil penuh atau tidak sama sekali."""
    if dst.exists():
        raise gr.Error(f"Folder tujuan sudah ada: {dst}")
    try:
        src.rename(dst)
    except OSError as e:
        raise gr.Error(f"Gagal memindahkan {src.name}: file sedang dibuka program lain? ({e})")


def list_events(base: Path):
    if not base.is_dir():
        return []
    return sorted(p.name for p in base.iterdir()
                  if p.is_dir() and (p / "meta.json").is_file())


def playable_clip(path: Path):
    """Klip lama (mp4v) tidak bisa diputar browser: konversi sementara ke H.264."""
    clip = path / "clip.mp4"
    if not clip.is_file():
        return None
    cap = cv2.VideoCapture(str(clip))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="ignore").lower()
    if fourcc in ("avc1", "h264", "vp09", "vp90"):
        cap.release()
        return str(clip)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    out = Path(tempfile.mkdtemp(prefix="satpamku_lbl_")) / "clip.mp4"
    writer = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if writer is None:
            h, w = frame.shape[:2]
            writer = open_writer(out, fps, (w, h))
        writer.write(frame)
    cap.release()
    if writer is None:
        return None
    writer.release()
    return str(out)


def export_csv():
    """Tulis ulang events/labels.csv dari semua event terverifikasi."""
    EVENTS_ROOT.mkdir(parents=True, exist_ok=True)
    fields = ["event_id", "verified_label", "true_class", "predicted_class",
              "peak_score", "suspect_track_id", "true_suspect_track_id", "true_suspect_crop",
              "source", "detected_at", "verified_by", "verified_at",
              "clip_path", "snapshot_path", "notes"]
    with open(LABELS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for eid in list_events(VERIFIED):
            p = VERIFIED / eid
            m = _read_meta(p)
            tsid = m.get("true_suspect_track_id")
            crop = p / f"person_{tsid}.jpg" if tsid is not None else None
            w.writerow({
                "event_id": eid,
                "verified_label": m.get("verified_label"),
                "true_class": m.get("true_class") or "",
                "predicted_class": m.get("predicted_class"),
                "peak_score": m.get("peak_score"),
                "suspect_track_id": m.get("suspect_track_id"),
                "true_suspect_track_id": "" if tsid is None else tsid,
                "true_suspect_crop": str(crop) if crop is not None and crop.is_file() else "",
                "source": m.get("source"),
                "detected_at": m.get("detected_at"),
                "verified_by": m.get("verified_by"),
                "verified_at": m.get("verified_at"),
                "clip_path": str(p / "clip.mp4"),
                "snapshot_path": str(p / "snapshot.jpg"),
                "notes": m.get("notes", ""),
            })
    return str(LABELS_CSV)


# ------------------------------------------------------------------ tampilan
def _info_md(meta: dict) -> str:
    gprobs = meta.get("group_probs")
    if gprobs:
        top = sorted(((v, k) for k, v in gprobs.items()), reverse=True)
        top_txt = ", ".join(f"{label_id(k)} {v:.0%}" for v, k in top)
        top_label = "Probabilitas 4 kategori"
    else:
        probs = meta.get("class_probs", {})
        top = sorted(((v, k) for k, v in probs.items() if k != "Normal"), reverse=True)[:3]
        top_txt = ", ".join(f"{LABELS_ID.get(k, k)} {v:.0%}" for v, k in top)
        top_label = "3 kelas kejahatan teratas"

    trig_map = {
        "vadclip": "VadCLIP",
        "fence_roi": "Zona Pagar",
        "behavior": "Perilaku",
        "both": "VadCLIP + Zona Pagar",
        "fence_roi+behavior": "Zona Pagar + Perilaku",
        "vadclip+behavior": "VadCLIP + Perilaku",
        "all": "Zona Pagar + VadCLIP + Perilaku",
    }
    trig_txt = trig_map.get(meta.get("trigger_source") or "vadclip", meta.get("trigger_source"))
    raw_cls = meta.get("predicted_raw_class")
    raw_suffix = f" · kelas mentah: `{raw_cls}`" if raw_cls else ""
    beh_alerts = meta.get("behavior_alerts") or []
    lines = [
        f"**Dugaan model:** {meta.get('predicted_class_id', '-')} "
        f"({meta.get('predicted_class', '-')})  ·  **Pemicu:** {trig_txt}{raw_suffix}",
        f"**Skor puncak:** {meta.get('peak_score', 0):.3f}  ·  "
        f"**Batas:** {meta.get('threshold', '-')}",
        f"**Sumber:** {meta.get('source', '-')}",
        f"**Terdeteksi:** {meta.get('detected_at', '-')}",
    ]
    if beh_alerts:
        beh_txt = ", ".join(label_id(b) for b in beh_alerts)
        if "Crowded" in beh_alerts and meta.get("max_crowd_count"):
            beh_txt += f" (maks. {meta['max_crowd_count']} orang)"
        lines.append(f"**Perilaku terdeteksi:** {beh_txt}")
    persons = meta.get("persons") or []
    if persons:
        sid = meta.get("suspect_track_id")
        who = f"ID {sid}" if sid is not None else "belum jelas"
        lines.append(f"**Dugaan pelaku (dari gerak + VadCLIP):** {who}")
        lines.append("**Orang di event (urut dari paling mungkin penyerang):**\n\n"
                     + "\n".join(f"- {describe_person(p)}" for p in persons))
    if "stream_time_trigger_s" in meta:
        lines.append(f"**Posisi di video/stream:** {meta['stream_time_start_s']}s – "
                     f"{meta['stream_time_end_s']}s (terpicu di {meta['stream_time_trigger_s']}s)")
    if "video_time_start_s" in meta:
        lines.append(f"**Posisi di video:** {meta['video_time_start_s']}s – {meta['video_time_end_s']}s")
    if "duration_s" in meta:
        lines.append(f"**Durasi klip:** {meta['duration_s']} detik")
    if top_txt:
        lines.append(f"**{top_label}:** {top_txt}")
    return "\n\n".join(lines)


def show_event(event_id):
    """-> snapshot, klip, info, galeri crop per ID, dropdown ID pelaku."""
    if not event_id or event_id == NO_EVENT:
        return (None, None, "Tidak ada event pending. Semua sudah divalidasi 🎉", [],
                gr.Dropdown(choices=[NO_ID], value=None))
    path = _event_dir(PENDING, event_id)
    meta = _read_meta(path)
    snap = path / "snapshot_annotated.jpg"
    if not snap.is_file():
        snap = path / "snapshot.jpg"
    persons = meta.get("persons") or []
    sid = meta.get("suspect_track_id")
    gallery = []
    for p in persons:
        crop = path / f"person_{p['track_id']}.jpg"
        if crop.is_file():
            tag = " (dugaan pelaku)" if p["track_id"] == sid else ""
            gallery.append((str(crop), f"ID {p['track_id']}{tag}"))
    choices = [f"ID {p['track_id']}" for p in persons] + [NO_ID]
    default = f"ID {sid}" if sid is not None else None
    return (str(snap) if snap.is_file() else None, playable_clip(path), _info_md(meta),
            gallery, gr.Dropdown(choices=choices, value=default))


def _pending_value(select=None):
    events = list_events(PENDING)
    return select if select in events else (events[0] if events else NO_EVENT)


def pending_dropdown(select=None):
    events = list_events(PENDING)
    return gr.Dropdown(choices=events or [NO_EVENT], value=_pending_value(select),
                       label=f"Event pending ({len(events)} tersisa)")


def history_rows():
    rows = []
    for eid in reversed(list_events(VERIFIED)):
        m = _read_meta(VERIFIED / eid)
        tsid = m.get("true_suspect_track_id")
        rows.append([eid, m.get("verified_label"), m.get("true_class") or "-",
                     "-" if tsid is None else f"ID {tsid}",
                     m.get("predicted_class_id"), m.get("peak_score"),
                     m.get("verified_by"), m.get("verified_at")])
    return rows


def verified_dropdown():
    events = list(reversed(list_events(VERIFIED)))
    return gr.Dropdown(choices=events, value=events[0] if events else None,
                       label="Pilih event terverifikasi")


# ------------------------------------------------------------------ aksi
def label_event(event_id, label, true_class, true_id, verifier, notes):
    if not event_id or event_id == NO_EVENT:
        raise gr.Error("Tidak ada event yang dipilih.")
    if not verifier or not verifier.strip():
        raise gr.Error("Isi nama validator dulu.")
    if label == "pelaku" and not true_class:
        raise gr.Error("Pilih jenis kejahatan yang sebenarnya.")

    src = _event_dir(PENDING, event_id)
    VERIFIED.mkdir(parents=True, exist_ok=True)
    dst = VERIFIED / event_id
    meta = _read_meta(src)
    old_meta = dict(meta)
    if label == "pelaku" and meta.get("persons") and not true_id:
        raise gr.Error("Pilih ID pelaku sebenarnya (atau 'Pelaku tidak terlihat').")
    tsid = None
    if label == "pelaku" and true_id and true_id.startswith("ID "):
        tsid = int(true_id[3:])
    meta.update({
        "true_suspect_track_id": tsid,
        "status": "verified",
        "verified_label": label,
        "true_class": true_class.split("(")[-1].rstrip(")") if label == "pelaku" else "Normal",
        "verified_by": verifier.strip(),
        "verified_at": datetime.now().isoformat(timespec="seconds"),
        "notes": (notes or "").strip(),
    })
    _write_meta(src, meta)
    try:
        _move(src, dst)
    except gr.Error:
        _write_meta(src, old_meta)  # batalkan label bila gagal pindah
        raise
    export_csv()
    gr.Info(f"{event_id} -> {label}")

    return (pending_dropdown(), *show_event(_pending_value()), None, "",
            history_rows(), verified_dropdown())


def undo_event(event_id):
    if not event_id:
        raise gr.Error("Pilih event terverifikasi dulu.")
    src = _event_dir(VERIFIED, event_id)
    PENDING.mkdir(parents=True, exist_ok=True)
    _move(src, PENDING / event_id)
    dst = PENDING / event_id
    meta = _read_meta(dst)
    for k in ("verified_label", "true_class", "verified_by", "verified_at",
              "true_suspect_track_id"):
        meta[k] = None
    meta["status"] = "pending"
    _write_meta(dst, meta)
    export_csv()
    gr.Info(f"{event_id} dikembalikan ke pending")
    return (pending_dropdown(select=event_id), *show_event(_pending_value(event_id)),
            history_rows(), verified_dropdown())


# ------------------------------------------------------------------ UI
def build_ui():
    with gr.Blocks(title="Satpamku - Validasi Event") as demo:
        gr.Markdown("# Satpamku: Validasi Event Mencurigakan\n"
                    "Tonton klipnya, lalu tentukan apakah kejahatan benar-benar terjadi "
                    "dan **ID mana** pelakunya. Kotak merah di snapshot = dugaan model.")
        with gr.Tab("Validasi"):
            with gr.Row():
                dd = pending_dropdown()
                refresh = gr.Button("🔄 Muat ulang", scale=0)
            with gr.Row():
                snap = gr.Image(label="Snapshot (kotak merah = dugaan pelaku)", type="filepath", interactive=False)
                clip = gr.Video(label="Klip", interactive=False)
            info = gr.Markdown()
            people = gr.Gallery(label="Crop tiap ID di event ini", columns=6, height="auto")
            with gr.Row():
                verifier = gr.Textbox(label="Nama validator", scale=1)
                true_class = gr.Dropdown(CLASS_CHOICES, label="Jenis kejahatan sebenarnya (wajib jika pelaku)", scale=1)
                true_id = gr.Dropdown([NO_ID], label="ID pelaku sebenarnya (wajib jika pelaku)", scale=1)
            notes = gr.Textbox(label="Catatan (opsional), misal: no. laporan polisi, barang yang hilang", lines=2)
            with gr.Row():
                btn_yes = gr.Button("✅ Pelaku", variant="stop")
                btn_no = gr.Button("❌ Bukan pelaku", variant="primary")
        with gr.Tab("Riwayat") as tab_hist:
            hist = gr.Dataframe(
                headers=["Event", "Label", "Kelas sebenarnya", "ID pelaku", "Dugaan model", "Skor",
                         "Validator", "Waktu"],
                value=history_rows, interactive=False, wrap=True)
            with gr.Row():
                vdd = verified_dropdown()
                btn_undo = gr.Button("↩️ Kembalikan ke pending", scale=0)
            btn_csv = gr.Button("⬇️ Ekspor labels.csv")
            csv_file = gr.File(label="labels.csv")

        view = [snap, clip, info, people, true_id]
        label_out = [dd, *view, true_class, notes, hist, vdd]
        demo.load(show_event, dd, view)
        dd.change(show_event, dd, view)
        refresh.click(pending_dropdown, None, dd)
        btn_yes.click(lambda e, c, i, v, n: label_event(e, "pelaku", c, i, v, n),
                      [dd, true_class, true_id, verifier, notes], label_out)
        btn_no.click(lambda e, c, i, v, n: label_event(e, "bukan_pelaku", c, i, v, n),
                     [dd, true_class, true_id, verifier, notes], label_out)
        btn_undo.click(undo_event, vdd, [dd, *view, hist, vdd])
        btn_csv.click(export_csv, None, csv_file)
        tab_hist.select(lambda: (history_rows(), verified_dropdown()), None, [hist, vdd])
    return demo


def main():
    ap = argparse.ArgumentParser(description="Satpamku - validasi event")
    ap.add_argument("--host", default="127.0.0.1", help="Host IP server Gradio")
    ap.add_argument("--port", type=int, default=7862)
    args = ap.parse_args()
    PENDING.mkdir(parents=True, exist_ok=True)
    print(f"[Label] Folder pending : {PENDING}")
    print(f"[Label] Folder verified: {VERIFIED}")
    build_ui().launch(server_name=args.host, server_port=args.port,
                      allowed_paths=[str(EVENTS_ROOT)])


if __name__ == "__main__":
    main()
