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
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from event_recorder import LiveRecorder, open_writer
from role_cues import describe_person
from satpam_pipeline import SatpamPipeline, annotate
from vad_engine import DEFAULT_MODEL_PATH, REPO_ROOT, VadEngine

ENGINE = None
DEVICE = None
ARGS = None


def _fmt_time(s):
    s = int(round(s))
    return f"{s // 60:02d}:{s % 60:02d}"


def make_plot(times, scene, id_series, events, threshold):
    fig, ax = plt.subplots(figsize=(10, 3.4), dpi=100)
    ax.plot(times, scene, color="#1f77b4", lw=2, label="Skor adegan")
    top = sorted(id_series.items(), key=lambda kv: max(v for _, v in kv[1]), reverse=True)[:5]
    for tid, pts in top:
        ax.plot([t for t, _ in pts], [v for _, v in pts], lw=1, alpha=0.8, label=f"ID {tid}")
    ax.axhline(threshold, color="#d62728", ls="--", lw=1, label=f"Batas {threshold:.2f}")
    for m in events:
        ax.axvspan(m["stream_time_trigger_s"], m["stream_time_end_s"], color="#d62728", alpha=0.12)
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, max(times[-1] if times else 1, 1e-3))
    ax.set_xlabel("Waktu video (detik)")
    ax.set_ylabel("Skor")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


def run(video_path, threshold, save_events, progress=gr.Progress()):
    if not video_path:
        raise gr.Error("Upload video dulu.")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise gr.Error("Video tidak bisa dibuka.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    work = Path(tempfile.mkdtemp(prefix="satpamku_"))
    events_dir = None if save_events else work / "events"
    pipeline = SatpamPipeline(
        ENGINE, fps, DEVICE, threshold=threshold, det_model=ARGS.det_model,
        reid_model=ARGS.reid_model, det_conf=ARGS.det_conf)
    recorder = LiveRecorder(Path(video_path).stem, fps, threshold=threshold,
                            pre_seconds=3.0, post_seconds=3.0, events_dir=events_dir,
                            role_fn=pipeline.role_scores)
    out_video = work / f"{Path(video_path).stem}_hasil.mp4"
    writer = None
    times, scene, id_series, all_ids = [], [], {}, set()

    fi = 0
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
        out = annotate(frame, res, threshold)
        if writer is None:
            h, w = out.shape[:2]
            writer = open_writer(out_video, fps, (w, h))
        writer.write(out)
        fi += 1
        if total and fi % 15 == 0:
            progress(min(fi / total, 1.0), desc=f"Tracking + VadCLIP di GPU... ({fi}/{total} frame)")
    cap.release()
    recorder.finish()
    if writer is not None:
        writer.release()
    if not times:
        raise gr.Error("Video terlalu pendek: butuh minimal ~5 detik untuk konteks VadCLIP.")

    events = [json.loads((d / "meta.json").read_text(encoding="utf-8")) for d in recorder.saved]
    rows, gallery = [], []
    for n, (d, m) in enumerate(zip(recorder.saved, events), 1):
        sid = m.get("suspect_track_id")
        who = f"ID {sid}" if sid is not None else "belum jelas"
        others = "; ".join(describe_person(p) for p in m["persons"])
        rows.append([n, _fmt_time(m["stream_time_trigger_s"]), _fmt_time(m["stream_time_end_s"]),
                     m["peak_score"], f"{m['predicted_class_id']} ({m['predicted_class']})",
                     who, others or "-", str(d) if save_events else "(tidak disimpan)"])
        snap = d / "snapshot_annotated.jpg"
        if snap.is_file():
            gallery.append((str(snap), f"#{n} {_fmt_time(m['stream_time_trigger_s'])} - "
                                       f"{m['predicted_class_id']} - pelaku? {who}"))
        if sid is not None and (d / f"person_{sid}.jpg").is_file():
            gallery.append((str(d / f"person_{sid}.jpg"), f"#{n} crop dugaan pelaku ID {sid}"))

    fig = make_plot(times, scene, id_series, events, threshold)
    summary = (
        f"**Durasi:** {_fmt_time(fi / fps)}  ·  **FPS:** {fps:.1f}  ·  "
        f"**Orang (ID unik):** {len(all_ids)}  ·  **Skor adegan tertinggi:** {max(scene):.3f}  ·  "
        f"**Event:** {len(events)}"
    )
    if save_events and events:
        summary += "\n\nEvent disimpan ke `events/pending/` dengan status *pending* untuk divalidasi."
    if not events:
        summary += "\n\nTidak ada bagian yang melewati batas."
    return summary, fig, rows, gallery, str(out_video)


def build_ui():
    with gr.Blocks(title="Satpamku - Uji Video") as demo:
        gr.Markdown("# Satpamku: Uji Deteksi Kejahatan dari Video\n"
                    "Alur: **YOLO + BoxMOT** memberi ID tiap orang → **VadCLIP** menilai adegan "
                    "(kapan) dan tiap ID (siapa). Skor 0–1 per ~0,5 detik; makin tinggi makin mencurigakan.")
        with gr.Row():
            with gr.Column(scale=1):
                video = gr.Video(label="Upload video", sources=["upload"])
                threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Batas skor anomali adegan")
                save = gr.Checkbox(value=True, label="Simpan event ke events/pending (untuk dilabeli)")
                btn = gr.Button("Analisis", variant="primary")
            with gr.Column(scale=2):
                summary = gr.Markdown()
                plot = gr.Plot(label="Skor adegan & skor per ID")
        table = gr.Dataframe(
            headers=["#", "Mulai", "Selesai", "Skor puncak", "Dugaan jenis", "Dugaan pelaku",
                     "Semua ID (urut paling mungkin penyerang)", "Folder event"],
            label="Event terdeteksi", interactive=False, wrap=True)
        gallery = gr.Gallery(label="Snapshot event (kotak merah = dugaan pelaku) & crop pelaku",
                             columns=4, height="auto")
        out_file = gr.File(label="Unduh video beranotasi (kotak + ID)")
        btn.click(run, [video, threshold, save], [summary, plot, table, gallery, out_file])
    return demo


def main():
    global ENGINE, DEVICE, ARGS
    ap = argparse.ArgumentParser(description="Satpamku - web uji video")
    ap.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--host", default="127.0.0.1", help="Host IP server Gradio")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--det-model", default="yolo26s.pt")
    ap.add_argument("--reid-model", default="osnet_ain_x1_0_msmt17")
    ap.add_argument("--det-conf", type=float, default=0.3)
    ARGS = ap.parse_args()

    DEVICE = gpu_setup.activate_gpu(ARGS.gpu)
    ENGINE = VadEngine(ARGS.model_path, DEVICE)
    build_ui().queue().launch(server_name=ARGS.host, server_port=ARGS.port,
                              allowed_paths=[str(REPO_ROOT / "events")])


if __name__ == "__main__":
    main()
