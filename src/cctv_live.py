"""Satpamku live: CCTV (RTSP) -> BoxMOT (ID orang) -> VadCLIP (kapan & siapa), GPU 0.

Contoh:
    python src/cctv_live.py --source "rtsp://user:pass@192.168.1.10:554/stream1" --name teras
    python src/cctv_live.py --source contoh.mp4          # uji pakai file video

Supaya password kamera tidak tersimpan di riwayat terminal, URL juga bisa
diberikan lewat variabel lingkungan SATPAM_RTSP:
    $env:SATPAM_RTSP = "rtsp://user:pass@192.168.1.10:554/stream1"
    python src/cctv_live.py

Tekan 'q' atau Esc di jendela video untuk berhenti.
"""

# Pilih GPU (default 0) SEBELUM torch/model di-import.
import gpu_setup
gpu_setup.select_gpu(gpu_setup.gpu_from_argv())

import argparse
import collections
import os
import threading
import time
from urllib.parse import urlsplit

import cv2

from behavior_guard import BehaviorGuard, load_behavior_zone
from event_recorder import LiveRecorder
from satpam_pipeline import SatpamPipeline, draw_header, draw_people
from vad_engine import (
    CLASS_GROUPS, DEFAULT_ACTIVE_GROUPS, DEFAULT_MODEL_PATH, VadEngine,
    label_id, normalize_active_groups,
)
from zone_guard import load_zone

# RTSP lewat TCP lebih stabil daripada UDP (frame tidak pecah).
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")


def _mask_url(src: str) -> str:
    """Sembunyikan password saat mencetak URL."""
    try:
        u = urlsplit(src)
        if u.password:
            return src.replace(f":{u.password}@", ":****@")
    except ValueError:
        pass
    return src


class StreamReader(threading.Thread):
    """Membaca stream di thread terpisah + reconnect otomatis.

    Untuk RTSP, frame lama dibuang bila pemrosesan tertinggal, supaya
    tampilan tetap real-time. Untuk file video, semua frame diproses.
    """

    def __init__(self, source, is_live):
        super().__init__(daemon=True)
        self.source, self.is_live = source, is_live
        self.queue = collections.deque(maxlen=64 if is_live else 256)
        self.cond = threading.Condition()
        self.stopped = False
        self.ended = False
        self.t0 = time.monotonic()
        self.cap = self._open()
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0

    def _open(self):
        cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise RuntimeError(f"Tidak bisa membuka sumber: {_mask_url(str(self.source))}")
        return cap

    def run(self):
        while not self.stopped:
            if not self.is_live:
                with self.cond:
                    while len(self.queue) >= self.queue.maxlen and not self.stopped:
                        self.cond.wait(0.05)
            ok, frame = self.cap.read()
            if not ok:
                if not self.is_live:
                    self.ended = True
                    break
                print("[CCTV] Stream terputus, mencoba menyambung ulang dalam 3 detik...")
                self.cap.release()
                time.sleep(3)
                try:
                    self.cap = self._open()
                except RuntimeError:
                    continue
                continue
            ts = (time.monotonic() - self.t0) if self.is_live else None
            with self.cond:
                self.queue.append((frame, ts))
                self.cond.notify_all()
        self.cap.release()

    def read(self, timeout=5.0):
        with self.cond:
            end = time.time() + timeout
            while not self.queue and not self.ended and time.time() < end:
                self.cond.wait(0.05)
            if not self.queue:
                return None, None
            item = self.queue.popleft()
            self.cond.notify_all()
            return item

    def stop(self):
        self.stopped = True


def main():
    ap = argparse.ArgumentParser(description="Satpamku - deteksi kejahatan CCTV live")
    ap.add_argument("--source", default=os.environ.get("SATPAM_RTSP"),
                    help="URL RTSP kamera (atau path file video untuk uji)")
    ap.add_argument("--name", default=None, help="Nama kamera, dipakai di nama folder event")
    ap.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    ap.add_argument("--gpu", type=int, default=0, help="Index GPU (default 0)")
    ap.add_argument("--threshold", type=float, default=0.5, help="Batas skor anomali adegan")
    ap.add_argument("--window", type=int, default=64,
                    help="Jumlah snippet konteks adegan (64 x 0,53 dtk = ~34 dtk)")
    ap.add_argument("--warmup", type=int, default=8,
                    help="Minimal snippet sebelum boleh memicu event")
    ap.add_argument("--det-model", default="auto",
                    help="Model YOLO deteksi orang (auto: pilih .onnx/yolo26n di CPU, yolo26s.pt di GPU)")
    ap.add_argument("--reid-model", default="auto",
                    help="Model ReID BoxMOT / path .onnx|.pt (auto: osnet_ain di GPU, osnet_x0_25 di CPU)")
    ap.add_argument("--tracker", default="auto", choices=["auto", "occluboost", "botsort", "bytetrack"],
                    help="Tracker Layer 1 BoxMOT (auto: occluboost di GPU, bytetrack di CPU)")
    ap.add_argument("--reid-ttl", type=float, default=600.0,
                    help="Durasi memori Global Re-ID keluar-masuk kamera dalam detik (default: 600 = 10 menit, 0 = mati)")
    ap.add_argument("--reid-thresh", type=float, default=0.68,
                    help="Ambang cosine similarity Global Re-ID Layer 2 (default: 0.68)")
    ap.add_argument("--no-gallery", action="store_true",
                    help="Nonaktifkan Layer 2 Global Re-ID Gallery")
    ap.add_argument("--imgsz", type=int, default=None,
                    help="Ukuran input YOLO (default: 480 di CPU, 960 di GPU)")
    ap.add_argument("--process-fps", type=float, default=None,
                    help="Target FPS deteksi+tracking (default: 8 di CPU, penuh di GPU)")
    ap.add_argument("--no-id-vad", action="store_true",
                    help="Nonaktifkan skor VadCLIP per crop ID (otomatis nonaktif di CPU)")
    ap.add_argument("--groups", "--classes", dest="groups", default=",".join(DEFAULT_ACTIVE_GROUPS),
                    help="Kategori grup aktif dipisah koma (Fighting,RoadAccidents,Arson,Burglary)")
    ap.add_argument("--zone", default=None,
                    help="Path atau nama file JSON Zona Pagar di configs/zones/ (dibuat lewat web_app)")
    ap.add_argument("--zone-hours", default=None,
                    help="Jadwal jam aktif Zona Pagar, mis. '22:00-06:00' (kosong = pakai preset/24 jam)")
    ap.add_argument("--zone-dwell", type=float, default=None,
                    help="Durasi minimal (detik) orang di dalam pagar sebelum memicu event")
    ap.add_argument("--enable-loitering", action="store_true",
                    help="Aktifkan deteksi Loitering (orang berlama-lama)")
    ap.add_argument("--loiter-sec", type=float, default=12.0,
                    help="Durasi minimal Loitering dalam detik (default: 12.0)")
    ap.add_argument("--loiter-radius", type=float, default=2.5,
                    help="Radius relatif tinggi badan untuk Loitering full-frame (default: 2.5)")
    ap.add_argument("--enable-running", action="store_true",
                    help="Aktifkan deteksi Running (orang berlari cepat)")
    ap.add_argument("--run-speed", type=float, default=1.8,
                    help="Ambang kecepatan lari dalam tinggi-badan/detik (default: 1.8)")
    ap.add_argument("--run-sustain", type=float, default=0.5,
                    help="Durasi minimal kecepatan tinggi dalam detik agar dianggap lari (default: 0.5)")
    ap.add_argument("--enable-crowd", action="store_true",
                    help="Aktifkan deteksi Crowded (kerumunan)")
    ap.add_argument("--crowd-min", type=int, default=5,
                    help="Jumlah minimal orang untuk memicu Kerumunan (default: 5)")
    ap.add_argument("--crowd-dwell", type=float, default=2.0,
                    help="Durasi minimal kerumunan dalam detik (default: 2.0)")
    ap.add_argument("--crowd-cluster", action="store_true",
                    help="Hanya hitung kerumunan rapat (jarak antar-orang <= 2.5x tinggi badan)")
    ap.add_argument("--behavior-zone", default=None,
                    help="Path atau nama preset JSON Zona Pantau di configs/behavior_zones/")
    ap.add_argument("--behavior-hours", default=None,
                    help="Jadwal jam aktif BehaviorGuard, mis. '22:00-06:00' (kosong = 24 jam)")
    ap.add_argument("--det-conf", type=float, default=0.25, help="Confidence minimal deteksi orang")
    ap.add_argument("--max-lost", type=float, default=4.0,
                    help="Detik ID dipertahankan Layer 1 saat orang hilang sesaat")
    ap.add_argument("--pre", type=float, default=5.0, help="Detik direkam sebelum kejadian")
    ap.add_argument("--post", type=float, default=5.0, help="Detik direkam setelah skor turun")
    ap.add_argument("--no-show", action="store_true", help="Jangan tampilkan jendela video")
    ap.add_argument("--display-width", type=int, default=960)
    args = ap.parse_args()

    if not args.source:
        ap.error("Isi --source dengan URL RTSP, atau set variabel SATPAM_RTSP.")

    device = gpu_setup.activate_gpu(args.gpu)
    engine = VadEngine(args.model_path, device)
    active_groups = normalize_active_groups(args.groups)
    grp_desc = ", ".join(
        f"{label_id(g)} ({'+'.join(CLASS_GROUPS[g])})" for g in active_groups
    )
    print(f"[CCTV] 4 Kategori aktif: {grp_desc}")

    zone_guard = None
    if args.zone:
        zone_guard = load_zone(
            args.zone,
            dwell_seconds=args.zone_dwell,
            active_hours=args.zone_hours,
            enforce_schedule=True,
        )
        print(f"[CCTV] Zona Pagar aktif: {zone_guard.name} ({len(zone_guard.polygon_norm)} titik, "
              f"dwell {zone_guard.dwell_seconds:.1f} dtk, jadwal {zone_guard.active_hours or '24 jam'})")

    behavior_guard = None
    if args.enable_loitering or args.enable_running or args.enable_crowd:
        bzone_pts = None
        bzone_name = "Zona Pantau"
        bzone_hours = args.behavior_hours
        loiter_sec = args.loiter_sec
        crowd_min = args.crowd_min
        if args.behavior_zone:
            bz = load_behavior_zone(args.behavior_zone)
            bzone_pts = bz["polygon_norm"]
            bzone_name = bz["name"]
            if bzone_hours is None:
                bzone_hours = bz.get("active_hours")
        behavior_guard = BehaviorGuard(
            enable_loitering=args.enable_loitering,
            enable_running=args.enable_running,
            enable_crowd=args.enable_crowd,
            loiter_seconds=loiter_sec,
            loiter_radius_bh=args.loiter_radius,
            run_speed_bh=args.run_speed,
            run_sustain_seconds=args.run_sustain,
            crowd_min_people=crowd_min,
            crowd_dwell_seconds=args.crowd_dwell,
            crowd_cluster_only=args.crowd_cluster,
            polygon_norm=bzone_pts,
            name=bzone_name,
            active_hours=bzone_hours,
            enforce_schedule=True,
        )
        b_feats = []
        if args.enable_loitering:
            b_feats.append(f"Loitering>={loiter_sec:.0f}dtk")
        if args.enable_running:
            b_feats.append(f"Running>={args.run_speed:.1f}BH/dtk")
        if args.enable_crowd:
            c_mode = "rapat" if args.crowd_cluster else "area"
            b_feats.append(f"Crowded>={crowd_min}org({c_mode})")
        b_scope = f"poligon {bzone_name} ({len(bzone_pts)} titik)" if bzone_pts and len(bzone_pts) >= 3 else "seluruh layar"
        print(f"[CCTV] BehaviorGuard aktif: {', '.join(b_feats)} | area: {b_scope} | "
              f"jadwal: {behavior_guard.active_hours or '24 jam'}")

    is_live = "://" in args.source
    source = args.source
    name = args.name or (urlsplit(source).hostname if is_live else os.path.basename(source)) or "cctv"
    print(f"[CCTV] Membuka {_mask_url(source)}")
    reader = StreamReader(source, is_live)
    reader.start()
    fps = reader.fps
    print(f"[CCTV] FPS kamera: {fps:.1f}")

    enable_id_vad = False if args.no_id_vad else None
    pipeline = SatpamPipeline(
        engine, fps, device, threshold=args.threshold, window=args.window,
        warmup=args.warmup, det_model=args.det_model, reid_model=args.reid_model,
        det_conf=args.det_conf, max_lost_seconds=args.max_lost,
        imgsz=args.imgsz, tracker_type=args.tracker, process_fps=args.process_fps,
        enable_id_vad=enable_id_vad, active_groups=active_groups,
        zone_guard=zone_guard, behavior_guard=behavior_guard,
        gallery_ttl_seconds=0.0 if args.no_gallery else args.reid_ttl,
        gallery_sim_thresh=args.reid_thresh,
        enable_gallery=not args.no_gallery and args.reid_ttl > 0)
    recorder = LiveRecorder(name, fps, threshold=args.threshold,
                            pre_seconds=args.pre, post_seconds=args.post,
                            role_fn=pipeline.role_scores, active_groups=active_groups,
                            tracker_name=pipeline.tracker.tracker_name,
                            zone_guard=zone_guard, behavior_guard=behavior_guard,
                            max_record_fps=12.0 if str(device) == "cpu" else None)
    t_last, fps_proc = time.time(), 0.0
    window_name = f"Satpamku - {name}"

    try:
        while True:
            frame, frame_ts = reader.read()
            if frame is None:
                if reader.ended:
                    print("[CCTV] Video selesai.")
                    break
                continue

            res = pipeline.process(frame, timestamp_s=frame_ts)
            recorder.push(frame, res)

            now = time.time()
            fps_proc = 0.9 * fps_proc + 0.1 / max(now - t_last, 1e-3)
            t_last = now

            if not args.no_show:
                h, w = frame.shape[:2]
                scale = args.display_width / w
                disp = cv2.resize(frame, (args.display_width, int(h * scale)))
                if zone_guard is not None and zone_guard.enabled:
                    zone_guard.draw(disp, triggered=bool(res.intrusion_ids))
                if behavior_guard is not None and behavior_guard.enabled:
                    behavior_guard.draw(disp, status=res.behavior_status)
                draw_people(disp, res, args.threshold, scale=scale)
                disp = draw_header(disp, res, args.threshold, recording=recorder.recording,
                                   fps_proc=fps_proc, add_banner=True)
                cv2.imshow(window_name, disp)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        recorder.finish()
        reader.stop()
        if not args.no_show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
