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

from event_recorder import LiveRecorder
from satpam_pipeline import SatpamPipeline, draw_header, draw_people
from vad_engine import DEFAULT_MODEL_PATH, VadEngine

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
            with self.cond:
                self.queue.append(frame)
                self.cond.notify_all()
        self.cap.release()

    def read(self, timeout=5.0):
        with self.cond:
            end = time.time() + timeout
            while not self.queue and not self.ended and time.time() < end:
                self.cond.wait(0.05)
            if not self.queue:
                return None
            frame = self.queue.popleft()
            self.cond.notify_all()
            return frame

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
    ap.add_argument("--det-model", default="yolo26s.pt", help="Model YOLO deteksi orang")
    ap.add_argument("--reid-model", default="osnet_ain_x1_0_msmt17", help="Model ReID BoxMOT")
    ap.add_argument("--det-conf", type=float, default=0.3, help="Confidence minimal deteksi orang")
    ap.add_argument("--max-lost", type=float, default=3.0,
                    help="Detik ID dipertahankan saat orang hilang sesaat")
    ap.add_argument("--pre", type=float, default=5.0, help="Detik direkam sebelum kejadian")
    ap.add_argument("--post", type=float, default=5.0, help="Detik direkam setelah skor turun")
    ap.add_argument("--no-show", action="store_true", help="Jangan tampilkan jendela video")
    ap.add_argument("--display-width", type=int, default=960)
    args = ap.parse_args()

    if not args.source:
        ap.error("Isi --source dengan URL RTSP, atau set variabel SATPAM_RTSP.")

    device = gpu_setup.activate_gpu(args.gpu)
    engine = VadEngine(args.model_path, device)

    is_live = "://" in args.source
    source = args.source
    name = args.name or (urlsplit(source).hostname if is_live else os.path.basename(source)) or "cctv"
    print(f"[CCTV] Membuka {_mask_url(source)}")
    reader = StreamReader(source, is_live)
    reader.start()
    fps = reader.fps
    print(f"[CCTV] FPS kamera: {fps:.1f}")

    pipeline = SatpamPipeline(
        engine, fps, device, threshold=args.threshold, window=args.window,
        warmup=args.warmup, det_model=args.det_model, reid_model=args.reid_model,
        det_conf=args.det_conf, max_lost_seconds=args.max_lost)
    recorder = LiveRecorder(name, fps, threshold=args.threshold,
                            pre_seconds=args.pre, post_seconds=args.post,
                            role_fn=pipeline.role_scores)
    t_last, fps_proc = time.time(), 0.0
    window_name = f"Satpamku - {name}"

    try:
        while True:
            frame = reader.read()
            if frame is None:
                if reader.ended:
                    print("[CCTV] Video selesai.")
                    break
                continue

            res = pipeline.process(frame)
            recorder.push(frame, res)

            now = time.time()
            fps_proc = 0.9 * fps_proc + 0.1 / max(now - t_last, 1e-3)
            t_last = now

            if not args.no_show:
                h, w = frame.shape[:2]
                scale = args.display_width / w
                disp = cv2.resize(frame, (args.display_width, int(h * scale)))
                draw_people(disp, res, args.threshold, scale=scale)
                draw_header(disp, res, args.threshold, recording=recorder.recording,
                            fps_proc=fps_proc)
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
