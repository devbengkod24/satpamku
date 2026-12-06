from __future__ import annotations

import collections
import logging
import os
import signal
import sys
import threading
import time

from adapters.stream_source import create_frame_source
from adapters.telemetry import TelemetryCollector
from core.models import CameraAssignment
from core.state_store import RedisStateStore

NODE_ID = os.getenv("NODE_ID", "worker-gpu-1")
logging.basicConfig(
    level=logging.INFO,
    format=f"%(asctime)s [{NODE_ID}] %(levelname)s %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger(NODE_ID)


class CameraRunner:
    """Runs one camera stream in SHADOW (warmup, no alerts) or ACTIVE mode."""

    def __init__(
        self,
        cam: CameraAssignment,
        role: str,
        node_id: str,
        stream_mode: str,
        mediamtx_url: str,
        store: RedisStateStore,
    ) -> None:
        self.cam_id = cam.cam_id
        self.role = role  # "SHADOW" or "ACTIVE"
        self.epoch = cam.epoch
        self.target_fps = cam.effective_fps
        self.rtsp_url = f"{mediamtx_url.rstrip('/')}/{cam.rtsp_path}"
        self.fallback_rtsp_url = f"{mediamtx_url.rstrip('/')}/cam-demo"
        self.node_id = node_id
        self.stream_mode = stream_mode
        self.store = store
        self.ring_buffer: collections.deque[float] = collections.deque(maxlen=16)
        self.actual_fps = 0.0
        self._stop = threading.Event()
        self._shadow_notified = False
        self._thread = threading.Thread(target=self._run, name=f"cam-{cam.cam_id}", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def update(self, role: str, epoch: int, effective_fps: int) -> None:
        if self.role != role:
            log.info("Camera %s transitioned %s -> %s (epoch=%d)", self.cam_id, self.role, role, epoch)
        self.role = role
        self.epoch = epoch
        self.target_fps = effective_fps

    def _run(self) -> None:
        warmup_frames = 6 if self.stream_mode == "rtsp" else 8
        source = create_frame_source(
            self.stream_mode,
            self.rtsp_url,
            self.target_fps,
            fallback_url=self.fallback_rtsp_url,
        )
        opened = False
        frame_window: collections.deque[float] = collections.deque(maxlen=30)

        while not self._stop.is_set():
            if not opened:
                opened = source.open()
                if not opened:
                    time.sleep(0.5)
                    continue
                log.info("Opened stream %s (%s mode) as %s", self.cam_id, self.stream_mode, self.role)

            ts = source.read_frame()
            if ts is None:
                source.close()
                opened = False
                time.sleep(0.3)
                continue

            self.ring_buffer.append(ts)
            frame_window.append(ts)
            if len(frame_window) >= 2:
                span = frame_window[-1] - frame_window[0]
                if span > 0:
                    self.actual_fps = round((len(frame_window) - 1) / span, 1)

            # Publish latest preview thumbnail only from the ACTIVE owner node.
            if self.role == "ACTIVE":
                jpeg = getattr(source, "last_jpeg", None)
                if jpeg is not None:
                    self.store.save_camera_snapshot(self.cam_id, jpeg, ttl_sec=6)
                    source.last_jpeg = None

            # Signal warmup completion once ring-buffer holds enough sequential frames.
            if self.role == "SHADOW" and not self._shadow_notified and len(self.ring_buffer) >= warmup_frames:
                if self.store.mark_shadow_ready(self.cam_id, self.node_id):
                    self._shadow_notified = True
                    log.info("SHADOW warmup ready for %s (%d frames buffered)", self.cam_id, len(self.ring_buffer))

        source.close()
        log.info("Stopped camera %s", self.cam_id)


def main() -> None:
    node_id = NODE_ID
    tier = os.getenv("NODE_TIER", "GPU").upper()
    hw_label = os.getenv("HW_LABEL", "RTX 4090 (Sim)" if tier == "GPU" else "CPU OpenVINO (Sim)")
    cap = int(os.getenv("NODE_CAP", "4"))
    vram_max = float(os.getenv("VRAM_MAX_GB", "24.0" if tier == "GPU" else "0.0"))
    stream_mode = os.getenv("STREAM_MODE", "sim").lower()
    mediamtx_url = os.getenv("MEDIAMTX_URL", "rtsp://mediamtx:8554")
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    hb_ttl = int(os.getenv("HB_TTL_SEC", "10"))

    store = RedisStateStore(redis_url=redis_url, hb_ttl_sec=hb_ttl)
    telemetry = TelemetryCollector(
        node_id=node_id,
        tier=tier,
        hw_label=hw_label,
        cap=cap,
        vram_max_gb=vram_max,
        stream_mode=stream_mode,
    )

    while True:
        try:
            if store.ping():
                break
        except Exception:
            log.info("Waiting for Redis at %s...", redis_url)
            time.sleep(1.0)

    runners: dict[str, CameraRunner] = {}
    running = True

    def _shutdown(*_args: object) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    log.info("Worker online (tier=%s, cap=%d, stream_mode=%s)", tier, cap, stream_mode)

    while running:
        try:
            desired_cameras = store.list_cameras()
            wanted: dict[str, tuple[CameraAssignment, str]] = {}

            for cam in desired_cameras:
                if cam.owner_node == node_id:
                    wanted[cam.cam_id] = (cam, "ACTIVE")
                elif cam.state == "MIGRATING" and cam.shadow_node == node_id:
                    wanted[cam.cam_id] = (cam, "SHADOW")

            # Stop cameras no longer assigned or shadowed to this node (prevents zombie processing).
            for cam_id in list(runners.keys()):
                if cam_id not in wanted:
                    runners.pop(cam_id).stop()

            for cam_id, (cam, role) in wanted.items():
                if cam_id not in runners:
                    runner = CameraRunner(cam, role, node_id, stream_mode, mediamtx_url, store)
                    runners[cam_id] = runner
                    runner.start()
                else:
                    runners[cam_id].update(role, cam.epoch, cam.effective_fps)

            active_fps_list = [
                r.actual_fps for r in runners.values() if r.role == "ACTIVE" and r.actual_fps > 0
            ]
            fps_avg = (
                sum(active_fps_list) / len(active_fps_list) if active_fps_list else 0.0
            )
            active_count = sum(1 for r in runners.values() if r.role == "ACTIVE")
            ctrl = store.get_node_control(node_id)
            metrics = telemetry.sample(active_cams=active_count, fps_avg=fps_avg, ctrl=ctrl)
            store.publish_heartbeat(metrics)
        except Exception as exc:
            log.exception("Reconciliation/heartbeat error: %s", exc)

        time.sleep(1.5)

    for runner in list(runners.values()):
        runner.stop()
    log.info("Worker shut down cleanly.")


if __name__ == "__main__":
    main()
