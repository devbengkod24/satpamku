from __future__ import annotations

import os
import time
from typing import Protocol


class FrameSource(Protocol):
    def open(self) -> bool: ...
    def read_frame(self) -> float | None: ...
    def close(self) -> None: ...


class SimulatedFrameSource:
    """Paced synthetic frame ticker used when STREAM_MODE=sim."""

    def __init__(self, target_fps: int = 15) -> None:
        self.target_fps = max(1, target_fps)
        self._opened = False
        self._last_ts = 0.0

    def open(self) -> bool:
        self._opened = True
        self._last_ts = time.monotonic()
        return True

    def read_frame(self) -> float | None:
        if not self._opened:
            return None
        interval = 1.0 / self.target_fps
        elapsed = time.monotonic() - self._last_ts
        if elapsed < interval:
            time.sleep(interval - elapsed)
        self._last_ts = time.monotonic()
        return time.time()

    def close(self) -> None:
        self._opened = False


class RtspFrameSource:
    """Live RTSP reader connected to MediaMTX with frame-drop behavior."""

    def __init__(
        self,
        rtsp_url: str,
        target_fps: int = 15,
        fallback_url: str | None = None,
    ) -> None:
        self.rtsp_url = rtsp_url
        self.fallback_url = fallback_url
        self.target_fps = max(1, target_fps)
        self._cap = None
        self._last_ts = 0.0
        self.last_jpeg: bytes | None = None
        self._last_encode_ts = 0.0

    def _try_open(self, url: str) -> bool:
        import cv2

        # Force TCP transport so Docker bridge networks do not drop UDP RTP packets.
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000"
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            return False
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self._last_ts = time.monotonic()
        return True

    def open(self) -> bool:
        if self._try_open(self.rtsp_url):
            return True
        if self.fallback_url and self.fallback_url != self.rtsp_url:
            return self._try_open(self.fallback_url)
        return False

    def read_frame(self) -> float | None:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok:
            return None
        now_mono = time.monotonic()
        # Encode a compact thumbnail every ~1.2s for live dashboard preview without hurting throughput.
        if now_mono - self._last_encode_ts >= 1.2:
            import cv2

            thumb = cv2.resize(frame, (352, 288))
            enc_ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
            if enc_ok:
                self.last_jpeg = buf.tobytes()
            self._last_encode_ts = now_mono

        # Pace processing FPS while letting OpenCV keep only the latest buffer slot.
        interval = 1.0 / self.target_fps
        elapsed = now_mono - self._last_ts
        if elapsed < interval:
            time.sleep(min(interval - elapsed, 0.05))
        self._last_ts = time.monotonic()
        return time.time()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def create_frame_source(
    mode: str,
    rtsp_url: str,
    target_fps: int,
    fallback_url: str | None = None,
) -> FrameSource:
    if mode.lower() == "rtsp":
        return RtspFrameSource(
            rtsp_url=rtsp_url,
            target_fps=target_fps,
            fallback_url=fallback_url,
        )
    return SimulatedFrameSource(target_fps=target_fps)
