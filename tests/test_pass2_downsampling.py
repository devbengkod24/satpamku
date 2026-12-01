"""Pengujian downsampling Pass 2 (anti-jebakan 50/60 FPS) & max_record_fps LiveRecorder."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from event_recorder import LiveRecorder
from satpam_pipeline import FrameResult, Person, SatpamPipeline
from vad_engine import LABELS, snippet_stride
from web_app import PASS2_MAX_FPS, _compute_pass2_step


class _StubTracker:
    def __init__(self):
        self.tracker_name = "stub"
        self.last_remaps = {}
        self.calls = 0

    def configure_stream(self, fps: float) -> None:
        self.fps = fps

    def update(self, frame, timestamp_s: float | None = None):
        self.calls += 1
        return np.array([[100.0, 80.0, 180.0, 280.0, 1.0, 0.9, 0.0, 0.0]], dtype=np.float32)

    def gallery_stats(self):
        return {"reid_merges": 0}


class TestPass2Downsampling(unittest.TestCase):
    def test_compute_pass2_step_for_common_fps(self):
        # Video CCTV standar (<= 15 FPS) tidak di-skip
        self.assertEqual(_compute_pass2_step(10.0), 1)
        self.assertEqual(_compute_pass2_step(15.0), 1)

        # Video FPS tinggi di-downsample ke sekitar ~10-12.5 FPS
        self.assertEqual(_compute_pass2_step(24.0), 2)
        self.assertEqual(_compute_pass2_step(25.0), 2)
        self.assertEqual(_compute_pass2_step(30.0), 3)
        self.assertEqual(_compute_pass2_step(50.0), 4)
        self.assertEqual(_compute_pass2_step(59.94), 5)
        self.assertEqual(_compute_pass2_step(60.0), 5)

        # Tidak boleh turun di bawah min_fps (process_fps)
        step = _compute_pass2_step(30.0, max_fps=PASS2_MAX_FPS, min_fps=12.0)
        self.assertGreaterEqual(30.0 / step, 12.0)

    def test_precomputed_snippets_zero_drift_when_downsampled(self):
        native_fps = 59.94
        native_stride = snippet_stride(native_fps)   # 32 frame (~0.534 dtk)
        snippet_s = native_stride / native_fps
        step = _compute_pass2_step(native_fps, max_fps=PASS2_MAX_FPS, min_fps=4.0)
        pass2_fps = native_fps / step

        # Buat 120 snippet precomputed dengan skor unik per indeks
        probs_fight = np.zeros(len(LABELS), dtype=np.float32)
        probs_fight[LABELS.index("Fighting")] = 1.0
        precomputed = {
            k: (round(0.1 + 0.005 * k, 4), probs_fight, "Fighting", 1.0, "Fighting")
            for k in range(8, 120)
        }

        pipe = SatpamPipeline(
            engine=None,
            fps=pass2_fps,
            device="cpu",
            process_fps=4.0,
            enable_id_vad=False,
            tracker=_StubTracker(),
            precomputed_snippets=precomputed,
            precomputed_snippet_seconds=snippet_s,
        )

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        seen_snips: list[tuple[int, float | None]] = []
        # Simulasi 45 detik video @ 59.94 FPS (2697 frame) dengan lompatan step=5
        for cur_fi in range(0, 2700, step):
            res = pipe.process(frame, timestamp_s=cur_fi / native_fps)
            if res.new_snippet and res.scene_score is not None:
                expected_k = cur_fi // native_stride
                self.assertAlmostEqual(res.scene_score, precomputed[expected_k][0], places=4)
                seen_snips.append((expected_k, res.scene_score))

        # Pastikan tidak ada drift di ujung video (detik ~45)
        self.assertGreater(len(seen_snips), 70)
        self.assertEqual(seen_snips[-1][0], (2695 // native_stride))

        # Lompat ke jendela baru dan reset kursor
        pipe.reset_precomputed_cursor()
        jump_fi = 100 * native_stride
        res_jump = pipe.process(frame, timestamp_s=jump_fi / native_fps)
        self.assertTrue(res_jump.new_snippet)
        self.assertAlmostEqual(res_jump.scene_score, precomputed[100][0], places=4)

    def test_live_recorder_max_record_fps_caps_buffer_and_clip(self):
        with tempfile.TemporaryDirectory() as td:
            rec = LiveRecorder(
                "cam60",
                fps=60.0,
                threshold=0.5,
                pre_seconds=2.0,
                post_seconds=1.0,
                cooldown_seconds=5.0,
                events_dir=td,
                max_record_fps=12.0,
            )
            self.assertEqual(rec.record_stride, 5)
            self.assertAlmostEqual(rec.record_fps, 12.0, places=3)
            self.assertEqual(rec.pre_frames, 24)

            frame = np.full((360, 640, 3), 40, dtype=np.uint8)
            probs = np.zeros(len(LABELS), dtype=np.float32)
            probs[LABELS.index("Fighting")] = 1.0

            # 2 detik normal (120 frame @ 60 FPS) -> buffer hanya menyimpan 24 frame JPEG (12 FPS)
            for i in range(120):
                res = FrameResult(i, i / 60.0, [Person(1, (100, 60, 200, 300))],
                                  new_snippet=(i % 32 == 0), scene_score=0.1, scene_probs=probs)
                rec.push(frame, res)
            self.assertEqual(len(rec.buffer), 24)

            # 2 detik anomali + 1.2 detik normal (selesai via post_seconds)
            saved_dir = None
            for i in range(120, 320):
                is_hit = i < 240
                res = FrameResult(
                    i, i / 60.0, [Person(1, (100, 60, 200, 300))],
                    new_snippet=True,
                    scene_score=0.85 if is_hit else 0.1,
                    scene_probs=probs,
                    suspect_id=1 if is_hit else None,
                    crime="Fighting" if is_hit else "Normal",
                    crime_share=1.0 if is_hit else 0.0,
                    is_alert=is_hit,
                )
                out = rec.push(frame, res)
                if out is not None:
                    saved_dir = out
                    break

            self.assertIsNotNone(saved_dir)
            meta = json.loads((saved_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(meta["duration_s"], 3.0, delta=0.2)
            self.assertAlmostEqual(meta["stream_time_start_s"], 0.0, delta=0.2)

            cap = cv2.VideoCapture(str(saved_dir / "clip.mp4"))
            clip_fps = cap.get(cv2.CAP_PROP_FPS)
            clip_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            self.assertAlmostEqual(clip_fps, 12.0, delta=0.5)
            # 2 dtk pre + 3 dtk event @ 12 FPS ~= 60 frame (bukan 300 frame @ 60 FPS)
            self.assertLess(clip_frames, 80)
            self.assertGreater(clip_frames, 45)


if __name__ == "__main__":
    unittest.main()
