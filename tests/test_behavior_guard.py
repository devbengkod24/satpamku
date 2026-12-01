"""Unit & integration tests untuk BehaviorGuard (Loitering, Running, Crowded)
dan integrasinya dengan SatpamPipeline, LiveRecorder, role_cues, dan label_app.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from behavior_guard import (
    BehaviorGuard,
    load_behavior_zone,
    save_behavior_zone,
)
from event_recorder import LiveRecorder
from role_cues import describe_person, describe_person_human, summarize_event_human
from satpam_pipeline import FrameResult, Person, SatpamPipeline, annotate
from vad_engine import LABELS, label_id
from zone_guard import ZoneGuard


def _frame(h: int = 480, w: int = 640) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 1] = 60
    return img


def _box_from_foot(fx: float, fy: float, bh: float, bw: float | None = None) -> tuple[float, float, float, float]:
    w = bh * 0.4 if bw is None else bw
    return (fx - w / 2.0, fy - bh, fx + w / 2.0, fy)


class TestBehaviorGuardCore(unittest.TestCase):
    def test_disabled_by_default(self):
        bg = BehaviorGuard()
        self.assertFalse(bg.enabled)
        st = bg.update([Person(1, (100, 100, 180, 300))], (480, 640, 3), time_s=1.0)
        self.assertFalse(st.has_alert)
        self.assertEqual(st.active_alerts, [])

    def test_running_scale_invariant_and_fps_invariant(self):
        # Uji 2 resolusi berbeda (360p vs 1080p) dan 2 FPS berbeda (4 FPS CPU vs 25 FPS GPU)
        for (h, w, bh, fps) in [
            (360, 640, 80.0, 4.0),
            (1080, 1920, 240.0, 25.0),
        ]:
            bg = BehaviorGuard(
                enable_running=True,
                run_speed_bh=1.8,
                run_sustain_seconds=0.5,
                enforce_schedule=False,
            )
            dt = 1.0 / fps
            # ID 1 berlari 2.4 BH/detik; ID 2 berjalan normal 0.8 BH/detik
            triggered_runner = False
            triggered_walker = False
            for k in range(int(fps * 1.5)):
                t = k * dt
                p1 = Person(1, _box_from_foot(50.0 + 2.4 * bh * t, h * 0.8, bh))
                p2 = Person(2, _box_from_foot(50.0 + 0.8 * bh * t, h * 0.85, bh))
                st = bg.update([p1, p2], (h, w, 3), time_s=t)
                if 1 in st.running_ids:
                    triggered_runner = True
                if 2 in st.running_ids:
                    triggered_walker = True
            self.assertTrue(triggered_runner, f"Runner gagal terdeteksi di {w}x{h} @ {fps} FPS")
            self.assertFalse(triggered_walker, f"Walker false alarm di {w}x{h} @ {fps} FPS")

    def test_running_rejects_bbox_height_jump_glitch_and_short_burst(self):
        bg = BehaviorGuard(
            enable_running=True,
            run_speed_bh=1.8,
            run_sustain_seconds=0.5,
            max_height_jump_ratio=0.45,
            enforce_schedule=False,
        )
        # Orang diam 1 detik, lalu 1 frame kakinya tiba-tiba terpotong (tinggi anjlok > 50%)
        for k in range(10):
            bg.update([Person(1, (200, 100, 280, 340))], (480, 640, 3), time_s=k * 0.1)
        st_glitch = bg.update([Person(1, (200, 100, 280, 210))], (480, 640, 3), time_s=1.0)
        self.assertEqual(st_glitch.running_ids, [])

        # Lonjakan kecepatan sangat singkat (0.2 detik < sustain 0.5 detik) tidak memicu
        bg.reset()
        bh = 100.0
        for k in range(3):
            t = k * 0.1
            st = bg.update([Person(1, _box_from_foot(100 + 3.0 * bh * t, 400, bh))], (480, 640, 3), time_s=t)
            self.assertEqual(st.running_ids, [])

    def test_running_preserves_state_across_non_det_frames_and_monitors_full_frame(self):
        # Zona Pantau kecil di kiri layar; pelari di kanan layar tetap harus terdeteksi Running!
        bg = BehaviorGuard(
            enable_running=True,
            enable_loitering=True,
            run_speed_bh=1.8,
            run_sustain_seconds=0.5,
            polygon_norm=[[0.0, 0.0], [0.25, 0.0], [0.25, 1.0], [0.0, 1.0]],
            enforce_schedule=False,
        )
        bh = 100.0
        last_st = None
        # Simulasikan 24 FPS video dengan deteksi hanya tiap 6 frame (4 FPS deteksi)
        for fi in range(40):
            t = fi / 24.0
            is_det = (fi % 6 == 0)
            if is_det:
                box = _box_from_foot(300.0 + 2.5 * bh * t, 400.0, bh)
            last_st = bg.update([Person(7, box)], (480, 640, 3), time_s=t, is_det_frame=is_det)
        self.assertIsNotNone(last_st)
        self.assertIn(7, last_st.running_ids)
        self.assertEqual(last_st.primary_alert, "Running")
        self.assertEqual(last_st.primary_suspect_id, 7)

    def test_loitering_full_frame_relative_radius_and_walk_away_reset(self):
        bg = BehaviorGuard(
            enable_loitering=True,
            loiter_seconds=10.0,
            loiter_radius_bh=2.5,
            enforce_schedule=False,
        )
        bh = 100.0
        # ID 1 diam / bergeser kecil <= 2.0 BH selama 11 detik -> Loitering
        # ID 2 berjalan terus keluar dari radius 2.5 BH -> tidak Loitering
        st = None
        for sec in range(12):
            t = float(sec)
            p1 = Person(1, _box_from_foot(200.0 + (sec % 2) * 80.0, 400.0, bh))
            p2 = Person(2, _box_from_foot(50.0 + sec * 60.0, 400.0, bh))
            st = bg.update([p1, p2], (480, 640, 3), time_s=t)
        self.assertIn(1, st.loitering_ids)
        self.assertNotIn(2, st.loitering_ids)
        self.assertEqual(st.primary_alert, "Loitering")
        self.assertEqual(st.primary_suspect_id, 1)

    def test_loitering_polygon_catches_pacing_inside_zone_and_ignores_outside(self):
        # Poligon Zona Pantau di bagian bawah layar (x: 0.1..0.9, y: 0.5..0.95)
        bg = BehaviorGuard(
            enable_loitering=True,
            loiter_seconds=8.0,
            polygon_norm=[[0.1, 0.5], [0.9, 0.5], [0.9, 0.95], [0.1, 0.95]],
            enforce_schedule=False,
        )
        bh = 80.0
        st = None
        for sec in range(10):
            t = float(sec)
            # ID 1 mondar-mandir lebar (400 px = 5x tinggi badan!) di DALAM poligon
            fx1 = 100.0 if sec % 2 == 0 else 500.0
            p_in = Person(1, _box_from_foot(fx1, 400.0, bh))
            # ID 2 diam mematung di LUAR poligon (y=180 < 240)
            p_out = Person(2, _box_from_foot(320.0, 180.0, bh))
            st = bg.update([p_in, p_out], (480, 640, 3), time_s=t)
        self.assertIn(1, st.loitering_ids)
        self.assertNotIn(2, st.loitering_ids)

    def test_loitering_grace_period_and_reid_merge_id(self):
        bg = BehaviorGuard(
            enable_loitering=True,
            loiter_seconds=10.0,
            loiter_grace_seconds=2.5,
            enforce_schedule=False,
        )
        bh = 100.0
        # ID 10 muncul pada t=0..5s
        for sec in range(6):
            bg.update([Person(10, _box_from_foot(300.0, 400.0, bh))], (480, 640, 3), time_s=float(sec))
        # Hilang 1.5 detik (masih <= grace 2.5s), muncul lagi dengan ID tentatif 99 di t=6.5
        bg.update([], (480, 640, 3), time_s=6.0)
        bg.update([Person(99, _box_from_foot(310.0, 400.0, bh))], (480, 640, 3), time_s=6.5)
        # Re-ID menyatukan 99 -> 10
        bg.merge_id(99, 10)
        # Di t=10.5 durasi kumulatif sejak t=0 sudah 10.5s >= 10s -> langsung Loitering!
        st = bg.update([Person(10, _box_from_foot(305.0, 400.0, bh))], (480, 640, 3), time_s=10.5)
        self.assertIn(10, st.loitering_ids)

    def test_crowded_dwell_and_proximity_clustering(self):
        bh = 100.0
        # 1) Tanpa clustering: 5 orang tersebar di 1 layar
        spread_people = [
            Person(i + 1, _box_from_foot(60.0 + i * 320.0, 400.0, bh))
            for i in range(5)
        ]
        bg_area = BehaviorGuard(
            enable_crowd=True,
            crowd_min_people=5,
            crowd_dwell_seconds=2.0,
            crowd_cluster_only=False,
            enforce_schedule=False,
        )
        # t=0.0 dan t=1.0 (< 2.0s dwell) -> belum trigger
        self.assertFalse(bg_area.update(spread_people, (480, 1600, 3), time_s=0.0).is_crowded)
        self.assertFalse(bg_area.update(spread_people, (480, 1600, 3), time_s=1.0).is_crowded)
        # t=2.2 (>= 2.0s dwell) -> trigger Crowded, primary_suspect_id = None
        st_area = bg_area.update(spread_people, (480, 1600, 3), time_s=2.2)
        self.assertTrue(st_area.is_crowded)
        self.assertEqual(st_area.crowd_count, 5)
        self.assertEqual(st_area.primary_alert, "Crowded")
        self.assertIsNone(st_area.primary_suspect_id)

        # 2) Dengan proximity clustering ("kerumunan rapat saja"):
        bg_cluster = BehaviorGuard(
            enable_crowd=True,
            crowd_min_people=5,
            crowd_dwell_seconds=2.0,
            crowd_cluster_only=True,
            crowd_cluster_radius_bh=2.5,
            enforce_schedule=False,
        )
        # 5 orang tersebar jarak 320px (> 2.5 * 100px) -> TIDAK boleh trigger
        for t in (0.0, 1.0, 2.5, 3.5):
            st_sp = bg_cluster.update(spread_people, (480, 1600, 3), time_s=t)
            self.assertFalse(st_sp.is_crowded)
            self.assertEqual(st_sp.crowd_count, 1)

        # 5 orang berdekatan jarak 60px (<= 2.5 * 100px) -> HARUS trigger setelah dwell
        tight_people = [
            Person(i + 10, _box_from_foot(300.0 + i * 60.0, 400.0, bh))
            for i in range(5)
        ]
        bg_cluster.reset()
        self.assertFalse(bg_cluster.update(tight_people, (480, 1600, 3), time_s=0.0).is_crowded)
        st_tight = bg_cluster.update(tight_people, (480, 1600, 3), time_s=2.3)
        self.assertTrue(st_tight.is_crowded)
        self.assertEqual(st_tight.crowd_count, 5)
        self.assertEqual(len(st_tight.crowd_ids), 5)

    def test_schedule_overnight_and_memory_pruning(self):
        bg = BehaviorGuard(
            enable_loitering=True,
            loiter_seconds=5.0,
            active_hours="22:00-06:00",
            enforce_schedule=True,
        )
        bh = 100.0
        day_dt = datetime(2026, 11, 26, 14, 0)
        night_dt = datetime(2026, 11, 26, 23, 30)

        # Siang hari: nonaktif -> tidak memicu
        for sec in range(7):
            st_day = bg.update([Person(1, _box_from_foot(300, 400, bh))], (480, 640, 3), time_s=float(sec), now=day_dt)
            self.assertEqual(st_day.loitering_ids, [])

        # Malam hari: aktif -> memicu
        st_night = bg.update([Person(1, _box_from_foot(300, 400, bh))], (480, 640, 3), time_s=7.0, now=night_dt)
        self.assertIn(1, st_night.loitering_ids)

        # Setelah 60 detik kosong, state ID 1 dibersihkan (anti memory leak)
        bg.update([], (480, 640, 3), time_s=70.0, now=night_dt)
        self.assertNotIn(1, bg._anchor)
        self.assertNotIn(1, bg._last_seen_at)

    def test_save_and_load_behavior_zone_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "teras.json"
            pts = [[0.1, 0.2], [0.8, 0.2], [0.8, 0.9], [0.1, 0.9]]
            saved = save_behavior_zone(p, pts, active_hours="22:00-06:00", loiter_seconds=20.0, crowd_min_people=6)
            self.assertTrue(saved.is_file())
            loaded = load_behavior_zone(saved)
            self.assertEqual(loaded["name"], "teras")
            self.assertEqual(loaded["active_hours"], "22:00-06:00")
            self.assertEqual(loaded["loiter_seconds"], 20.0)
            self.assertEqual(loaded["crowd_min_people"], 6)
            self.assertEqual(len(loaded["polygon_norm"]), 4)


class TestPipelineRecorderAndLabelsIntegration(unittest.TestCase):
    def _dummy_tracker(self, rows_by_call: list[np.ndarray]):
        class _T:
            tracker_name = "DummyTracker"
            last_remaps = {}

            def __init__(self, seq):
                self._seq = seq
                self._i = 0

            def configure_stream(self, fps):
                pass

            def update(self, frame, timestamp_s=None):
                idx = min(self._i, len(self._seq) - 1)
                self._i += 1
                return self._seq[idx]

        return _T(rows_by_call)

    def test_priority_zone_over_vadclip_over_behavior_and_meta_json(self):
        frame = _frame()
        with tempfile.TemporaryDirectory() as tmp:
            events_dir = Path(tmp) / "pending"

            # 1) Co-trigger: Zona Pagar + Running -> Zona Pagar (Burglary) menang, Running tetap tercatat!
            rec1 = LiveRecorder("cam1", fps=10.0, pre_seconds=0.0, post_seconds=0.2, events_dir=events_dir)
            p_both = Person(5, (200, 100, 280, 340))
            res_zone_run = FrameResult(
                0, 0.0, [p_both],
                intrusion_ids=[5], inside_zone_ids=[5],
                running_ids=[5], behavior_alerts=["Running"],
                crime="Burglary", crime_share=1.0, raw_crime="FenceIntrusion",
                suspect_id=5, trigger_source="fence_roi+behavior", is_alert=True,
            )
            rec1.push(frame, res_zone_run)
            ev_dir1 = rec1.finish()
            meta1 = json.loads((ev_dir1 / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta1["predicted_class"], "Burglary")
            self.assertEqual(meta1["predicted_raw_class"], "FenceIntrusion")
            self.assertEqual(meta1["trigger_source"], "fence_roi+behavior")
            self.assertEqual(meta1["behavior_alerts"], ["Running"])
            self.assertEqual(meta1["suspect_track_id"], 5)
            self.assertEqual(meta1["suspect_method"], "fence_roi")
            self.assertIn("berlari cepat", summarize_event_human(meta1))

            # 2) Co-trigger: VadCLIP (Fighting) + Running + Crowded -> VadCLIP (Fighting) menang!
            rec2 = LiveRecorder("cam1", fps=10.0, pre_seconds=0.0, post_seconds=0.2, events_dir=events_dir)
            probs = np.zeros(len(LABELS), dtype=np.float32)
            probs[LABELS.index("Fighting")] = 0.9
            probs[0] = 0.1
            res_vad_beh = FrameResult(
                0, 1.0, [Person(3, (150, 100, 230, 340))],
                new_snippet=True, scene_score=0.85, scene_probs=probs,
                running_ids=[3], crowd_ids=[3], crowd_count=6, is_crowded=True,
                behavior_alerts=["Running", "Crowded"],
                crime="Fighting", crime_share=0.9, raw_crime="Fighting",
                suspect_id=3, trigger_source="vadclip+behavior", is_alert=True,
            )
            rec2.push(frame, res_vad_beh)
            ev_dir2 = rec2.finish()
            meta2 = json.loads((ev_dir2 / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta2["predicted_class"], "Fighting")
            self.assertEqual(meta2["trigger_source"], "vadclip+behavior")
            self.assertEqual(meta2["behavior_alerts"], ["Running", "Crowded"])
            self.assertEqual(meta2["max_crowd_count"], 6)

            # 3) Pure Crowded -> kelas Crowded, suspect_track_id = None, file klip & snapshot ada!
            bg = BehaviorGuard(enable_crowd=True, crowd_min_people=5, crowd_dwell_seconds=0.0, enforce_schedule=False)
            rec3 = LiveRecorder(
                "cam1", fps=10.0, pre_seconds=0.0, post_seconds=0.2,
                events_dir=events_dir, behavior_guard=bg,
            )
            crowd_people = [Person(i + 1, _box_from_foot(80 + i * 90, 400, 120)) for i in range(5)]
            bst = bg.update(crowd_people, frame.shape, time_s=2.0)
            res_crowd = FrameResult(
                0, 2.0, crowd_people,
                crowd_ids=bst.crowd_ids, crowd_count=bst.crowd_count, is_crowded=True,
                behavior_alerts=["Crowded"], behavior_status=bst,
                crime="Crowded", crime_share=1.0, raw_crime="Crowded",
                suspect_id=None, trigger_source="behavior", is_alert=True,
            )
            rec3.push(frame, res_crowd)
            ev_dir3 = rec3.finish()
            self.assertTrue((ev_dir3 / "clip.mp4").is_file())
            self.assertTrue((ev_dir3 / "snapshot_annotated.jpg").is_file())
            meta3 = json.loads((ev_dir3 / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta3["predicted_class"], "Crowded")
            self.assertEqual(meta3["predicted_class_id"], "Kerumunan")
            self.assertEqual(meta3["trigger_source"], "behavior")
            self.assertIsNone(meta3["suspect_track_id"])
            self.assertEqual(meta3["suspect_method"], "behavior_crowd")
            self.assertEqual(meta3["max_crowd_count"], 5)
            self.assertIn("Kerumunan", summarize_event_human(meta3))

            # Uji annotate + describe_person_human tidak error
            vis = annotate(frame, res_crowd, threshold=0.5, behavior_guard=bg)
            self.assertGreater(vis.shape[0], frame.shape[0])
            self.assertIn("kerumunan", describe_person_human(meta3["persons"][0]).lower())
            self.assertIn("kerumunan", describe_person(meta3["persons"][0]).lower())

    def test_pipeline_merges_behavior_guard_and_evaluates_without_vadclip_warmup(self):
        bg = BehaviorGuard(
            enable_running=True,
            enable_loitering=True,
            run_speed_bh=1.8,
            run_sustain_seconds=0.4,
            loiter_seconds=5.0,
            enforce_schedule=False,
        )
        bh = 100.0
        # 10 frame @ 10 FPS: ID 1 lari cepat 2.5 BH/dtk; precomputed_snippets={} -> VadCLIP None
        seq = [
            np.array([[*_box_from_foot(50 + 2.5 * bh * (k * 0.1), 400, bh), 1, 0.9, 0, 0]], dtype=np.float32)
            for k in range(10)
        ]
        pipe = SatpamPipeline(
            engine=None,
            fps=10.0,
            device="cpu",
            process_fps=10.0,
            behavior_guard=bg,
            tracker=self._dummy_tracker(seq),
            precomputed_snippets={},
        )
        frame = _frame()
        results = [pipe.process(frame, timestamp_s=k * 0.1) for k in range(10)]
        self.assertTrue(any(r.is_alert and r.crime == "Running" and r.suspect_id == 1 for r in results))

        # Uji _merge_track_ids meneruskan merge ke behavior_guard
        bg._anchor[9] = (1.0, 200.0, 400.0)
        pipe._merge_track_ids({9: 1})
        self.assertNotIn(9, bg._anchor)
        self.assertIn(1, bg._anchor)

    def test_labels_and_label_app_choices(self):
        import label_app

        self.assertEqual(label_id("Running"), "Berlari Cepat")
        self.assertEqual(label_id("Loitering"), "Berlama-lama")
        self.assertEqual(label_id("Crowded"), "Kerumunan")
        self.assertIn("Berlari Cepat (Running)", label_app.CLASS_CHOICES)
        self.assertIn("Berlama-lama (Loitering)", label_app.CLASS_CHOICES)
        self.assertIn("Kerumunan (Crowded)", label_app.CLASS_CHOICES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
