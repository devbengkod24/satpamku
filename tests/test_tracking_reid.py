"""Unit & integration tests untuk 2-Layer Tracking (BoxMOT + GlobalIDGallery)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from reid_gallery import GlobalIDGallery, is_grayscale_frame
from zone_guard import ZoneGuard


def _unit_vec(seed: int, dim: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _blend(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    v = alpha * a + (1.0 - alpha) * b
    return (v / np.linalg.norm(v)).astype(np.float32)


def _color_frame(h: int = 480, w: int = 640) -> np.ndarray:
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :, 0] = 40
    frame[:, :, 1] = 120
    frame[:, :, 2] = 200
    return frame


def _ir_frame(h: int = 480, w: int = 640) -> np.ndarray:
    frame = np.full((h, w, 3), 110, dtype=np.uint8)
    return frame


def _track_row(x1, y1, x2, y2, lid, conf=0.85, cls=0, det_idx=0) -> np.ndarray:
    return np.array([x1, y1, x2, y2, lid, conf, cls, det_idx], dtype=np.float32)


class TestGlobalIDGallery(unittest.TestCase):
    def test_reentry_within_10_minutes_keeps_same_global_id(self):
        person_a = _unit_vec(10)
        person_a_reentry = _blend(person_a, _unit_vec(99), 0.90)
        embs = {"current": person_a}

        def embed_fn(_frame, boxes):
            return np.tile(embs["current"], (len(boxes), 1))

        gal = GlobalIDGallery(embed_fn=embed_fn, ttl_seconds=600.0, sim_threshold=0.68)
        frame = _color_frame()

        # Orang A terlihat di t=0..5s sebagai local_id=1
        out1 = gal.remap(np.array([_track_row(200, 100, 280, 340, 1)]), frame, time_s=1.0)
        gid_initial = int(out1[0, 4])
        self.assertEqual(gid_initial, 1)

        # Orang A keluar kamera selama 9 menit (540 detik), lalu masuk lagi dari sisi lain
        # sebagai local_id=42
        embs["current"] = person_a_reentry
        out2 = gal.remap(np.array([_track_row(50, 110, 130, 350, 42)]), frame, time_s=541.0)
        self.assertEqual(int(out2[0, 4]), gid_initial)
        self.assertEqual(gal.reid_merges, 1)

    def test_reentry_after_ttl_expired_gets_new_id(self):
        person_a = _unit_vec(11)

        def embed_fn(_frame, boxes):
            return np.tile(person_a, (len(boxes), 1))

        gal = GlobalIDGallery(embed_fn=embed_fn, ttl_seconds=600.0)
        frame = _color_frame()

        out1 = gal.remap(np.array([_track_row(200, 100, 280, 340, 1)]), frame, time_s=1.0)
        gid1 = int(out1[0, 4])

        # Masuk lagi 615 detik kemudian (> 10 menit TTL) -> harus ID baru
        out2 = gal.remap(np.array([_track_row(200, 100, 280, 340, 9)]), frame, time_s=616.0)
        self.assertNotEqual(int(out2[0, 4]), gid1)
        self.assertEqual(gal.reid_merges, 0)

    def test_border_cropped_entry_reattaches_once_clean_in_frame(self):
        person_a = _unit_vec(21)
        noise_cropped = _unit_vec(22)
        state = {"vec": person_a}

        def embed_fn(_frame, boxes):
            return np.tile(state["vec"], (len(boxes), 1))

        gal = GlobalIDGallery(embed_fn=embed_fn, ttl_seconds=600.0, reattach_retry_interval_s=0.3)
        frame = _color_frame()

        # Rekam orang A secara bersih
        out1 = gal.remap(np.array([_track_row(240, 100, 330, 360, 1)]), frame, time_s=1.0)
        gid_a = int(out1[0, 4])

        # Keluar kamera, lalu masuk lagi di tepi kiri (terpotong: x1=0, aspect < 1.25 -> belum cocok)
        state["vec"] = noise_cropped
        out_edge = gal.remap(np.array([_track_row(0, 200, 90, 290, 5, conf=0.45)]), frame, time_s=30.0)
        gid_tentative = int(out_edge[0, 4])
        self.assertNotEqual(gid_tentative, gid_a)

        # 0.5 detik kemudian tubuh penuh sudah masuk ke frame -> re-attach ke gid_a!
        state["vec"] = _blend(person_a, _unit_vec(23), 0.92)
        out_full = gal.remap(np.array([_track_row(80, 110, 170, 360, 5, conf=0.88)]), frame, time_s=30.5)
        self.assertEqual(int(out_full[0, 4]), gid_a)
        self.assertEqual(gal.last_remaps.get(gid_tentative), gid_a)
        self.assertNotIn(gid_tentative, gal._entries)

    def test_same_frame_people_never_share_global_id(self):
        same_vec = _unit_vec(30)

        def embed_fn(_frame, boxes):
            return np.tile(same_vec, (len(boxes), 1))

        gal = GlobalIDGallery(embed_fn=embed_fn, ttl_seconds=600.0)
        frame = _color_frame()

        tracks = np.array([
            _track_row(80, 100, 160, 340, 1),
            _track_row(400, 100, 480, 340, 2),
        ])
        out = gal.remap(tracks, frame, time_s=1.0)
        self.assertNotEqual(int(out[0, 4]), int(out[1, 4]))

    def test_ambiguous_margin_rejects_false_merge(self):
        base = _unit_vec(40)
        orth1 = _unit_vec(41)
        orth2 = _unit_vec(42)
        # Buat dua orang sangat mirip (seperti dua orang berjaket hitam serupa)
        emb_a = _blend(base, orth1, 0.85)
        emb_b = _blend(base, orth2, 0.85)
        emb_q = base  # jaraknya hampir sama ke emb_a dan emb_b

        queue = []

        def embed_fn(_frame, boxes):
            out = [queue.pop(0) for _ in range(len(boxes))]
            return np.stack(out, axis=0)

        gal = GlobalIDGallery(embed_fn=embed_fn, ttl_seconds=600.0, sim_threshold=0.65, min_margin=0.05)
        frame = _color_frame()

        # Rekam A dan B lalu keduanya keluar
        queue.extend([emb_a, emb_b])
        gal.remap(
            np.array([
                _track_row(80, 100, 160, 340, 1),
                _track_row(400, 100, 480, 340, 2),
            ]),
            frame,
            time_s=1.0,
        )

        # Orang baru Q masuk dengan kemiripan hampir seri ke A dan B -> harus ditolak (ID baru)
        queue.append(emb_q)
        out = gal.remap(np.array([_track_row(250, 100, 330, 340, 9)]), frame, time_s=20.0)
        self.assertEqual(int(out[0, 4]), 3)
        self.assertEqual(gal.reid_merges, 0)

    def test_overlap_prevents_prototype_contamination(self):
        vec_a = _unit_vec(50)
        vec_b = _unit_vec(51)
        cur = {"vecs": [vec_a]}

        def embed_fn(_frame, boxes):
            return np.stack(cur["vecs"][: len(boxes)], axis=0)

        gal = GlobalIDGallery(embed_fn=embed_fn, ttl_seconds=600.0, refresh_interval_s=0.5, max_overlap_iou=0.30)
        frame = _color_frame()

        # A bersih
        gal.remap(np.array([_track_row(200, 100, 280, 340, 1)]), frame, time_s=1.0)
        self.assertEqual(gal._entries[1].obs_count, 1)

        # A dan B saling menumpuk parah (IoU > 0.5) -> bank fitur A tidak boleh tercemar vec_b
        cur["vecs"] = [vec_b, vec_b]
        gal.remap(
            np.array([
                _track_row(200, 100, 280, 340, 1),
                _track_row(210, 105, 290, 345, 2),
            ]),
            frame,
            time_s=3.0,
        )
        self.assertEqual(gal._entries[1].obs_count, 1)

    def test_ir_night_frame_raises_threshold_safely(self):
        self.assertFalse(is_grayscale_frame(_color_frame()))
        self.assertTrue(is_grayscale_frame(_ir_frame()))

        base = _unit_vec(60)
        orth = _unit_vec(61)
        # Buat vektor dengan cosine similarity persis ~0.70 terhadap base
        orth = orth - np.dot(orth, base) * base
        orth = orth / np.linalg.norm(orth)
        sim_target = 0.70
        query = (sim_target * base + np.sqrt(1.0 - sim_target**2) * orth).astype(np.float32)

        vec = {"v": base}

        def embed_fn(_frame, boxes):
            return np.tile(vec["v"], (len(boxes), 1))

        # Pada frame malam IR: sim_threshold (0.68) + ir_night_bonus (0.04) = 0.72 > 0.70 -> ditolak
        gal = GlobalIDGallery(embed_fn=embed_fn, ttl_seconds=600.0, sim_threshold=0.68, ir_night_bonus=0.04)
        ir = _ir_frame()
        gal.remap(np.array([_track_row(200, 100, 280, 340, 1)]), ir, time_s=1.0)
        vec["v"] = query
        out = gal.remap(np.array([_track_row(200, 100, 280, 340, 2)]), ir, time_s=5.0)
        self.assertEqual(int(out[0, 4]), 2)
        self.assertEqual(gal.reid_merges, 0)

    def test_selective_cpu_efficiency_skips_redundant_embeddings(self):
        vec_a = _unit_vec(70)

        def embed_fn(_frame, boxes):
            return np.tile(vec_a, (len(boxes), 1))

        gal = GlobalIDGallery(embed_fn=embed_fn, ttl_seconds=600.0, refresh_interval_s=2.0)
        frame = _color_frame()

        # Simulasikan 100 frame @ 10 FPS (10 detik) untuk 1 orang
        for i in range(100):
            gal.remap(np.array([_track_row(200, 100, 280, 340, 1)]), frame, time_s=i * 0.1)

        # Harus jauh di bawah 100 panggilan (sekitar ~5-6 refresh dalam 10 detik)
        self.assertLessEqual(gal.embed_calls, 8)
        self.assertGreaterEqual(gal.embed_calls, 4)


class TestZoneGuardMergeAndBoxMOTIntegration(unittest.TestCase):
    def test_zone_guard_merge_id_preserves_dwell_timer(self):
        zg = ZoneGuard(
            polygon_norm=[[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
            dwell_seconds=0.5,
            enforce_schedule=False,
        )

        class P:
            def __init__(self, tid, box):
                self.track_id = tid
                self.box = box

        # ID tentatif 2 masuk zona pada t=10.0
        trig1, _ = zg.update([P(2, (200, 100, 280, 340))], (480, 640, 3), time_s=10.0)
        self.assertEqual(trig1, [])

        # Layer 2 menyatukan ID 2 -> ID 1 pada t=10.3, lalu lanjut di t=10.6 -> langsung trigger!
        zg.merge_id(2, 1)
        trig2, inside2 = zg.update([P(1, (200, 100, 280, 340))], (480, 640, 3), time_s=10.6)
        self.assertEqual(trig2, [1])
        self.assertEqual(inside2, [1])

    def test_person_tracker_cpu_all_layer1_trackers_with_gallery_and_variable_dt(self):
        from person_tracker import PersonTracker

        vec_a = _unit_vec(88)

        def mock_embed(_frame, boxes):
            return np.tile(vec_a, (len(boxes), 1))

        # Uji real PersonTracker di CPU (auto-ONNX + ByteTrack + Layer 2 GlobalIDGallery)
        pt = PersonTracker(
            fps=10.0,
            device="cpu",
            det_model="auto",
            reid_model="auto",
            tracker_type="auto",
            gallery_ttl_seconds=600.0,
            gallery_embed_fn=mock_embed,
        )
        self.assertEqual(pt.tracker_type, "bytetrack")
        self.assertEqual(pt.det_backend, "onnx")
        self.assertTrue(pt.det_model_name.endswith(".onnx"))
        self.assertIn("osnet_x0_25_msmt17", pt.reid_model)
        self.assertIsNotNone(pt.gallery)

        # Uji integrasi langsung Layer 1 BoxMOT + Layer 2 Gallery pada skenario keluar 4 menit lalu balik
        frame = _color_frame()
        dets = np.array([[200, 100, 280, 340, 0.88, 0]], dtype=np.float32)
        empty = np.empty((0, 6), dtype=np.float32)

        t1 = pt.tracker.update(dets, frame, timestamp_s=0.0)
        t1 = pt.gallery.remap(t1, frame, time_s=0.0)
        self.assertEqual(len(t1), 1)
        gid1 = int(t1[0, 4])

        # Hilang 55 update (melebihi max_lost_frames Layer 1) lalu masuk lagi 4 menit kemudian
        for k in range(1, 56):
            pt.tracker.update(empty, frame, timestamp_s=k * 0.2)
            pt.gallery.remap(np.empty((0, 8), dtype=np.float32), frame, time_s=k * 0.2)

        # ByteTrack butuh 2 frame berurutan untuk mengonfirmasi track baru (anti-flicker)
        t2_a = pt.tracker.update(dets, frame, timestamp_s=240.0)
        t2_a = pt.gallery.remap(t2_a, frame, time_s=240.0)
        t2 = pt.tracker.update(dets, frame, timestamp_s=240.1)
        t2 = pt.gallery.remap(t2, frame, time_s=240.1)
        self.assertEqual(len(t2), 1)
        self.assertEqual(int(t2[0, 4]), gid1)
        self.assertEqual(pt.gallery_stats()["reid_merges"], 1)

        # Uji update penuh lewat YOLO26s pada frame kosong tidak error
        res_empty = pt.update(frame, timestamp_s=241.0)
        self.assertEqual(res_empty.shape[1], 8)

    def test_satpam_pipeline_merge_track_ids_transfers_history_and_zone(self):
        import collections
        from satpam_pipeline import SatpamPipeline

        class _DummyTracker:
            tracker_name = "Dummy"
            last_remaps = {}

            def configure_stream(self, fps):
                pass

        zg = ZoneGuard(
            polygon_norm=[[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
            dwell_seconds=0.5,
            enforce_schedule=False,
        )
        pipe = SatpamPipeline(
            engine=None,
            fps=25.0,
            device="cpu",
            zone_guard=zg,
            tracker=_DummyTracker(),
        )
        pipe.history[1] = collections.deque([(1.0, 100.0, 100.0, 180.0, 340.0)])
        pipe.history[2] = collections.deque([(20.0, 200.0, 100.0, 280.0, 340.0)])
        pipe.id_scores[2] = collections.deque([0.72], maxlen=3)
        pipe.id_last_seen[2] = 500
        zg._entered_at[2] = 20.0
        zg._last_inside_at[2] = 20.2

        pipe._merge_track_ids({2: 1})

        self.assertNotIn(2, pipe.history)
        self.assertEqual(len(pipe.history[1]), 2)
        self.assertAlmostEqual(pipe._id_score(1), 0.72, places=4)
        self.assertEqual(zg._entered_at.get(1), 20.0)
        self.assertNotIn(2, zg._entered_at)


if __name__ == "__main__":
    unittest.main(verbosity=2)
