# Satpamku: CCTV → BoxMOT (ID orang) → VadCLIP (kapan & siapa)

## Arsitektur

```
kamera / video
   │  setiap frame
   ▼
YOLO26s (deteksi orang) ──► BoxMOT BoT-SORT + ReID OSNet-AIN ──► ID stabil per orang
   │  setiap snippet (16 frame ≈ 0,53 dtk)
   ├─► VadCLIP pada FRAME PENUH  → skor adegan = KAPAN (pemicu event)
   └─► SIAPA (dugaan pelaku) = petunjuk peran dari lintasan tiap ID (role_cues.py):
         mendekati orang lain dengan cepat (+), bergerak cepat (+), rebah (−)
         + sedikit bobot VadCLIP pada tube crop tiap ID
   ▼
events/pending/<event>/  →  label_app (manusia memilih ID pelaku sebenarnya)
```

File utama di `src/`:

| File | Isi |
|---|---|
| `person_tracker.py` | YOLO + BoT-SORT + ReID (BoxMOT) |
| `satpam_pipeline.py` | Penggabungan: skor adegan, skor per ID, dugaan pelaku, gambar overlay |
| `role_cues.py` | Petunjuk peran per ID (penyerang vs korban) dari gerak kotak |
| `vad_engine.py` | VadCLIP: fitur CLIP (frame & crop) → skor anomali + kelas |
| `event_recorder.py` | Rekam klip + snapshot + crop tiap ID + `meta.json` |
| `cctv_live.py` | CCTV RTSP live (jendela OpenCV) |
| `web_app.py` | Uji video upload di browser |
| `label_app.py` | Validasi event & pilih ID pelaku |

## Persiapan

Pakai venv Python 3.13 di `Satpamku\.venv`. BoxMOT hanya mendukung Python 3.10–3.13, jadi **jangan pakai Python 3.14 global**.

Aktifkan venv di PowerShell, dari folder `Satpamku`:

```bash
.\.venv\Scripts\Activate.ps1
```

Kalau venv perlu dibuat ulang:

```bash
py -3.13 -m venv .venv
```

```bash
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

```bash
.venv\Scripts\python -m pip install -e VadCLIP/boxmot -r VadCLIP/requirements-satpamku.txt
```

Bobot YOLO (`models/yolo26s.pt`) dan ReID OSNet-AIN terunduh otomatis saat pertama kali jalan.

Semua perintah di bawah dijalankan dari folder `VadCLIP`, dengan venv aktif.

## 1. CCTV live (RTSP)

```bash
python src/cctv_live.py --source "rtsp://user:pass@192.168.1.10:554/stream1" --name teras
```

- Kotak hijau menandai orang dengan ID-nya. Kotak oranye berarti adegan sedang anomali. Kotak merah **PELAKU?** adalah dugaan pelaku.
- Event direkam mulai 5 detik sebelum skor adegan ≥ `--threshold` sampai 5 detik setelah skornya turun.
- Opsi penting:
  - `--max-lost 3` (berapa detik ID dipertahankan saat orang hilang sesaat)
  - `--det-conf 0.3`
  - `--det-model yolo26m.pt` (lebih akurat, lebih berat)
  - `--reid-model osnet_ain_x1_0_msmt17`
- Untuk uji tanpa kamera: `--source contoh.mp4`. Supaya password tidak tersimpan di riwayat terminal: `$env:SATPAM_RTSP = "rtsp://..."`.

## 2. Uji video upload (web)

```bash
python src/web_app.py
```

Buka http://127.0.0.1:7860. Video diproses frame demi frame, persis seperti CCTV live. Hasilnya:
- grafik skor adegan dan skor per ID
- tabel event beserta dugaan pelaku
- snapshot berkotak ID dan crop pelaku
- video beranotasi untuk diunduh

## Isi folder event

`events/pending/<waktu>_<sumber>_<kelas>/` berisi:
- `clip.mp4`
- `snapshot.jpg`
- `snapshot_annotated.jpg` (kotak dan ID)
- `person_<ID>.jpg`, yaitu crop tiap orang saat ia paling mencurigakan
- `meta.json`, dengan field:
  - `suspect_track_id`: dugaan model
  - `persons`: skor, kelas, dan berapa kali tiap ID dicurigai
  - `true_suspect_track_id`: diisi validator

## 3. Validasi / pelabelan

```bash
python src/label_app.py
```

Buka http://127.0.0.1:7862. Aplikasi ini tidak butuh GPU.

- **Validasi**: lihat snapshot berkotak, klip, dan crop tiap ID. Isi nama validator. Lalu klik **✅ Pelaku** (wajib memilih jenis kejahatan **dan ID pelaku sebenarnya**) atau **❌ Bukan pelaku**.
- **Riwayat**: daftar semua label, ada tombol **↩️ Kembalikan ke pending** kalau salah label.
- `events/labels.csv` berisi `suspect_track_id` (tebakan model), `true_suspect_track_id`, dan `true_suspect_crop`. Ini dataset untuk melatih penentu pelaku nanti.

## GPU

`src/gpu_setup.py` membatasi proses ke GPU 0 (`CUDA_VISIBLE_DEVICES=0`) sebelum torch di-import. GPU lain bisa dipilih dengan `--gpu 1`. YOLO, ReID, dan VadCLIP semuanya berjalan di GPU itu.

## Keterbatasan yang sudah diketahui

- **Dugaan pelaku masih heuristik, dan baru diuji di 2 video.** Skor VadCLIP per ID saja tidak bisa membedakan pelaku dari korban: di `Abuse001`, korban justru dapat skor lebih tinggi. Karena itu dugaan pelaku sekarang memakai gerak.
  - Penyerang biasanya yang bergerak cepat mendekati orang lain. Korban diam lalu didatangi, atau rebah.
  - Di `Abuse001`, pelaku utama (ID 2) kini teratas. Di `Arson009`, pembakarnya benar.
  - Kalau tidak meyakinkan (yang teratas rebah atau diam), hasilnya **"belum jelas"**. Sistem sengaja tidak menuduh dalam kondisi itu.
  - Pencurian diam-diam tanpa korban di lokasi, atau dua orang yang saling serang, bisa membuat aturan ini meleset.
  - ID pelaku di `label_app` tetap wajib diisi manusia. Kolom `true_suspect_track_id` di `labels.csv` bisa dipakai untuk mengukur akurasi aturan ini, lalu melatih penggantinya.
- **Orang yang terbaring atau tertutup lama bisa hilang dari deteksi**, lalu muncul lagi dengan ID baru jika hilang lebih lama dari `--max-lost`.
- **Satu kamera saja.** ID lintas kamera belum ada.
- **VadCLIP dilatih di CCTV umum (UCF-Crime)**, bukan rumah. Sesuaikan `--threshold` dengan kameramu sendiri.
