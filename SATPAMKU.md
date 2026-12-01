# 🛡️ Satpamku — Sistem Deteksi Anomali, Pelanggaran Zona, dan Perilaku CCTV Real-Time

**Satpamku** adalah sistem analitik video keamanan (*Smart CCTV Surveillance*) berbasis **Vision-Language Model (VadCLIP)**, **Multi-Object Tracking 2-Layer (YOLO26 + BoxMOT + Global Re-ID)**, **Polygon Perimeter Guard (Zona Pagar)**, dan **Behavior Analytics (Loitering · Running · Crowded)** yang dilengkapi alur **Human-in-the-Loop** untuk validasi dan pengumpulan dataset.

Sistem dirancang untuk menjawab tiga pertanyaan operasional satpam sekaligus:
1. **KAPAN** kejadian mencurigakan berlangsung? *(VadCLIP full-frame, Zona Pagar ROI, dan BehaviorGuard)*
2. **APA** jenis kejadiannya? *(4 Kategori Kejahatan + Masuk Pagar + Berlari Cepat / Berlama-lama / Kerumunan)*
3. **SIAPA** terduga pelakunya? *(ID persisten 2-Layer + analisis lintasan peran `role_cues.py` + bukti crop & klip video)*

---

## 🏗️ Arsitektur Sistem

```mermaid
flowchart TD
    IN["Kamera RTSP / Video Upload"] --> DET["Deteksi Orang: YOLO26n/s<br/>(ONNX Runtime di CPU / FP16 di GPU)"]
    DET --> L1["Layer 1 MOT: BoxMOT<br/>OccluBoost / BoT-SORT / ByteTrack<br/>(Variable-dt Kalman)"]
    L1 --> L2["Layer 2 Long-Term Re-ID:<br/>GlobalIDGallery (OSNet / OSNet-AIN)<br/>Memori 10 menit + Anti-IR Night"]

    IN --> VAD["Mesin 1: VadCLIP (CLIP ViT-B/16)<br/>Full-Frame Snippet (0,53 dtk)<br/>4 Kategori Kejahatan"]
    L2 --> ZONE["Mesin 2: ZoneGuard<br/>Poligon ROI Titik Kaki + Dwell + Jadwal"]
    L2 --> BEH["Mesin 3: BehaviorGuard<br/>Running · Loitering · Crowded<br/>(Scale-Invariant Tinggi Badan)"]
    L2 --> ROLE["Atribusi Pelaku: role_cues.py<br/>Approach · Speed · Contact · Down"]

    VAD --> FUSE["SatpamPipeline: Fusi & Prioritas<br/>Zona Pagar > VadCLIP > Behavior"]
    ZONE --> FUSE
    BEH --> FUSE
    ROLE --> FUSE

    FUSE --> REC["LiveRecorder: Ring Buffer Pre/Post<br/>Smart Snapshot · Best Crop · meta.json"]
    REC --> PEND["events/pending/"]
    PEND --> HITL["label_app.py (Human-in-the-Loop)<br/>Validasi Operator -> events/verified/ & labels.csv"]
```

### Prioritas & Fusi Multi-Pemicu
Ketika beberapa detektor aktif bersamaan pada kejadian yang sama, `SatpamPipeline` dan `LiveRecorder` menerapkan hierarki prioritas kelas utama berikut (sambil tetap menyimpan seluruh tag pemicu di `meta.json`):

> **Zona Pagar (`Burglary / FenceIntrusion`) > VadCLIP (4 Kategori Kejahatan) > BehaviorGuard (`Running > Loitering > Crowded`)**

- Untuk event **Crowded murni** (tanpa pemicu lain), `suspect_track_id` sengaja diset `null` karena tidak ada satu pelaku tunggal, namun seluruh ID di kerumunan tetap terekam di `meta.json["persons"]`.
- Ketika Layer 2 Re-ID menyatukan ID tentatif ke ID lama (`merge_id`), riwayat lintasan, skor VadCLIP, timer dwell **Zona Pagar**, dan timer **Loitering** otomatis disatukan tanpa terputus.

---

## ✨ Fitur Utama

### 1. Deteksi Kejahatan Berbasis Vision-Language (`src/vad_engine.py`)
- Menggunakan **VadCLIP (AAAI 2024)** berbasis **CLIP ViT-B/16** dengan arsitektur *dual-branch* (skor anomali biner + penyelarasan teks-visual 14 kelas UCF-Crime).
- **Resize full-frame (`224×224`) tanpa center-crop** agar kejadian di tepi/pojok CCTV (misalnya pemukulan di sudut ruangan atau orang memanjat di tepi pagar) tidak terpotong.
- **4 Kategori Grup Terfokus** untuk menekan *false alarm* dari kelas yang tidak relevan:
  - **Perkelahian** (`Fighting + Assault + Abuse`)
  - **Kecelakaan** (`RoadAccidents`)
  - **Pembakaran** (`Arson + Explosion`)
  - **Pembobolan** (`Burglary + Stealing`)

### 2. Pelacakan Orang 2-Layer Persisten (`src/person_tracker.py` & `src/reid_gallery.py`)
- **Layer 1 (Short-Term MOT):** `YOLO26s` + `OccluBoost` (GPU) atau `YOLO26n ONNX` + `ByteTrack` (CPU) dengan `KalmanConfig(variable_dt=True)` agar stabil di FPS fluktuatif.
- **Layer 2 (Long-Term Global Re-ID — `GlobalIDGallery`):**
  - Mempertahankan Global ID hingga **10 menit (600 dtk)** saat orang keluar-masuk kamera atau tertutup oklusi panjang.
  - **Selective Embedding:** Ekstraksi fitur Re-ID hanya dijalankan saat track baru lahir & refresh berkala (~1,5–2,0 dtk), bukan tiap frame.
  - **Quality Gate & Multi-Prototype Bank:** Menyimpan hingga 8 sudut pandang per ID, menolak crop terpotong di tepi layar atau tumpang tindih parah (`IoU > 0.35`).
  - **Anti-Salah-Sambung:** Hungarian 1-to-1 + *margin check* + penyesuaian otomatis untuk **frame malam IR / grayscale** (`+0.04` ambang kemiripan).

### 3. Penjaga Perimeter Poligon (`src/zone_guard.py`)
- Poligon bebas ternormalisasi `[0.0..1.0]` (independen terhadap resolusi substream vs mainstream).
- Pengujian menggunakan **titik kaki (*bottom-center*)**, bukan pusat badan, agar bayangan/kepala orang di luar pagar tidak memicu *false alarm*.
- Dilengkapi `dwell_seconds` (anti-glitch 1 frame), `grace_seconds`, jadwal jam aktif lintas tengah malam (mis. `22:00-06:00`), serta simpan/muat preset JSON di `configs/zones/`.

### 4. Analitik Perilaku Scale-Invariant (`src/behavior_guard.py`)
- **Running (`Berlari Cepat`):** Kecepatan dihitung dalam satuan **`body_height / detik`** memakai timestamp nyata `time_s` (default `1,8 BH/dtk`), wajib lolos **sustain `>= 0,5 dtk`**, dilengkapi filter anti-jitter lonjakan tinggi bbox, dan selalu memantau seluruh frame.
- **Loitering (`Berlama-lama`):** Adaptif — jika **Zona Pantau** poligon aktif, menghitung durasi kaki di dalam poligon (menangkap orang diam maupun **mondar-mandir**); jika seluruh frame, memakai radius relatif **`<= 2,5× tinggi badan`** (default `12 dtk`, grace `2,0 dtk`, terintegrasi Re-ID `merge_id()`).
- **Crowded (`Kerumunan`):** Menghitung jumlah orang di Zona Pantau / seluruh frame `>= 5 orang` dengan dwell minimal `>= 2,0 dtk` (anti papasan sesaat), serta mendukung opsi **proximity clustering** (*connected components* jarak `<= 2,5× tinggi badan`) pada CLI.
- **Aman 24/7:** Pembersihan state otomatis (*no memory leak*) + dukungan jadwal jam aktif `HH:MM-HH:MM`.

### 5. Atribusi Dugaan Pelaku & Human-in-the-Loop (`src/role_cues.py`, `src/event_recorder.py`, `src/label_app.py`)
- `role_cues.py` membedakan **penyerang vs korban** berdasarkan dinamika kotak ternormalisasi tinggi badan (`approach`, `speed`, `contact`, `down`) karena skor VadCLIP per-ID saja cenderung tinggi pada keduanya.
- `LiveRecorder` merekam klip pra-kejadian & pasca-kejadian (*ring buffer* JPEG hemat RAM), memilih **Smart Snapshot** dan **Smart Best-Crop** terbaik, lalu menyimpan paket bukti ke `events/pending/`.
- `label_app.py` memungkinkan operator memverifikasi kejadian (*Pelaku* / *Bukan Pelaku*, jenis kejadian, dan ID pelaku sebenarnya) untuk membentuk dataset `events/labels.csv` bagi pelatihan/fine-tuning berikutnya.

### 6. Akselerasi CPU/GPU & UI Serba Otomatis (`src/web_app.py`, `src/optimize_cpu.py`)
- **UI Tanpa Kerumitan Slider:** Di `web_app.py`, seluruh ambang matematis dan mode kecepatan sudah terkalibrasi otomatis — operator cukup upload video, pilih jenis deteksi, lalu klik **`🔍 Analisis`**.
- **Mode 2-Pass Kilat (CPU):** Pass 1 memindai VadCLIP secara *batched* (mendukung **Intel OpenVINO FP16 iGPU/CPU** untuk CLIP ViT-B/16); Pass 2 menjalankan **YOLO26n ONNX + ByteTrack** hanya di sekitar jendela kejadian (atau penuh otomatis bila Zona Pagar / BehaviorGuard diaktifkan).

---

## 📁 Struktur Direktori & Modul Utama

| File / Folder | Peran |
|---|---|
| [src/satpam_pipeline.py](file:///d:/SATPAMKU/satpamku/src/satpam_pipeline.py) | Orkestrator utama: menggabungkan tracker, VadCLIP, `ZoneGuard`, `BehaviorGuard`, `role_cues`, prioritas event, dan anotasi visual |
| [src/vad_engine.py](file:///d:/SATPAMKU/satpamku/src/vad_engine.py) | Mesin inferensi VadCLIP (CLIP ViT-B/16 + OpenVINO opsional), 4-Group filtering, dan pemindaian cepat `analyze_video()` |
| [src/person_tracker.py](file:///d:/SATPAMKU/satpamku/src/person_tracker.py) | Deteksi orang YOLO26 (PyTorch/ONNX/OpenVINO) + BoxMOT Layer 1 + koneksi Layer 2 Re-ID |
| [src/reid_gallery.py](file:///d:/SATPAMKU/satpamku/src/reid_gallery.py) | Layer 2 `GlobalIDGallery`: multi-prototype Re-ID 10 menit, quality gate, Hungarian matching, deteksi IR malam |
| [src/zone_guard.py](file:///d:/SATPAMKU/satpamku/src/zone_guard.py) | Penjaga poligon Zona Pagar (titik kaki, dwell, jadwal aktif, preset JSON) |
| [src/behavior_guard.py](file:///d:/SATPAMKU/satpamku/src/behavior_guard.py) | Deteksi perilaku `Running`, `Loitering`, dan `Crowded` (scale-invariant, anti-jitter, proximity clustering, preset Zona Pantau) |
| [src/role_cues.py](file:///d:/SATPAMKU/satpamku/src/role_cues.py) | Analisis peran penyerang vs korban + ringkasan bahasa manusia untuk operator |
| [src/event_recorder.py](file:///d:/SATPAMKU/satpamku/src/event_recorder.py) | Perekaman klip MP4, Smart Snapshot, Best-Crop per ID, dan ekspor `meta.json` |
| [src/web_app.py](file:///d:/SATPAMKU/satpamku/src/web_app.py) | Antarmuka web Gradio (`:7860`) untuk uji video upload, gambar poligon interaktif, grafik timeline, dan inspektor event |
| [src/cctv_live.py](file:///d:/SATPAMKU/satpamku/src/cctv_live.py) | Pemantauan CCTV RTSP/video live (OpenCV) dengan thread reader + auto-reconnect |
| [src/label_app.py](file:///d:/SATPAMKU/satpamku/src/label_app.py) | Aplikasi validasi Human-in-the-Loop (`:7862`, tanpa GPU) & ekspor `events/labels.csv` |
| [src/optimize_cpu.py](file:///d:/SATPAMKU/satpamku/src/optimize_cpu.py) | Utilitas ekspor & benchmark YOLO26 dan OSNet ke ONNX Runtime untuk percepatan CPU |
| [src/gpu_setup.py](file:///d:/SATPAMKU/satpamku/src/gpu_setup.py) | Isolasi GPU CUDA & tuning thread CPU otomatis (termasuk CPU hybrid P+E core) |
| [tests/test_tracking_reid.py](file:///d:/SATPAMKU/satpamku/tests/test_tracking_reid.py) | 11 unit & integration test untuk GlobalIDGallery, BoxMOT, dan ZoneGuard |
| [tests/test_behavior_guard.py](file:///d:/SATPAMKU/satpamku/tests/test_behavior_guard.py) | 13 unit & integration test untuk BehaviorGuard, prioritas co-trigger, dan LiveRecorder |
| [docs/AUDIT_SOTA_DAN_PRESENTASI.md](file:///d:/SATPAMKU/satpamku/docs/AUDIT_SOTA_DAN_PRESENTASI.md) | Audit teknis menyeluruh, perbandingan SOTA 2024–2026, ruang lingkup (*scope*), dan panduan Q&A presentasi dosen |

---

## ⚙️ Instalasi & Persiapan

> **Catatan Python:** Gunakan Python **3.10–3.13** (BoxMOT belum mendukung Python 3.14).

```powershell
# 1. Buat & aktifkan virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Pasang PyTorch (pilih versi CUDA sesuai GPU, atau CPU biasa)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3. Pasang BoxMOT lokal dan dependensi Satpamku
python -m pip install -e boxmot -r requirements-satpamku.txt

# 4. (Opsional untuk percepatan CPU / Intel iGPU)
python -m pip install onnxruntime onnx openvino
python src/optimize_cpu.py
```

Pastikan bobot VadCLIP UCF-Crime tersedia di root proyek sebagai `model_ucf.pth`. Bobot YOLO26 (`models/yolo26n.pt` / `models/yolo26s.pt`) dan Re-ID (`osnet_x0_25_msmt17` / `osnet_ain_x1_0_msmt17`) dimuat otomatis di folder `models/`.

---

## 🚀 Cara Menjalankan

### 1. Uji Video Upload via Web Dashboard (`:7860`)
```powershell
python src/web_app.py
```
Buka **http://127.0.0.1:7860**. Upload video, centang kategori kejahatan dan/atau perilaku otomatis, (opsional) gambar poligon Zona Pagar / Zona Pantau, lalu klik **`🔍 Analisis`**.

### 2. Pemantauan CCTV Live (RTSP / File Video)
```powershell
# Contoh dasar dengan Zona Pagar & jadwal malam
python src/cctv_live.py --source "rtsp://user:pass@192.168.1.10:554/stream1" --name teras --zone pagar_depan.json --zone-hours 22:00-06:00

# Contoh mengaktifkan BehaviorGuard (Loitering + Running + Crowded)
python src/cctv_live.py --source contoh.mp4 --enable-loitering --enable-running --enable-crowd --crowd-cluster --behavior-hours 20:00-06:00
```
Supaya kredensial RTSP tidak tersimpan di riwayat terminal:
```powershell
$env:SATPAM_RTSP = "rtsp://user:pass@192.168.1.10:554/stream1"
python src/cctv_live.py --name teras
```

### 3. Validasi Event & Pelabelan Dataset (`:7862`, tanpa GPU)
```powershell
python src/label_app.py
```
Buka **http://127.0.0.1:7862** untuk memverifikasi event di `events/pending/` menjadi `events/verified/` sekaligus menghasilkan `events/labels.csv`.

### 4. Menjalankan Unit & Integration Tests
```powershell
python -m unittest discover -s tests -v
```
Saat ini terdapat **24 pengujian otomatis** yang memverifikasi Global Re-ID, kualitas crop/oklusi, mode IR malam, scale-invariance, anti-jitter, pacing poligon, proximity clustering, prioritas co-trigger, dan perekaman event.

---

## 📦 Format Output Event (`events/pending/<event>/`)

Setiap kejadian yang terpicu disimpan dalam satu direktori mandiri:
- `clip.mp4` — Klip video kejadian (mencakup beberapa detik sebelum & sesudah pemicu)
- `snapshot.jpg` & `snapshot_annotated.jpg` — Frame terbaik (Smart Snapshot) mentah dan beranotasi kotak/ID/zona
- `person_<ID>.jpg` — Crop tubuh terbaik tiap ID yang terlihat selama kejadian
- `meta.json` — Metadata lengkap: `trigger_source`, `triggers`, `predicted_class`, `predicted_class_id`, `peak_score`, `behavior_alerts`, `suspect_track_id`, `suspect_method`, `intrusion_track_ids`, `running_track_ids`, `loitering_track_ids`, `crowd_track_ids`, `max_crowd_count`, `group_probs`, `persons` (beserta metrik `role_cues` & perilaku per ID), dan field validasi manusia (`verified_label`, `true_class`, `true_suspect_track_id`).

---

## 🎯 Ruang Lingkup (*Scope*) & Keterbatasan

- **In-Scope:** Pemantauan kamera CCTV statis tunggal (*single-camera*), deteksi 4 kategori kejahatan + intrusi poligon pagar + 3 perilaku anomali (*Running, Loitering, Crowded*), pelacakan identitas jangka panjang berbasis pakaian/penampilan (tanpa *face recognition* demi privasi & ketahanan sudut jauh CCTV), serta validasi *human-in-the-loop*.
- **Keterbatasan yang Diketahui:**
  1. **Domain Shift VadCLIP:** Bobot `model_ucf.pth` dilatih pada dataset UCF-Crime (CCTV publik), bukan khusus rumah/toko lokal — fase validasi lewat `label_app.py` disiapkan untuk mengumpulkan data fine-tuning lokal.
  2. **Atribusi Pelaku (`role_cues.py`) Masih Heuristik:** Bekerja baik pada skenario penyerang mendekat/menyerang korban, namun kasus pencurian diam-diam tanpa korban atau perkelahian seimbang tetap memerlukan konfirmasi operator di `label_app.py`.
  3. **Single-Camera Only:** Re-ID lintas banyak kamera (*Multi-Camera Tracking*) dan deteksi senjata/objek spesifik belum termasuk dalam versi ini.
  4. **Warmup VadCLIP:** VadCLIP membutuhkan 8 snippet awal (~4,2 detik) untuk konteks temporal adegan (sedangkan `ZoneGuard` dan `BehaviorGuard` langsung aktif sejak frame pertama).

Untuk analisis akademik mendalam terhadap **SOTA 2024–2026**, audit kode, dan panduan tanya-jawab presentasi dosen, lihat **[docs/AUDIT_SOTA_DAN_PRESENTASI.md](file:///d:/SATPAMKU/satpamku/docs/AUDIT_SOTA_DAN_PRESENTASI.md)**.
