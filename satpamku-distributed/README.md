# Satpamku Distributed Computing (Control Plane & Multi-Node Worker)

Repositori ini berisi implementasi modul **Distributed Computing** untuk proyek **Satpamku** (Sistem Pemantauan Cerdas CCTV Multi-User & Multi-Node). Modul ini mengatur penempatan kamera CCTV ke beberapa server pekerja (*worker nodes*), memindahkan kamera secara otomatis saat server mengalami *overload* tanpa memutus pemantauan (*Make-Before-Break*), serta menyelamatkan kamera secara otomatis ketika ada server yang mati (*Auto-Failover*).

Dokumentasi ini dirancang agar seluruh anggota tim (**Distributed, Data Science, Backend, dan Frontend**) dapat langsung melakukan `git clone`, menjalankan sistem secara lokal di 1 laptop via Docker Compose, memahami fokus pipeline serta arah pengembangannya, dan mengintegrasikan modul masing-masing tanpa saling menunggu.

---

## 1. Fokus Pipeline, Batas Tanggung Jawab & Arah Pengembangan (Roadmap)

### Posisi Repo Ini di Keseluruhan Pipeline Satpamku
Dari 4 lapisan utama sistem Satpamku, repositori ini **berfokus pada tulang punggung distribusi komputasi dan aliran video** (bukan akurasi model AI dan bukan UI produk akhir):

| Lapisan Pipeline Satpamku | Fokus di Repo Ini? | Pemilik Utama & Keterangan |
| :--- | :---: | :--- |
| **1. Ingest & Stream Fan-Out** (`FFmpeg` / CCTV -> `MediaMTX` RTSP Proxy) | **YA (Fokus Repo Ini)** | Menjamin 1 koneksi per CCTV fisik digandakan dengan aman ke banyak worker saat migrasi (*Make-Before-Break*). |
| **2. Control Plane & Orchestration** (`Scheduler`, `Redis` Desired State, `Heartbeat/Lease`, `Epoch`, `Dedup 5 dtk`) | **YA (Inti Utama Repo Ini)** | Otak pengatur penempatan kamera (GPU vs CPU), *Auto-Rebalancing* saat overload, *Auto-Failover*, *Drain*, *Load Shedding*, dan *Admission Control*. |
| **3. Data Plane: Worker Runtime Wrapper** (`worker.py`, Ring-Buffer 16 frame, telemetri `psutil`) | **YA (Kerangka Worker)** | Menarik frame RTSP, sinkronisasi status `SHADOW -> ACTIVE`, dan mengirim telemetri/alert. **Isi model AI di dalamnya** (YOLO, Tracking, OSNet, VadCLIP, ZoneGuard, BehaviorGuard) adalah milik **Tim DS 1 & DS 2**. |
| **4. Aplikasi Akhir** (Database Akun/Paket/ROI, Auth RBAC, Push FCM/WA, UI `Satpamku Admin`) | **TIDAK (Hanya Scaffold Uji)** | Milik **Tim BE & FE**. Di repo ini hanya disediakan `api.py` (kontrak endpoint) dan `monitor.py` (konsol uji sementara) agar modul distributed bisa dibuktikan end-to-end tanpa saling menunggu. |

### Arah Pengembangan (3 Tahap)
1. **Tahap 1 / Sprint 1 (Status Repo Saat Ini):**
   Membuktikan seluruh alur *Control Plane* + *RTSP Fan-Out* (`MediaMTX` + Live CCTV Semarang) berjalan end-to-end di 1 laptop (10 container Docker), teruji lewat 6 unit test (`pytest`), uji live A1-A6 (`verify_e2e.py`), *Anti-Zombie (Epoch)*, *Dedup 5 dtk*, dan ekspor laporan Excel (`.xlsx`).
2. **Tahap 2 / Sprint 2 (Integrasi Tim DS, BE & FE):**
   - Memasukkan model ringan **ONNX / OpenVINO** dari tim DS 1 & DS 2 ke dalam `worker.py` untuk **Uji Lapis 2 (*Real Contention*)** dengan beban komputasi nyata (bukan hanya *Synthetic Stress Injector*).
   - Menambahkan pendaftaran URL RTSP/HLS kamera secara dinamis ke API `MediaMTX`.
   - Menyambungkan kontrak endpoint [api.py](api.py) dan key Redis ke Backend utama (PostgreSQL + Auth RBAC) serta Frontend `Satpamku Admin`.
3. **Tahap 3 / Produksi Multi-Server (Target Arsitektur SOTA):**
   Saat tersedia klaster server fisik/cloud: mengganti `Docker Compose` menjadi **Kubernetes** (plus *Cluster Autoscaler* di cloud), memisahkan `Single Redis` menjadi **`etcd` (Raft Strict CP)** untuk Lease/Leader/Epoch + **Redis** untuk telemetri + **NATS JetStream** untuk alert, mengganti OpenCV reader ke **DeepStream (NVDEC) -> NVIDIA Triton + TensorRT FP16**, serta menambahkan **Edge VPN Tunnel (WireGuard/Tailscale)** untuk CCTV multi-lokasi di balik NAT. Logika inti `core/scheduler_engine.py` tetap dipakai utuh.

---

## 2. Pemisahan Jujur: Kode Produksi Asli vs. Simulasi Lokal

Karena tahap riset dan pengembangan awal dilakukan di 1 laptop (belum tersedia klaster server GPU fisik), repositori ini memisahkan secara jujur antara **logika inti produksi** dan **adapter simulasi hardware**:

| Komponen | Status Saat Ini | Keterangan |
| :--- | :--- | :--- |
| **`core/scheduler_engine.py`** | Kode produksi asli (~90%) | Seluruh algoritma penjadwalan (*Weighted Least-Loaded*, *Capability & VRAM Hard Filter*, *Hysteresis*, *Cooldown*, *Opportunistic Pick*, *SHADOW -> Epoch++*, *Failover*, *Drain*, *Load Shedding*). |
| **`core/state_store.py`** | Kontrak state asli | Mengelola Heartbeat TTL, Desired State Table, atomic Lua CAS untuk kenaikan Epoch, Redis Streams untuk alert, Dedup Window 5 detik, snapshot frame, dan ekspor laporan Excel/CSV. Di produksi, subsistem Lease/Leader/Epoch dipindah ke `etcd` (Raft Strict CP). |
| **`worker.py`** | Kerangka kontrol asli (~75%) | Menjalankan Heartbeat, Desired State Reconciliation tiap 1.5 detik, manajemen *Ring-Buffer* 16 frame, dan siklus `SHADOW -> ACTIVE -> STOP`. |
| **`MediaMTX` + `FFmpeg (-c copy)`** | Pipeline RTSP asli (100%) | Menarik stream live CCTV Semarang (HLS) + cadangan rekaman lokal (`samples/demo_cctv.mp4`) dan melakukan *RTSP fan-out* ke banyak worker tanpa membebani kamera sumber. |
| **`api.py`** | Kontrak Backend sementara (~85%) | Menyediakan REST API untuk manajemen kamera, *drain*, *stress test*, validasi *Anti-Zombie (Epoch)* & *Dedup 5 dtk*, live snapshot, dan unduh laporan. |
| **`monitor.py`** | Konsol operator sementara | Dashboard Streamlit bertema light UDINUS sebagai pengganti Frontend sementara selama UI utama masih dikembangkan. |
| **4 Virtual Worker + Stress Injector** | Simulasi multi-server | 4 container terpisah (`3 GPU sim + 1 CPU sim`, dibatasi `0.75 CPU`, `512 MB RAM` per container) di 1 laptop. Beban GPU 92% disimulasikan lewat *Synthetic Load Injection* hingga model ONNX tim DS dan server GPU fisik masuk. |

---

## 3. Arsitektur & Alur Data End-to-End

```mermaid
flowchart LR
  subgraph INGEST["1. Sumber Video & Stream Fan-Out"]
    SRC["Live CCTV Semarang (HLS)<br/>+ Backup samples/demo_cctv.mp4"]
    FF["ffmpeg-feeder<br/>(-c copy, auto-reconnect)"]
    MTX["MediaMTX<br/>(Pure RTSP Fan-Out :8554)"]
    SRC --> FF --> MTX
  end

  subgraph CONTROL["2. Control Plane (Non-GPU)"]
    RED["Redis 7 (:6379)<br/>Heartbeat TTL, Desired State,<br/>Lua CAS Epoch, Streams, Dedup 5s"]
    SCH["scheduler.py<br/>Weighted Least-Loaded,<br/>Hysteresis, Shadow, Failover"]
    API["api.py (FastAPI :8000)<br/>REST Control, Epoch/Dedup Gate,<br/>Snapshot & Excel/CSV Export"]
    MON["monitor.py (Streamlit :8501)<br/>Konsol Operator & Panduan Demo"]
    SCH <--> RED
    API <--> RED
    MON <--> API
  end

  subgraph DATA["3. Data Plane (4 Virtual Workers, 0.75 CPU / 512 MB)"]
    G1["worker-gpu-1 (GPU)"]
    G2["worker-gpu-2 (GPU)"]
    G3["worker-gpu-3 (GPU)"]
    C1["worker-cpu-1 (CPU Dasar)"]
  end

  MTX -->|"RTSP TCP Fan-Out"| G1
  MTX -->|"RTSP TCP Fan-Out"| G2
  MTX -->|"RTSP TCP Fan-Out"| G3
  MTX -->|"RTSP TCP Fan-Out"| C1

  G1 <-->|"Heartbeat & Reconcile"| RED
  G2 <-->|"Heartbeat & Reconcile"| RED
  G3 <-->|"Heartbeat & Reconcile"| RED
  C1 <-->|"Heartbeat & Reconcile"| RED
```

### Daftar 10 Container Docker & Port

| Service / Container | Port Host | Peran |
| :--- | :--- | :--- |
| `satpamku-monitor` | `8501` | Dashboard Web UI (Streamlit): http://localhost:8501 |
| `satpamku-api` | `8000` | Control REST API & Swagger Docs: http://localhost:8000/docs |
| `satpamku-mediamtx` | `8554` | Server RTSP Proxy / Fan-Out (`rtsp://localhost:8554/cam-c-202`) |
| `satpamku-redis` | `6379` | Penyimpan state pusat, Heartbeat TTL, Desired State, dan Streams |
| `satpamku-scheduler` | internal | Otak penjadwalan yang mengevaluasi klaster setiap 1 detik |
| `satpamku-ffmpeg` | internal | Mengalirkan live HLS CCTV Semarang + backup `-c copy` ke MediaMTX |
| `worker-gpu-1`, `worker-gpu-2`, `worker-gpu-3` | internal | 3 node worker GPU simulasi (melayani paket `Pro` & `Bisnis` / VadCLIP) |
| `worker-cpu-1` | internal | 1 node worker CPU simulasi (khusus paket ringan `Dasar`, menolak VadCLIP) |

---

## 4. Prasyarat & Cara Menjalankan Setelah `git clone`

### Prasyarat Perangkat
- **Docker Desktop** terpasang dan sedang menyala (Windows: pastikan WSL2 aktif).
- Spesifikasi laptop disarankan: **CPU 4+ core, RAM minimal 8 GB (disarankan 16 GB)**.
- **Python 3.11+** (opsional, hanya dibutuhkan jika ingin menjalankan `pytest` atau `verify_e2e.py` langsung dari host).

### Langkah 1: Clone Repositori (Branch `distributed-computing`) dan Masuk ke Folder Proyek

```powershell
git clone -b distributed-computing https://github.com/devbengkod24/satpamku.git
cd satpamku/satpamku-distributed
```

### Langkah 2: Jalankan Stack (Pilih Salah Satu Mode)

#### Mode A: End-to-End Video RTSP + Live CCTV Semarang (Rekomendasi Utama)

**Windows (PowerShell):**
```powershell
$env:STREAM_MODE = "rtsp"
docker compose --profile rtsp up -d --build
```

**macOS / Linux (Bash/Zsh):**
```bash
STREAM_MODE=rtsp docker compose --profile rtsp up -d --build
```

#### Mode B: Mode Ringan Tanpa Video (Safety Net / Tanpa Internet)

**Windows (PowerShell):**
```powershell
$env:STREAM_MODE = "sim"
docker compose up -d --build
```

**macOS / Linux (Bash/Zsh):**
```bash
STREAM_MODE=sim docker compose up -d --build
```

### Langkah 3: Buka Layanan di Browser
Setelah seluruh container berstatus `Started` / `Healthy`, buka:
- **Dashboard Operator:** http://localhost:8501
- **Dokumentasi Interaktif API (Swagger):** http://localhost:8000/docs
- **Pantau Log Scheduler (opsional di terminal):**
  ```powershell
  docker logs -f satpamku-scheduler
  ```

### Langkah 4: Mematikan Seluruh Container Sampai Bersih
Gunakan flag `--profile rtsp` saat mematikan agar `mediamtx` dan `ffmpeg-feeder` ikut berhenti dan tidak memunculkan peringatan `Network ... Resource is still in use`:

```powershell
docker compose --profile rtsp down
```

---

## 5. Struktur Folder & Titik Integrasi Antar Tim

```text
satpamku-distributed/
├── docker-compose.yml            # Orkestrasi 10 container (8 inti + 2 profil rtsp)
├── Dockerfile                    # Image Python 3.11-slim + OpenCV headless
├── requirements.txt              # Dependensi minimal (redis, fastapi, streamlit, openpyxl, dll.)
├── .streamlit/
│   └── config.toml               # Tema light UDINUS & konfigurasi port 8501
├── core/
│   ├── models.py                 # Dataclass kontrak data (NodeMetrics, CameraAssignment, AlertEvent)
│   ├── scheduler_engine.py       # Logika murni penjadwalan (bebas Redis, cepat di-unit-test)
│   └── state_store.py            # Kontrak Redis, Lua CAS Epoch, Dedup 5 dtk, ekspor Excel & CSV
├── adapters/
│   ├── stream_source.py          # Seam #1: SimulatedFrameSource (sim) vs RtspFrameSource (MediaMTX)
│   └── telemetry.py              # Seam #2: psutil container metrics + synthetic stress override
├── scripts/
│   └── rtsp_feeder.sh            # Feeder live HLS CCTV Semarang + fallback rekaman lokal (-c copy)
├── samples/
│   └── demo_cctv.mp4             # Rekaman cadangan CCTV permukiman Semarang (471 KB, H.264 704x576)
├── scheduler.py                  # Runner loop yang menghubungkan StateStore <-> SchedulerEngine
├── worker.py                     # Heartbeat, Desired State Reconciliation, SHADOW/ACTIVE, snapshot
├── api.py                        # FastAPI Control Plane + validasi Epoch/Dedup + ekspor laporan
├── monitor.py                    # Konsol Operator Streamlit (4 kartu server, live preview, 5 tab demo)
└── tests/
    ├── test_scheduler_engine.py  # 6 unit test deterministik untuk algoritma SchedulerEngine
    └── verify_e2e.py             # Uji otomatis end-to-end A1-A6 terhadap Docker Compose aktif
```

### Panduan Integrasi untuk Tim Lain
- **Tim Data Science (DS 1 & DS 2):**
  Tidak perlu menyentuh `scheduler.py` atau `core/`. Model inferensi (YOLO/ByteTrack/ZoneGuard/BehaviorGuard/VadCLIP berbasis ONNX/OpenVINO/TensorRT) cukup disambungkan pada loop pembaca frame di `CameraRunner` ([worker.py](worker.py)) dan `RtspFrameSource` ([adapters/stream_source.py](adapters/stream_source.py)). Ketika inferensi menghasilkan deteksi bahaya, kirim payload JSON ke `POST /alerts` dengan menyertakan `self.epoch` milik runner.
- **Tim Backend (BE):**
  Kontrak REST API ada di [api.py](api.py) (dan live di http://localhost:8000/docs), sedangkan skema key Redis ada di [core/state_store.py](core/state_store.py). Validasi *Anti-Zombie* (`alert.epoch < cam.epoch`) dan *Dedup Window 5 dtk* (`SET dedup:{cam_id}:{detector} NX EX 5`) di `store.ingest_alert()` dapat langsung diadopsi ke backend produksi bersama PostgreSQL dan Auth RBAC.
- **Tim Frontend (FE):**
  Seluruh tampilan panel admin (`Satpamku Admin`) cukup mengonsumsi endpoint `GET /cluster/state`, `GET /cameras/{cam_id}/snapshot`, `POST /cameras`, `POST /nodes/{node_id}/drain`, dan `GET /audit/xlsx` dari `api.py`.

---

## 6. Cara Kerja Algoritma & Arti Istilah di Sistem

### A. Rumus Penilaian Node (*Weighted Least-Loaded* + *Hard Filter*)
Sebelum menghitung skor, setiap node wajib lolos **Hard Filter**:
1. Tidak sedang dalam status **`drain`**.
2. **Capability Matching:** kamera yang butuh GPU (`Pro` / `Bisnis` / VadCLIP) ditolak di `worker-cpu-1`.
3. **VRAM Hard Filter:** sisa VRAM harus >= margin kamera (VRAM dijadikan *hard filter*, bukan bobot utama, karena bobot model disimpan sebagai *Shared Instance* yang tidak turun drastis saat 1 kamera dipindah).
4. **Kapasitas Slot:** `active_cams < cap`.
5. **Batas Aman Target:** untuk menerima kamera pindahan (*Auto-Rebalancing*), node tujuan wajib memiliki beban **`< 65%`**.

Node yang lolos dinilai dengan skor kelonggaran `S(n)` dalam rentang `0.00` sampai `1.00` (makin besar makin longgar):

```text
S(n) = 0.45 * (1 - U_compute) + 0.25 * (1 - C_aktif / C_kap) + 0.20 * (1 - T_norm) + 0.10 * (1 - L_norm)
```
- `U_compute`: utilisasi compute/NVDEC (0..1)
- `C_aktif / C_kap`: rasio slot kamera terpakai
- `T_norm`: normalisasi suhu 40C..90C
- `L_norm`: normalisasi latensi 0..500 ms

Kamera paket **`Dasar`** (`needs_gpu=false`) diprioritaskan masuk ke `worker-cpu-1` selama skornya >= `0.25` agar tidak memboroskan slot GPU.

### B. Alur Migrasi *Make-Before-Break* & *Anti-Zombie*
1. **Hysteresis (`10 dtk` demo / `30 dtk` prod):** Migrasi overload hanya dipicu jika beban node bertahan `>= 85%` terus-menerus selama durasi hysteresis (mencegah perpindahan akibat lonjakan sesaat).
2. **Opportunistic Pick & Max 1 Kamera/Siklus:** Scheduler memilih maksimal 1 kamera per siklus di luar masa *cooldown*, memprioritaskan kamera yang sedang **`Idle`** (tidak ada pelacakan/loitering aktif) dengan bobot beban (`FPS x jumlah detektor`) tertinggi.
3. **SHADOW Warmup:** Worker tujuan membuka stream RTSP dari `MediaMTX` dalam mode `SHADOW` (mengisi *Ring-Buffer* frame, `emit_alert=false`), sementara worker lama tetap memproses kamera.
4. **Atomic Epoch++ (Fencing Token):** Setelah worker tujuan melaporkan `shadow_ready=true`, Scheduler menjalankan skrip Lua atomik (*Compare-And-Swap*) di Redis untuk menaikkan **`Epoch`** (`N -> N+1`) dan mengalihkan kepemilikan ke worker tujuan.
   *(Catatan: `Epoch` di sistem terdistribusi berarti **nomor versi surat tugas kepemilikan**, bukan epoch training AI.)*
5. **Anti-Zombie & Dedup Window 5 Detik:** Jika worker lama sempat *hang* lalu mengirim alarm memakai `Epoch` lama (`epoch < active_epoch`), Backend menolaknya (`REJECTED_STALE_EPOCH`). Jika ada dua alarm identik pada `(cam_id, detector)` dalam 5 detik, alarm kedua dibuang (`DROPPED_DEDUP_5S`).
6. **Penurunan Beban Otomatis:** Saat 1 kamera berhasil dipindahkan keluar dari node overload simulasi, beban sintetis turun ~28% per kamera yang keluar sehingga node kembali berstatus `SEHAT` secara realistis.

### C. Mekanisme Pengaman Lainnya
- **Auto-Failover:** Setiap worker mengirim heartbeat tiap 1.5 detik dengan TTL `10 dtk` (produksi `15 dtk`). Jika container/server mati, key heartbeat kedaluwarsa otomatis di Redis dan Scheduler langsung memindahkan seluruh kameranya ke node sehat lain dengan `Epoch++`.
- **Mode Drain:** Memindahkan seluruh kamera keluar dari sebuah node secara tertib lewat `SHADOW` dan memblokir kamera baru masuk sebelum server dimatikan untuk *maintenance*.
- **Load Shedding & Admission Control:** Jika **semua** server GPU aktif berada di atas `85%`, Scheduler menahan migrasi (mencegah *ping-pong*), menurunkan FPS efektif kamera GPU menjadi 50%, dan menahan kamera GPU baru di **Antrean Admission Control (`UNASSIGNED`)** hingga ada node yang turun di bawah 85% atau node baru (`gpu-node-04`) bergabung.

### D. Arti Status Kartu Server di Dashboard
- **`SEHAT`** (Hijau): beban `< 65%`, siap menerima kamera baru maupun pindahan.
- **`SIAGA`** (Kuning): beban `65% - 84%`, masih boleh menerima kamera baru bila slot belum penuh, tetapi tidak dipilih sebagai tujuan pindahan overload.
- **`OVERLOAD`** (Merah): beban `>= 85%`, menghitung durasi hysteresis hingga memicu pemindahan kamera.
- **`DRAIN`** (Oranye): sedang dikosongkan untuk pemeliharaan, tidak menerima kamera baru/pindahan.
- **`OFFLINE`** (Abu-abu putus-putus): heartbeat TTL habis, seluruh kameranya diambil alih otomatis.

---

## 7. Kontrak Data Redis, REST API & Konfigurasi

### Skema Key Redis (`core/state_store.py`)

| Key Pattern | Tipe | TTL | Fungsi |
| :--- | :--- | :--- | :--- |
| `node:hb:{node_id}` | String (JSON) | 10 dtk | Laporan telemetri heartbeat worker (compute, VRAM, suhu, latensi, slot, FPS) |
| `cam:desired:{cam_id}` | String (JSON) | Permanen | *Desired State Table* (spesifikasi kamera, `owner_node`, `shadow_node`, `state`, `epoch`, `is_idle`, `cooldown_until`) |
| `node:ctrl:{node_id}` | String (JSON) | Permanen | Kontrol operator (`drain`, `stress_override`, `stress_baseline_cams`) |
| `cam:frame:{cam_id}` | Bytes (JPEG) | 6 dtk | Snapshot terbaru (~8-20 KB) dari worker pemilik aktif untuk live preview |
| `stream:alerts` | Redis Stream | Max 500 | Aliran event alert yang sudah lolos validasi Epoch dan Dedup |
| `dedup:{cam_id}:{detector}` | String | 5 dtk | Kunci atomik (`SET NX EX 5`) untuk deduplikasi alarm |
| `audit:migrations` | Redis List | Max 500 | Log riwayat `PLACE`, `SHADOW_START`, `MIGRATE_PROMOTED`, `FAILOVER`, `REJECTED_STALE_EPOCH`, `DROPPED_DEDUP_5S`, `LOAD_SHEDDING` |
| `cluster:flag:{name}` | String (JSON) | Permanen | Status global (`load_shedding`, `scheduler_meta`) |

### Daftar Endpoint FastAPI (`http://localhost:8000`)

| Method & Endpoint | Fungsi |
| :--- | :--- |
| `GET /health` | Cek kesehatan API dan koneksi Redis |
| `GET /cluster/state` | Ambil seluruh kondisi klaster (node + skor `S(n)`, kamera, hysteresis, load shedding, alert, audit) |
| `POST /cameras` | Daftarkan kamera baru (`UNASSIGNED`, otomatis ditempatkan Scheduler dalam ~1 dtk) |
| `DELETE /cameras/{cam_id}` | Hapus kamera dari Desired State |
| `PATCH /cameras/{cam_id}/idle` | Ubah status aktivitas kamera (`Idle` vs `Sibuk`) |
| `GET /cameras/{cam_id}/snapshot` | Ambil gambar JPEG live terbaru dari worker pemilik aktif |
| `POST /nodes/{node_id}/stress` | Suntikkan stress sintetis (`util_pct: 92.0`) atau hapus (`util_pct: null`) |
| `POST /nodes/reset-stress` | Bersihkan seluruh stress override dan mode drain |
| `POST /nodes/{node_id}/drain` | Aktifkan atau matikan mode drain pada node tertentu |
| `POST /alerts` | Endpoint penerima alert dari worker (validasi Fencing Epoch & Dedup 5 dtk) |
| `POST /demo/test-zombie/{cam_id}` | Simulasi alert kadaluwarsa (`epoch = active - 1`) untuk uji Anti-Zombie |
| `POST /demo/test-duplicate/{cam_id}` | Simulasi 2 alert identik dalam 50 ms untuk uji Dedup 5 dtk |
| `POST /demo/reset` | Reset seluruh klaster ke seed awal (`C-101`, `C-201`, `C-202`, `C-301`) |
| `GET /audit/xlsx` | Unduh laporan Excel (`.xlsx`) rapi berisi 2 sheet berformat WIB |
| `GET /audit/csv` | Unduh data mentah audit (`.csv`, UTF-8 BOM, format WIB) |

### Variabel Lingkungan (`docker-compose.yml`)

| Variabel | Default Demo | Nilai Produksi | Keterangan |
| :--- | :--- | :--- | :--- |
| `STREAM_MODE` | `sim` (set `rtsp` untuk video) | `rtsp` | Mode sumber frame worker (`rtsp` via MediaMTX atau `sim`) |
| `LIVE_HLS_URL` | Link HLS CCTV Semarang | RTSP CCTV fisik | Sumber stream live untuk `cam-c-202` di `ffmpeg-feeder` |
| `HYSTERESIS_SEC` | `10` | `30` | Lama overload sebelum migrasi dipicu (detik) |
| `COOLDOWN_SEC` | `30` | `120` - `180` | Jeda anti ping-pong per kamera setelah pindah (detik) |
| `HB_TTL_SEC` | `10` | `15` | Batas waktu heartbeat sebelum node dianggap mati (detik) |
| `OVERLOAD_PCT` | `85` | `85` | Ambang batas utilisasi overload (%) |
| `SAFE_TARGET_PCT` | `65` | `65` | Ambang maksimal node tujuan migrasi (%) |

---

## 8. Panduan Menggunakan Dashboard & Urutan Demo (5 Tab)

Buka **http://localhost:8501**. Bagian atas menampilkan **Peta 4 Server (Grid 2x2)**, **Live Feed CCTV Permukiman Semarang (`C-202`)**, dan **Kejadian Terbaru (jam WIB)**. Klik tab secara berurutan dari kiri ke kanan:

1. **Tab 1 (`1. Tambah Kamera`):**
   Klik `1-Klik: Tambah Kamera Berat (Paket Pro / GPU)` beberapa kali untuk melihat kamera baru (`C-405`, `C-406`, dst.) dibagi rata ke server GPU paling longgar dan tidak pernah masuk ke CPU. Klik `Tambah Kamera Ringan (Dasar / CPU)` untuk melihat kamera dasar diarahkan ke `worker-cpu-1`.
2. **Tab 2 (`2. Pindah Saat Overload`):**
   *(Disarankan klik `Reset Demo ke Awal` di pojok kanan atas dulu bila slot GPU sudah penuh 4/4.)* Klik `Buat worker-gpu-2 Overload (92%)`. Tunggu 10 detik: `C-202` pindah ke `worker-gpu-3` lewat `SHADOW WARMUP -> Ep 2`, video live CCTV Semarang tetap berjalan saat pemiliknya berubah, dan beban `worker-gpu-2` otomatis turun kembali `SEHAT`.
3. **Tab 3 (`3. Anti-Zombie & Dedup 5 dtk`):**
   Klik `Uji Zombie Alert pada C-202` untuk membuktikan `REJECTED_STALE_EPOCH`. Klik `Uji Alert Ganda pada C-202` untuk membuktikan `Alert #1 = ACCEPTED` dan `Alert #2 = DROPPED_DEDUP_5S`.
4. **Tab 4 (`4. Server Mati & Beban Penuh`):**
   - **Auto-Failover:** Klik `A1. Bersihkan Stress Dulu`, lalu matikan `worker-gpu-1` (lewat tombol Stop di Docker Desktop atau `docker stop worker-gpu-1`). Tunggu ~10 detik sampai kartu `worker-gpu-1` berubah `OFFLINE (TTL HABIS)` dan kamera `C-101` otomatis pindah ke node GPU sehat lain. Hidupkan kembali dengan `docker start worker-gpu-1`.
   - **Load Shedding:** Klik `B. Uji Semua GPU Penuh (Load Shedding)` untuk melihat banner merah aktif, penurunan FPS ke 50%, dan munculnya banner kuning `ANTREAN ADMISSION CONTROL` bila ditambah kamera GPU baru.
   - **Mode Drain:** Klik `A1. Bersihkan Stress Dulu` lalu klik `C. Uji Mode Drain (Kosongkan gpu-3)`.
5. **Tab 5 (`5. Laporan Excel & Detail Kamera`):**
   Klik `Unduh Laporan Excel (.xlsx) - Rapi` untuk mendapatkan file `satpamku_laporan_audit.xlsx` (2 sheet: `Ringkasan Eksperimen` dan `Log Audit Lengkap` berformat waktu WIB). Tersedia juga form tambah kamera custom, kamus arti kolom, serta kontrol ubah status `Idle/Sibuk` dan hapus kamera.

---

## 9. Pengujian Otomatis

```powershell
# 1. Jalankan unit test algoritma SchedulerEngine (6 test, < 0.2 detik)
python -m pytest -v tests/test_scheduler_engine.py

# 2. Jalankan uji live end-to-end A1-A6 (pastikan Docker Compose sedang aktif)
python tests/verify_e2e.py
```

---

## 10. Mengganti Sumber Video / Menyambungkan CCTV Fisik

- **Ganti link live HLS / RTSP lain:** ubah variabel `LIVE_HLS_URL` sebelum menjalankan Docker Compose:
  ```powershell
  $env:STREAM_MODE = "rtsp"
  $env:LIVE_HLS_URL = "https://url-stream-baru.m3u8"
  docker compose --profile rtsp up -d
  ```
- **Ganti video cadangan lokal:** timpa file `samples/demo_cctv.mp4` dengan file `.mp4` (codec H.264, 10-20 MB) lalu jalankan `docker restart satpamku-ffmpeg`.
- **Integrasi langsung ke IP Camera RTSP lokal:** jika kamera CCTV fisik berada di jaringan LAN/VPN yang sama dengan `MediaMTX`, tambahkan path RTSP kamera tersebut pada konfigurasi `MediaMTX` dengan `rtspTransport: tcp`; kode `worker.py` dan `scheduler.py` tidak perlu diubah.

---

## 11. Troubleshooting Umum

| Masalah | Penyebab | Solusi |
| :--- | :--- | :--- |
| `Network ... Resource is still in use` saat mematikan Docker | Menjalankan `docker compose down` tanpa flag profil RTSP | Jalankan `docker compose --profile rtsp down` |
| `http://localhost:8501` tidak bisa dibuka | Docker Desktop belum berjalan atau container `monitor` belum up | Pastikan Docker Desktop aktif, cek `docker compose --profile rtsp ps` |
| Port `8501` atau `8000` bentrok | Sudah dipakai aplikasi lain di laptop | Ubah port host di sisi kiri pada `docker-compose.yml` (misal `"8502:8501"`) |
| Kamera overload tidak pindah walau > 10 dtk | Semua server GPU lain sudah penuh (`4/4`) atau `>= 65%` / `DRAIN` | Klik `Reset Demo ke Awal` atau `Normalkan Beban Semua Server` |
| Live CCTV Semarang sempat putus sesaat | Server portal CCTV publik kadang menjatuhkan segmen HLS | Normal; `ffmpeg-feeder` otomatis beralih sebentar ke `samples/demo_cctv.mp4` lalu menyambung ulang |
| Baru clone di Windows lalu `rtsp_feeder.sh` error di container | Git Windows mengubah line ending menjadi CRLF | Pastikan `scripts/rtsp_feeder.sh` menggunakan line ending LF (Unix) |
