from __future__ import annotations

import datetime
import html
import os
from typing import Any

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="Satpamku Control Plane",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Inherit UDINUS light design tokens from satpamku-admin-mockup.html.
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

      html, body, [class*="css"] {
        font-family: 'Poppins', system-ui, -apple-system, sans-serif;
        color: #333333;
      }
      .stApp {
        background-color: #eff0f2;
      }
      [data-testid="stDecoration"], .stDeployButton, header[data-testid="stHeader"] {
        display: none !important;
      }
      .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        max-width: 1260px;
      }
      button:focus-visible, input:focus-visible, select:focus-visible {
        outline: 2px solid #114d91 !important;
        outline-offset: 2px !important;
      }
      .sp-topbar {
        background: #ffffff;
        border: 1px solid #d5dae0;
        border-top: 4px solid #114d91;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 14px;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
      }
      .sp-title {
        margin: 0;
        font-size: 1.25rem;
        font-weight: 700;
        color: #003366;
      }
      .sp-sub {
        margin: 2px 0 0 0;
        font-size: 0.82rem;
        color: #555e68;
      }
      .sp-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        align-items: center;
      }
      .sp-chip {
        display: inline-block;
        padding: 3px 9px;
        border-radius: 6px;
        font-size: 0.76rem;
        font-weight: 600;
      }
      .sp-ok { background: #d1e7dd; color: #0f5132; }
      .sp-warn { background: #fef3c7; color: #7c2d12; }
      .sp-err { background: #f8d7da; color: #842029; }
      .sp-info { background: #dbeafe; color: #114d91; }
      .sp-muted { background: #e5e7eb; color: #374151; }
      .sp-banner-err {
        background: #f8d7da;
        border: 1px solid #f1aeb5;
        color: #842029;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 12px;
        font-size: 0.86rem;
        font-weight: 500;
      }
      .sp-result-box {
        background: #ffffff;
        border: 1px solid #114d91;
        border-left: 4px solid #114d91;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 14px;
        font-size: 0.85rem;
        color: #1f2937;
      }
      .sp-node {
        background: #ffffff;
        border: 1px solid #d5dae0;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
      }
      .sp-node-overload {
        border: 2px solid #dc2626;
        background: #fffafa;
      }
      .sp-node-drain {
        border: 2px solid #d97706;
        background: #fffdf5;
      }
      .sp-node-dead {
        border: 2px dashed #9ca3af;
        background: #f3f4f6;
        opacity: 0.9;
      }
      .sp-node-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
      }
      .sp-node-name {
        font-weight: 700;
        font-size: 0.98rem;
        color: #003366;
      }
      .sp-node-role {
        font-size: 0.76rem;
        color: #555e68;
      }
      .sp-bar-track {
        width: 100%;
        height: 8px;
        background: #e5e7eb;
        border-radius: 4px;
        overflow: hidden;
        margin: 8px 0;
      }
      .sp-bar-fill {
        height: 100%;
        border-radius: 4px;
      }
      .sp-metrics {
        display: flex;
        flex-wrap: wrap;
        gap: 14px;
        font-size: 0.78rem;
        color: #4b5563;
        margin-bottom: 10px;
      }
      .sp-metrics b {
        color: #111827;
      }
      .sp-cam-list {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        min-height: 28px;
        align-items: center;
      }
      .sp-cam-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        background: #eef4fc;
        color: #003366;
        border: 1px solid #bfdbfe;
      }
      .sp-cam-shadow {
        background: #fef3c7;
        color: #7c2d12;
        border: 1px solid #f59e0b;
      }
      .sp-cam-empty {
        font-size: 0.78rem;
        color: #6b7280;
        font-style: italic;
      }
      .sp-section-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #003366;
        margin: 6px 0 8px 0;
      }
      .sp-goal {
        background: #f8fafc;
        border: 1px solid #dbe2ea;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 12px;
        font-size: 0.84rem;
        color: #1f2937;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

EXPECTED_NODES = [
    ("worker-gpu-1", "GPU", "Server GPU 1 (Pro / Bisnis)"),
    ("worker-gpu-2", "GPU", "Server GPU 2 (Target Uji Overload)"),
    ("worker-gpu-3", "GPU", "Server GPU 3 (Cadangan Longgar)"),
    ("worker-cpu-1", "CPU", "Server CPU (Khusus Paket Dasar)"),
]


def api_get(path: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        r = requests.get(f"{API_URL}{path}", timeout=2.5)
        r.raise_for_status()
        return r.json(), None
    except Exception as exc:
        return None, str(exc)


def api_post(path: str, payload: dict[str, Any] | None = None) -> tuple[dict[str, Any] | None, str | None]:
    try:
        r = requests.post(f"{API_URL}{path}", json=payload or {}, timeout=3.0)
        if r.status_code >= 400:
            return None, str(r.json().get("detail", r.text))
        return r.json(), None
    except Exception as exc:
        return None, str(exc)


def api_patch(path: str, payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    try:
        r = requests.patch(f"{API_URL}{path}", json=payload, timeout=3.0)
        if r.status_code >= 400:
            return None, str(r.json().get("detail", r.text))
        return r.json(), None
    except Exception as exc:
        return None, str(exc)


def api_delete(path: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        r = requests.delete(f"{API_URL}{path}", timeout=3.0)
        if r.status_code >= 400:
            return None, str(r.json().get("detail", r.text))
        return r.json(), None
    except Exception as exc:
        return None, str(exc)


WIB = datetime.timezone(datetime.timedelta(hours=7))


def fmt_time(ts: float | int | None) -> str:
    if not ts:
        return "-"
    return datetime.datetime.fromtimestamp(float(ts), tz=WIB).strftime("%H:%M:%S")


def set_note(msg: str) -> None:
    st.session_state["demo_note"] = f"[{datetime.datetime.now(tz=WIB).strftime('%H:%M:%S')} WIB] {msg}"


def render_node_card(
    nid: str,
    role_label: str,
    node: dict[str, Any] | None,
    owned_cams: list[dict[str, Any]],
    shadow_cams: list[dict[str, Any]],
    hyst_sec: float,
) -> None:
    if node is None:
        st.markdown(
            f"""
            <div class="sp-node sp-node-dead">
              <div class="sp-node-head">
                <div>
                  <span class="sp-node-name">{html.escape(nid)}</span>
                  <span class="sp-node-role"> | {html.escape(role_label)}</span>
                </div>
                <span class="sp-chip sp-err">OFFLINE (TTL HABIS)</span>
              </div>
              <div class="sp-bar-track"><div class="sp-bar-fill" style="width:0%; background:#9ca3af;"></div></div>
              <div class="sp-cam-list">
                <span class="sp-cam-empty">Server tidak mengirim heartbeat. Seluruh kameranya diambil alih otomatis oleh Scheduler.</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    util = float(node["compute_util"])
    score = float(node["score"])
    is_drain = bool(node["drain"])
    elapsed = float(node.get("overload_elapsed_s", 0.0))

    cls = "sp-node"
    chip_cls = "sp-ok"
    chip_txt = "SEHAT"
    bar_col = "#114d91"

    if is_drain:
        cls += " sp-node-drain"
        chip_cls = "sp-warn"
        chip_txt = "DRAIN (DIKOSONGKAN)"
        bar_col = "#d97706"
    elif util >= 85.0:
        cls += " sp-node-overload"
        chip_cls = "sp-err"
        chip_txt = f"OVERLOAD {elapsed:.0f}/{hyst_sec:.0f} dtk"
        bar_col = "#dc2626"
    elif util >= 65.0:
        chip_cls = "sp-warn"
        chip_txt = "SIAGA"
        bar_col = "#ca8a04"

    cam_html_parts: list[str] = []
    for c in owned_cams:
        idle_tag = "" if c["is_idle"] else " (Sibuk)"
        cam_html_parts.append(
            f'<span class="sp-cam-pill">{html.escape(c["cam_id"])}: {html.escape(c["name"])} · Ep {c["epoch"]}{idle_tag}</span>'
        )
    for c in shadow_cams:
        cam_html_parts.append(
            f'<span class="sp-cam-pill sp-cam-shadow">SHADOW WARMUP: {html.escape(c["cam_id"])}</span>'
        )
    if not cam_html_parts:
        cam_html_parts.append('<span class="sp-cam-empty">Kosong (siap menerima kamera baru / pindahan)</span>')

    st.markdown(
        f"""
        <div class="{cls}">
          <div class="sp-node-head">
            <div>
              <span class="sp-node-name">{html.escape(nid)}</span>
              <span class="sp-node-role"> | {html.escape(role_label)}</span>
            </div>
            <span class="sp-chip {chip_cls}">{html.escape(chip_txt)}</span>
          </div>
          <div class="sp-bar-track">
            <div class="sp-bar-fill" style="width:{min(100.0, util):.1f}%; background:{bar_col};"></div>
          </div>
          <div class="sp-metrics">
            <span>Beban: <b>{util:.0f}%</b></span>
            <span>Skor Longgar: <b>{score:.2f}</b></span>
            <span>Slot: <b>{node['active_cams']}/{node['cap']}</b></span>
            <span>FPS: <b>{node['fps_avg']:.1f}</b></span>
            <span>Suhu: <b>{node['temp_c']:.0f}C</b></span>
          </div>
          <div class="sp-cam-list">{''.join(cam_html_parts)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.fragment(run_every="1s")
def render_live_stage() -> None:
    state, err = api_get("/cluster/state")
    if err or not state:
        st.error(
            f"Control API ({API_URL}) belum merespons: {err}. "
            "Jalankan `docker compose --profile rtsp up -d` terlebih dahulu."
        )
        return

    nodes_map = {n["node_id"]: n for n in state.get("nodes", [])}
    cameras: list[dict[str, Any]] = state.get("cameras", [])
    sched_meta: dict[str, Any] = state.get("scheduler_meta", {})
    load_shed: dict[str, Any] = state.get("load_shedding", {})
    audit_items: list[dict[str, Any]] = state.get("audit", [])

    modes = sorted({n.get("stream_mode", "sim") for n in nodes_map.values()})
    mode_txt = "/".join(modes).upper() if modes else "OFFLINE"
    hyst_sec = float(sched_meta.get("hysteresis_sec", 10))
    last_tick = fmt_time(sched_meta.get("last_tick"))

    h_left, h_right = st.columns([9, 2], vertical_alignment="center")
    with h_left:
        st.markdown(
            f"""
            <div class="sp-topbar">
              <div>
                <h1 class="sp-title">Satpamku Distributed Control Plane</h1>
                <p class="sp-sub">Pantau perpindahan kamera antar server secara langsung. Ikuti tab Langkah 1 sampai 4 di bawah untuk demo.</p>
              </div>
              <div class="sp-chips">
                <span class="sp-chip sp-info">Video: {html.escape(mode_txt)}</span>
                <span class="sp-chip sp-ok">Server Hidup: {len(nodes_map)} / 4</span>
                <span class="sp-chip sp-muted">Total Kamera: {len(cameras)}</span>
                <span class="sp-chip sp-muted">Update: {last_tick}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h_right:
        if st.button("Reset Demo ke Awal", use_container_width=True):
            _, e = api_post("/demo/reset")
            set_note(f"Error: {e}" if e else "Klaster kembali bersih ke kondisi awal (C-101, C-201, C-202, C-301).")
            st.rerun()

    if load_shed.get("active"):
        scale = int(float(load_shed.get("fps_scale", 0.5)) * 100)
        st.markdown(
            f'<div class="sp-banner-err">LOAD SHEDDING AKTIF: Semua server GPU di atas 85%. '
            f'Scheduler menahan migrasi dan menurunkan FPS analisis menjadi {scale}% agar sistem tidak crash.</div>',
            unsafe_allow_html=True,
        )

    pending_cams = [c for c in cameras if c.get("state") == "UNASSIGNED" or not c.get("owner_node")]
    if pending_cams:
        pending_labels = ", ".join(f"{c['cam_id']} ({c['pkg']})" for c in pending_cams)
        st.markdown(
            f'<div class="sp-banner-err" style="background:#fef3c7; border-color:#f59e0b; color:#7c2d12;">'
            f'ANTREAN ADMISSION CONTROL ({len(pending_cams)} kamera menunggu server longgar): '
            f'<b>{html.escape(pending_labels)}</b>. Semua server yang cocok sedang penuh atau di atas 85%; '
            f'kamera otomatis masuk begitu ada server di bawah 85% atau node baru bergabung.</div>',
            unsafe_allow_html=True,
        )

    if "demo_note" in st.session_state:
        st.markdown(
            f'<div class="sp-result-box">{html.escape(st.session_state["demo_note"])}</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sp-section-title">Peta 4 Server & Kamera yang Sedang Diproses (Live)</div>', unsafe_allow_html=True)
    r1c1, r1c2 = st.columns(2, gap="medium")
    r2c1, r2c2 = st.columns(2, gap="medium")
    slots = [r1c1, r1c2, r2c1, r2c2]

    for col, (nid, _tier, role_label) in zip(slots, EXPECTED_NODES):
        owned = [c for c in cameras if c.get("owner_node") == nid]
        shadow = [c for c in cameras if c.get("state") == "MIGRATING" and c.get("shadow_node") == nid]
        with col:
            render_node_card(nid, role_label, nodes_map.get(nid), owned, shadow, hyst_sec)

    # Live CCTV preview card showing real frame decoded by whichever worker owns C-202.
    live_cam = next((c for c in cameras if c["cam_id"] == "C-202"), cameras[0] if cameras else None)
    if live_cam and mode_txt != "SIM":
        st.markdown('<div class="sp-section-title">Live Feed CCTV Permukiman Semarang (Diproses Worker Aktif)</div>', unsafe_allow_html=True)
        pv_left, pv_right = st.columns([4, 8], gap="medium")
        with pv_left:
            try:
                snap = requests.get(f"{API_URL}/cameras/{live_cam['cam_id']}/snapshot", timeout=2.0)
                if snap.status_code == 200:
                    st.image(
                        snap.content,
                        caption=f"{live_cam['cam_id']} ({live_cam['name']}) | Owner: {live_cam['owner_node']} | Epoch {live_cam['epoch']}",
                        use_container_width=True,
                    )
                else:
                    st.info("Menunggu frame RTSP pertama dari MediaMTX...")
            except Exception:
                st.info("Preview frame belum tersedia.")
        with pv_right:
            owner_now = live_cam.get("owner_node") or "ANTREAN"
            shadow_now = live_cam.get("shadow_node") or "-"
            owner_node_obj = nodes_map.get(owner_now)
            fps_now = owner_node_obj["fps_avg"] if owner_node_obj else 0.0
            st.markdown(
                f"""
                <div class="sp-node" style="margin-bottom:0;">
                  <div class="sp-node-head">
                    <span class="sp-node-name">{html.escape(live_cam['cam_id'])} | CCTV Permukiman Semarang (Live HLS -> MediaMTX)</span>
                    <span class="sp-chip sp-ok">{html.escape(live_cam['state'])}</span>
                  </div>
                  <div class="sp-metrics" style="margin-top:10px;">
                    <span>Diproses Oleh: <b>{html.escape(owner_now)}</b></span>
                    <span>Shadow Target: <b>{html.escape(shadow_now)}</b></span>
                    <span>Epoch Aktif: <b>{live_cam['epoch']}</b></span>
                    <span>FPS Aktual: <b>{fps_now:.1f} fps</b></span>
                    <span>Resolusi Substream: <b>704x576 H.264</b></span>
                  </div>
                  <div style="font-size:0.8rem; color:#4b5563;">
                    Frame di samping diambil langsung dari worker pemilik aktif. Saat <b>worker-gpu-2</b> overload di Tab 2,
                    perhatikan video tetap berjalan sementara label <b>Diproses Oleh</b> berpindah ke <b>worker-gpu-3 (Epoch naik)</b> tanpa putus.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Show recent 6 live events right below the 4 servers so transitions are visible immediately.
    st.markdown('<div class="sp-section-title">Kejadian Terbaru di Klaster (Otomatis Update)</div>', unsafe_allow_html=True)
    if not audit_items:
        st.info("Belum ada kejadian demo. Klik salah satu tombol pada tab Langkah 1 sampai 4 di bawah untuk memulai.")
    else:
        rows = [
            {
                "Jam": fmt_time(a.get("ts")),
                "Aksi": a.get("event_type", ""),
                "Kamera": a.get("cam_id", ""),
                "Dari -> Ke": f"{a.get('source_node') or '-'} -> {a.get('target_node') or '-'}",
                "Epoch": a.get("epoch", 0),
                "Handoff (ms)": a.get("handoff_ms") or "-",
                "Ringkasan": a.get("detail", ""),
            }
            for a in audit_items[:8]
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)


render_live_stage()

st.markdown('<div class="sp-section-title">Panduan Demo 4 Langkah (Klik Berurutan dari Tab 1 ke Tab 4)</div>', unsafe_allow_html=True)
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Tambah Kamera (Placement)",
        "2. Pindah Saat Overload",
        "3. Anti-Zombie & Dedup 5 dtk",
        "4. Server Mati & Beban Penuh",
        "5. Laporan Excel & Detail Kamera",
    ]
)

def next_free_cam_id(prefix_num: int) -> str:
    st_now, _ = api_get("/cluster/state")
    existing = {c["cam_id"] for c in (st_now or {}).get("cameras", [])}
    num = prefix_num
    while f"C-{num}" in existing:
        num += 1
    return f"C-{num}"


with tab1:
    st.markdown(
        '<div class="sp-goal"><b>Yang dibuktikan ke dosen:</b> Saat kamera baru masuk, Scheduler memilih server paling longgar '
        'dan memeriksa kecocokan hardware. Kamera berat (<b>Pro / VadCLIP</b>) wajib masuk ke <b>GPU paling longgar</b> '
        'dan ditolak di CPU. Kamera ringan (<b>Dasar</b>) masuk ke <b>worker-cpu-1</b> agar hemat GPU. '
        'Kamu bisa klik berkali-kali untuk melihat pembagian merata otomatis.</div>',
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    if c1.button("1-Klik: Tambah Kamera Berat (Paket Pro / GPU)", type="primary", use_container_width=True):
        new_cid = next_free_cam_id(405)
        _, err = api_post(
            "/cameras",
            {
                "cam_id": new_cid,
                "name": f"Kamera GPU {new_cid}",
                "location": "Area Pro",
                "pkg": "Pro",
                "target_fps": 15,
                "is_idle": True,
            },
        )
        set_note(
            f"Info: {err}"
            if err
            else f"Langkah 1: {new_cid} (Pro/VadCLIP) didaftarkan. Lihat di Peta 4 Server atas, otomatis masuk ke server GPU paling longgar (bukan CPU)."
        )
        st.rerun()

    if c2.button("1-Klik: Tambah Kamera Ringan (Paket Dasar / CPU)", use_container_width=True):
        new_cid = next_free_cam_id(501)
        _, err = api_post(
            "/cameras",
            {
                "cam_id": new_cid,
                "name": f"Kamera Dasar {new_cid}",
                "location": "Area Dasar",
                "pkg": "Dasar",
                "target_fps": 10,
                "is_idle": True,
            },
        )
        set_note(
            f"Info: {err}"
            if err
            else f"Langkah 1: {new_cid} (Dasar) didaftarkan. Lihat di atas, Scheduler mengarahkannya ke worker-cpu-1."
        )
        st.rerun()

with tab2:
    st.markdown(
        '<div class="sp-goal"><b>Yang dibuktikan ke dosen:</b> Saat <b>worker-gpu-2</b> keberatan (&gt;85% selama 10 dtk hysteresis), '
        'Scheduler memilih kamera yang sedang tenang (<b>C-202</b>, bukan C-201 yang sibuk), membuka stream di <b>worker-gpu-3</b> '
        'dalam mode <b>SHADOW</b> dulu, lalu menaikkan <b>Epoch 1 -&gt; 2</b> secara atomik sebelum memutus di worker-gpu-2 (nol blind spot).</div>',
        unsafe_allow_html=True,
    )
    o1, o2 = st.columns(2)
    if o1.button("Buat worker-gpu-2 Overload (92%)", type="primary", use_container_width=True):
        _, err = api_post("/nodes/worker-gpu-2/stress", {"util_pct": 92.0})
        set_note(
            f"Error: {err}"
            if err
            else "Langkah 2: worker-gpu-2 sekarang OVERLOAD 92%. Tunggu 10 detik di Peta Server atas dan lihat C-202 pindah ke worker-gpu-3 (Epoch 2)."
        )
        st.rerun()
    if o2.button("Normalkan Beban Semua Server (Reset Stress)", use_container_width=True):
        _, err = api_post("/nodes/reset-stress")
        set_note(f"Error: {err}" if err else "Beban semua server sudah dinormalkan kembali.")
        st.rerun()

with tab3:
    st.markdown(
        '<div class="sp-goal"><b>Yang dibuktikan ke dosen:</b> Setelah C-202 berpindah (Epoch naik), '
        'jika server lama yang sempat hang mengirim alarm telat (<b>Zombie Alert</b>), Backend menolaknya (<b>REJECTED_STALE_EPOCH</b>). '
        'Jika ada 2 alarm yang sama dalam 5 detik, alarm kedua otomatis dibuang (<b>DROPPED_DEDUP_5S</b>).</div>',
        unsafe_allow_html=True,
    )
    z1, z2 = st.columns(2)
    if z1.button("Uji Zombie Alert pada C-202 (Epoch Lama)", type="primary", use_container_width=True):
        res, err = api_post("/demo/test-zombie/C-202")
        if err:
            set_note(f"Error: {err}")
        else:
            set_note(
                f"Langkah 3 (Anti-Zombie): Kirim epoch={res['sent_epoch']} saat epoch aktif={res['active_epoch']} -> Hasil: {res['status']}."
            )
        st.rerun()

    if z2.button("Uji Alert Ganda pada C-202 (2x dalam 5 dtk)", use_container_width=True):
        res, err = api_post("/demo/test-duplicate/C-202")
        if err:
            set_note(f"Error: {err}")
        else:
            set_note(
                f"Langkah 3 (Dedup 5 dtk): Alert #1 = {res['first']['status']}, Alert #2 = {res['second']['status']}."
            )
        st.rerun()

with tab4:
    st.markdown(
        '<div class="sp-goal"><b>Yang dibuktikan ke dosen:</b> '
        '(A) <b>Auto-Failover:</b> jika server <b>worker-gpu-1</b> mati mendadak, lease-nya hangus dalam ~10 detik dan kamera <b>C-101</b> '
        'otomatis pindah ke server GPU lain. '
        '(B) <b>Load Shedding:</b> jika semua GPU &gt;85%, sistem menahan migrasi dan menurunkan FPS sementara.</div>',
        unsafe_allow_html=True,
    )
    f1, f2, f3 = st.columns(3)
    if f1.button("A1. Bersihkan Stress Dulu", use_container_width=True):
        _, err = api_post("/nodes/reset-stress")
        set_note(
            f"Error: {err}"
            if err
            else "Stress bersih. Sekarang matikan worker-gpu-1 di Docker Desktop (tombol Stop biru) atau ketik `docker stop worker-gpu-1`."
        )
        st.rerun()
    if f2.button("B. Uji Semua GPU Penuh (Load Shedding)", use_container_width=True):
        for nid in ("worker-gpu-1", "worker-gpu-2", "worker-gpu-3"):
            api_post(f"/nodes/{nid}/stress", {"util_pct": 90.0})
        set_note("Langkah 4 (Load Shedding): Semua server GPU di-set 90%. Lihat banner merah di atas dan penurunan FPS efektif.")
        st.rerun()
    if f3.button("C. Uji Mode Drain (Kosongkan gpu-3)", use_container_width=True):
        _, err = api_post("/nodes/worker-gpu-3/drain", {"drain": True})
        set_note(f"Error: {err}" if err else "Mode Drain aktif pada worker-gpu-3. Seluruh kameranya dievakuasi tertib ke node sehat lain.")
        st.rerun()

    st.caption("Cara mematikan & menghidupkan worker-gpu-1 untuk uji Auto-Failover (bisa juga lewat tombol Stop/Play di Docker Desktop):")
    st.code("docker stop worker-gpu-1    # tunggu ~10 dtk, lihat C-101 pindah otomatis\ndocker start worker-gpu-1   # hidupkan kembali setelah selesai", language="powershell")

with tab5:
    with st.container(border=True):
        st.markdown("**1. Unduh Laporan Bukti Eksperimen (Siap Lampiran Report)**")
        st.caption(
            "File Excel (.xlsx) berisi 2 sheet rapi: Ringkasan Eksperimen (total migrasi, rata-rata handoff ms, failover, "
            "anti-zombie, dedup) dan Log Audit Lengkap dengan format jam WIB, warna status, serta lebar kolom otomatis."
        )
        dl1, dl2 = st.columns(2)
        try:
            xlsx_resp = requests.get(f"{API_URL}/audit/xlsx", timeout=3.0)
            if xlsx_resp.status_code == 200:
                dl1.download_button(
                    "Unduh Laporan Excel (.xlsx) - Rapi",
                    data=xlsx_resp.content,
                    file_name="satpamku_laporan_audit.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    use_container_width=True,
                )
        except Exception:
            dl1.caption("Laporan Excel tersedia saat API aktif.")

        try:
            csv_resp = requests.get(f"{API_URL}/audit/csv", timeout=2.0)
            if csv_resp.status_code == 200:
                dl2.download_button(
                    "Unduh Data Mentah (.csv - Format WIB)",
                    data=csv_resp.text,
                    file_name="satpamku_audit_metrics.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        except Exception:
            dl2.caption("Ekspor CSV tersedia saat API aktif.")

    with st.container(border=True):
        st.markdown("**2. Tambah Kamera Custom (Jika Dosen Minta ID & Nama Sendiri)**")
        st.caption(
            "Gunakan form ini bila saat demo dosen meminta mendaftarkan kamera dengan ID, paket (Pro/Bisnis = GPU, Dasar = CPU), "
            "atau target FPS tertentu."
        )
        with st.form("custom_cam_form", clear_on_submit=True):
            cc1, cc2, cc3, cc4 = st.columns([2, 3, 2, 2])
            cid = cc1.text_input("ID Kamera", placeholder="C-501")
            cname = cc2.text_input("Nama Lokasi", placeholder="Lobi Utama")
            cpkg = cc3.selectbox("Paket AI", ["Pro", "Bisnis", "Dasar"])
            cfps = cc4.number_input("Target FPS", min_value=5, max_value=30, value=15, step=5)
            if st.form_submit_button("Daftarkan Kamera Custom", type="primary"):
                if not cid.strip() or not cname.strip():
                    st.warning("Isi ID Kamera dan Nama Lokasi terlebih dahulu.")
                else:
                    _, err = api_post(
                        "/cameras",
                        {
                            "cam_id": cid.strip(),
                            "name": cname.strip(),
                            "location": "Custom",
                            "pkg": cpkg,
                            "target_fps": int(cfps),
                            "is_idle": True,
                        },
                    )
                    set_note(f"Error: {err}" if err else f"Kamera custom {cid.strip().upper()} ({cpkg}) didaftarkan.")
                    st.rerun()

    with st.container(border=True):
        st.markdown("**3. Detail Tabel Kamera & Kontrol Status Idle/Sibuk**")
        st.markdown(
            '<div class="sp-goal"><b>Arti Kolom Penting:</b> '
            '<b>Owner</b> = server pemilik aktif; '
            '<b>Shadow</b> = server tujuan saat proses warmup Make-Before-Break; '
            '<b>Epoch</b> = nomor versi surat tugas kepemilikan (naik +1 tiap pindah, menolak alarm server lama); '
            '<b>FPS (Aktif/Target)</b> = turun 50% saat Load Shedding aktif; '
            '<b>Status Aktivitas (Idle/Sibuk)</b> = Scheduler memprioritaskan memindah kamera <b>Idle</b> agar pelacakan/loitering kamera <b>Sibuk</b> tidak terputus; '
            '<b>Cooldown</b> = jeda anti ping-pong setelah kamera baru pindah.</div>',
            unsafe_allow_html=True,
        )
        st_now, _ = api_get("/cluster/state")
        if st_now and st_now.get("cameras"):
            cams_now = st_now["cameras"]
            st.dataframe(
                [
                    {
                        "Cam ID": c["cam_id"],
                        "Nama": c["name"],
                        "Paket": f"{c['pkg']} ({'GPU' if c['needs_gpu'] else 'CPU'})",
                        "Owner": c["owner_node"] or "ANTREAN (UNASSIGNED)",
                        "Shadow": c["shadow_node"] or "-",
                        "State": c["state"],
                        "Epoch": c["epoch"],
                        "FPS (Aktif/Target)": f"{c['effective_fps']}/{c['target_fps']}",
                        "Aktivitas": "Idle (Boleh Pindah)" if c["is_idle"] else "Sibuk (Dilindungi)",
                        "Cooldown (dtk)": c["cooldown_remaining_s"],
                    }
                    for c in cams_now
                ],
                use_container_width=True,
                hide_index=True,
            )
            st.caption("Ubah status Idle/Sibuk untuk mendemonstrasikan Opportunistic Pick (kamera Sibuk dilewati saat migrasi), atau hapus kamera uji:")
            dc1, dc2, dc3 = st.columns([3, 3, 2])
            target_cam = dc1.selectbox("Pilih kamera", [c["cam_id"] for c in cams_now], key="adv_cam")
            cur = next((c for c in cams_now if c["cam_id"] == target_cam), None)
            if cur:
                btn_txt = "Set Jadi Idle (Boleh Dipindah)" if not cur["is_idle"] else "Set Jadi Sibuk (Lindungi Track)"
                if dc2.button(btn_txt, use_container_width=True):
                    api_patch(f"/cameras/{target_cam}/idle", {"is_idle": not cur["is_idle"]})
                    set_note(f"Status {target_cam} diubah menjadi {'Idle' if not cur['is_idle'] else 'Sibuk'}.")
                    st.rerun()
                if dc3.button(f"Hapus {target_cam}", use_container_width=True):
                    api_delete(f"/cameras/{target_cam}")
                    set_note(f"Kamera {target_cam} dihapus dari klaster.")
                    st.rerun()
