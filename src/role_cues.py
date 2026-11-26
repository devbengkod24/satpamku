"""Petunjuk peran per ID dari gerak kotak: siapa yang MENYERANG, siapa KORBAN.

VadCLIP hanya tahu "ada kekerasan di sekitar orang ini", sehingga korban ikut
mendapat skor tinggi. Modul ini menambah petunjuk dari lintasan tiap ID
(semua dalam satuan tinggi badan orang itu, supaya tidak tergantung jarak kamera):

  approach  kecepatan ID ini BERGERAK MENDEKATI orang lain (bukan sebaliknya).
            Penyerang biasanya yang datang/menerjang; korban diam lalu didatangi.
  speed     kecepatan gerak tertinggi (persentil 90).
  contact   porsi waktu berdekatan (< 1 tinggi badan) dengan orang lain.
  down      porsi waktu tubuh "rebah" (kotak melebar / tinggi menyusut) -> ciri korban.

Skor penyerang = approach + 0.3*speed - 1.5*down (+ sedikit bobot skor VadCLIP per ID).
Ini heuristik tanpa pelatihan; bobotnya sengaja sederhana. Data `true_suspect_track_id`
dari label_app nanti bisa dipakai untuk melatih pengganti yang lebih baik.
"""

import numpy as np

NEAR = 3.0      # jarak (tinggi badan) di mana "mendekati orang lain" dihitung
CONTACT = 1.0   # jarak (tinggi badan) yang dianggap bersentuhan
DT_MIN = 0.25   # detik minimal antar sampel untuk menghitung kecepatan


def _track_arrays(samples):
    a = np.asarray(samples, dtype=np.float64)          # (n, 5): t, x1, y1, x2, y2
    t = a[:, 0]
    cx, cy = (a[:, 1] + a[:, 3]) / 2, (a[:, 2] + a[:, 4]) / 2
    w, h = a[:, 3] - a[:, 1], a[:, 4] - a[:, 2]
    return t, cx, cy, w, h


def _velocity(t, cx, cy, ref_h):
    """Kecepatan (tinggi badan/detik) di tiap sampel, dihitung ke sampel >= DT_MIN sebelumnya."""
    vx, vy = np.zeros_like(t), np.zeros_like(t)
    j = 0
    for i in range(len(t)):
        while j + 1 < i and t[i] - t[j + 1] >= DT_MIN:
            j += 1
        if t[i] - t[j] >= DT_MIN:
            vx[i] = (cx[i] - cx[j]) / (t[i] - t[j]) / ref_h
            vy[i] = (cy[i] - cy[j]) / (t[i] - t[j]) / ref_h
    return vx, vy


def role_scores(history, t0, t1, id_scores=None):
    """history: {track_id: [(t, x1, y1, x2, y2), ...]} -> {track_id: dict fitur + 'aggressor'}."""
    tracks = {}
    for tid, samples in history.items():
        if not samples:
            continue
        t, cx, cy, w, h = _track_arrays(samples)
        ref_h = float(np.median(h)) or 1.0              # tinggi badan normal ID ini
        vx, vy = _velocity(t, cx, cy, ref_h)
        m = (t >= t0) & (t <= t1)
        if not m.any():
            continue
        tracks[tid] = dict(t=t, cx=cx, cy=cy, w=w, h=h, vx=vx, vy=vy, ref_h=ref_h, m=m)

    out = {}
    for tid, a in tracks.items():
        m = a["m"]
        t, cx, cy, vx, vy, ref_h = a["t"][m], a["cx"][m], a["cy"][m], a["vx"][m], a["vy"][m], a["ref_h"]
        speed = float(np.percentile(np.hypot(vx, vy), 90))
        closing, dists = [], []
        for oid, b in tracks.items():
            if oid == tid:
                continue
            ok = (t >= b["t"][0]) & (t <= b["t"][-1])     # hanya saat orang lain juga terlihat
            if not ok.any():
                continue
            ox = np.interp(t[ok], b["t"], b["cx"])
            oy = np.interp(t[ok], b["t"], b["cy"])
            dx, dy = (ox - cx[ok]) / ref_h, (oy - cy[ok]) / ref_h
            d = np.hypot(dx, dy)
            dists.append(d)
            near = (d < NEAR) & (d > 1e-6)
            # komponen kecepatan ID INI ke arah orang lain (positif = mendekat)
            closing.append(((vx[ok] * dx + vy[ok] * dy) / np.maximum(d, 1e-6))[near])
        closing = np.concatenate(closing) if closing else np.empty(0)
        dists = np.concatenate(dists) if dists else np.empty(0)
        pos = closing[closing > 0]
        approach = float(np.percentile(pos, 90)) if pos.size else 0.0
        contact = float(np.mean(dists < CONTACT)) if dists.size else 0.0
        h_all = a["h"][m]
        w_all = a["w"][m]
        down = float(np.mean((w_all > h_all) | (h_all < 0.6 * ref_h)))
        vad = (id_scores or {}).get(tid)
        aggressor = approach + 0.3 * speed - 1.5 * down + 0.3 * (vad or 0.0)
        out[tid] = {
            "approach": round(approach, 3), "speed": round(speed, 3),
            "contact": round(contact, 3), "down": round(down, 3),
            "others_nearby": bool(dists.size and (dists < NEAR).any()),
            "aggressor": round(float(aggressor), 3),
        }
    return out


MIN_ACTIVE_SPEED = 0.3   # tinggi badan/detik: di bawah ini orang praktis diam


def describe_person(p: dict) -> str:
    """Ringkasan satu orang dari meta.json['persons'] untuk ditampilkan ke validator."""
    r = p.get("role")
    vad = f"VadCLIP {p['max_score']:.2f}" if p.get("max_score") is not None else "VadCLIP -"
    if not r:
        return f"ID {p['track_id']} (terlihat terlalu singkat, {vad})"
    return (f"ID {p['track_id']} (penyerang {r['aggressor']:.2f}: mendekat {r['approach']:.2f}, "
            f"gerak {r['speed']:.2f}, rebah {r['down']:.0%}; {vad})")


def pick_suspects(roles):
    """Urutkan ID dari paling mungkin penyerang. Kembalikan (urutan, ID utama atau None).

    None = "belum jelas": lebih baik tidak menuduh daripada menuduh orang yang diam,
    rebah, atau korban yang tertinggal sendirian setelah pelaku pergi.
    """
    if not roles:
        return [], None
    order = sorted(roles, key=lambda k: roles[k]["aggressor"], reverse=True)
    top = roles[order[0]]
    if top["down"] > 0.5:                # yang "teratas" justru rebah -> tidak meyakinkan
        return order, None
    if top["approach"] <= 0 and top["speed"] < MIN_ACTIVE_SPEED:
        return order, None               # tidak mendekati siapa pun dan hampir diam
    return order, order[0]               # termasuk satu orang aktif (pencurian/vandalisme/pembakaran)
