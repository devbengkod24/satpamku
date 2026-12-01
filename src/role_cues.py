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
    """Ringkasan teknis satu orang dari meta.json['persons'] (untuk detail developer)."""
    r = p.get("role")
    vad = f"VadCLIP {p['max_score']:.2f}" if p.get("max_score") is not None else "VadCLIP -"
    beh = []
    if (p.get("running_frames") or 0) > 0:
        spd = p.get("max_speed_bh")
        beh.append(f"lari {spd:.1f} BH/dtk" if spd is not None else "lari")
    if (p.get("loitering_frames") or 0) > 0:
        dur = p.get("max_loiter_s")
        beh.append(f"diam {dur:.1f} dtk" if dur is not None else "diam lama")
    if (p.get("crowd_frames") or 0) > 0:
        beh.append("kerumunan")
    beh_txt = f"; perilaku: {', '.join(beh)}" if beh else ""
    if not r:
        return f"ID {p['track_id']} (terlihat terlalu singkat, {vad}{beh_txt})"
    return (f"ID {p['track_id']} (penyerang {r['aggressor']:.2f}: mendekat {r['approach']:.2f}, "
            f"gerak {r['speed']:.2f}, rebah {r['down']:.0%}; {vad}{beh_txt})")


def describe_person_human(p: dict, *, is_suspect: bool = False, is_intruder: bool = False) -> str:
    """Ringkasan bahasa sehari-hari satu orang untuk tampilan operator/satpam."""
    tid = p["track_id"]
    if is_intruder or (p.get("intrusion_frames") or 0) > 0:
        return f"ID {tid} — Masuk Zona Pagar"

    beh_tags = []
    if (p.get("running_frames") or 0) > 0:
        spd = p.get("max_speed_bh")
        beh_tags.append(f"berlari cepat ({spd:.1f}x tinggi/dtk)" if spd else "berlari cepat")
    if (p.get("loitering_frames") or 0) > 0:
        dur = p.get("max_loiter_s")
        beh_tags.append(f"berlama-lama ({dur:.0f} dtk)" if dur else "berlama-lama")
    if (p.get("crowd_frames") or 0) > 0:
        beh_tags.append("di dalam kerumunan")

    r = p.get("role")
    if not r:
        if beh_tags:
            prefix = "Dugaan Pelaku" if is_suspect else "Terdeteksi"
            return f"ID {tid} — {prefix} ({', '.join(beh_tags)})"
        tag = "Dugaan Pelaku" if is_suspect else "Terlihat sekilas"
        return f"ID {tid} — {tag}"

    cues = list(beh_tags)
    if r.get("down", 0) >= 0.5:
        cues.append("terjatuh/rebah")
    else:
        if r.get("approach", 0) >= 0.25:
            cues.append("mendekat cepat")
        if r.get("contact", 0) >= 0.25:
            cues.append("kontak dekat")
        elif r.get("speed", 0) >= 0.6 and not any("berlari" in t for t in cues):
            cues.append("bergerak cepat")

    if is_suspect:
        alasan = f" ({', '.join(cues)})" if cues else " (paling aktif di lokasi)"
        return f"ID {tid} — Dugaan Pelaku{alasan}"
    if r.get("down", 0) >= 0.5:
        return f"ID {tid} — Diduga Korban ({', '.join(cues)})"
    if cues:
        return f"ID {tid} — Orang di lokasi ({', '.join(cues)})"
    return f"ID {tid} — Orang di lokasi"


def summarize_event_human(meta: dict) -> str:
    """Ringkasan 1 kalimat ramah operator untuk kolom Ringkasan di tabel event."""
    persons = meta.get("persons") or []
    sid = meta.get("suspect_track_id")
    intruders = set(meta.get("intrusion_track_ids") or [])
    runners = meta.get("running_track_ids") or []
    loiterers = meta.get("loitering_track_ids") or []
    beh_alerts = set(meta.get("behavior_alerts") or [])
    max_crowd = int(meta.get("max_crowd_count") or 0)
    src = meta.get("trigger_source") or "vadclip"
    triggers = set(meta.get("triggers") or [])

    parts = []
    if (src in ("fence_roi", "both", "fence_roi+behavior", "all") or "fence_roi" in triggers) and intruders:
        ids_txt = ", ".join(f"ID {i}" for i in sorted(intruders))
        parts.append(f"{ids_txt} memasuki Zona Pagar")

    if runners:
        r_txt = ", ".join(f"ID {i}" for i in runners[:3])
        parts.append(f"{r_txt} berlari cepat")

    if loiterers:
        l_txt = ", ".join(f"ID {i}" for i in loiterers[:3])
        parts.append(f"{l_txt} berlama-lama di area")

    if "Crowded" in beh_alerts:
        parts.append(f"Kerumunan terdeteksi (maks. {max_crowd} orang)")

    beh_mentioned = set(runners) | set(loiterers)
    if sid is not None and sid not in intruders and sid not in beh_mentioned:
        sp = next((p for p in persons if p.get("track_id") == sid), None)
        if sp and sp.get("role"):
            r = sp["role"]
            acts = []
            if r.get("approach", 0) >= 0.25:
                acts.append("mendekat cepat")
            if r.get("contact", 0) >= 0.25:
                acts.append("kontak dekat")
            elif r.get("speed", 0) >= 0.6:
                acts.append("bergerak cepat")
            act_txt = " & ".join(acts) if acts else "paling aktif"
            parts.append(f"ID {sid} {act_txt}")
        else:
            parts.append(f"Dugaan pelaku ID {sid}")

    victims = [
        p["track_id"] for p in persons
        if p.get("track_id") != sid and p.get("role") and p["role"].get("down", 0) >= 0.5
    ]
    if victims:
        v_txt = ", ".join(f"ID {v}" for v in victims[:2])
        parts.append(f"{v_txt} terlihat terjatuh")

    if not parts:
        if persons:
            parts.append(f"{len(persons)} orang terlihat, pelaku belum meyakinkan")
        else:
            parts.append("Anomali adegan terdeteksi (tidak ada orang terdeteksi jelas)")
    return "; ".join(parts)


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
