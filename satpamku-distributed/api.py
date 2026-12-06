from __future__ import annotations

import os
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, Field

from core.models import AlertEvent, CameraAssignment, NodeControl
from core.scheduler_engine import score_node
from core.state_store import RedisStateStore

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
HB_TTL_SEC = int(os.getenv("HB_TTL_SEC", "10"))

app = FastAPI(title="Satpamku Distributed Control API", version="1.0.0")
store = RedisStateStore(redis_url=REDIS_URL, hb_ttl_sec=HB_TTL_SEC)


class CreateCameraRequest(BaseModel):
    cam_id: str = Field(..., min_length=2, max_length=24)
    name: str = Field(..., min_length=1, max_length=60)
    location: str = Field(default="Area Uji", max_length=60)
    pkg: str = Field(default="Pro", pattern="^(Dasar|Pro|Bisnis)$")
    target_fps: int = Field(default=15, ge=5, le=30)
    is_idle: bool = True


class StressRequest(BaseModel):
    util_pct: float | None = Field(default=92.0, ge=0.0, le=100.0)


class DrainRequest(BaseModel):
    drain: bool


class IdleToggleRequest(BaseModel):
    is_idle: bool


class AlertRequest(BaseModel):
    cam_id: str
    node_id: str
    epoch: int = Field(..., ge=0)
    detector: str = "VadCLIP: Perkelahian"
    score: float = Field(default=0.86, ge=0.0, le=1.0)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"ok": store.ping(), "ts": time.time()}


@app.get("/cluster/state")
def cluster_state() -> dict[str, Any]:
    nodes = store.list_healthy_nodes()
    controls = store.list_node_controls()
    cameras = store.list_cameras()
    sched_meta = store.get_cluster_flag("scheduler_meta")
    load_shed = store.get_cluster_flag("load_shedding")
    overload_timers = sched_meta.get("overload_timers", {})

    node_rows: list[dict[str, Any]] = []
    for nid in sorted(nodes.keys()):
        node = nodes[nid]
        ctrl = controls.get(nid, NodeControl())
        row = node.to_dict()
        row["score"] = score_node(node)
        row["drain"] = ctrl.drain
        row["stress_override"] = ctrl.stress_override
        row["overload_elapsed_s"] = overload_timers.get(nid, 0.0)
        node_rows.append(row)

    cam_rows: list[dict[str, Any]] = []
    for cam in cameras:
        row = cam.to_dict()
        row["cost_weight"] = cam.cost_weight
        row["cooldown_remaining_s"] = round(max(0.0, cam.cooldown_until - time.time()), 1)
        cam_rows.append(row)

    return {
        "ts": time.time(),
        "nodes": node_rows,
        "cameras": cam_rows,
        "load_shedding": load_shed,
        "scheduler_meta": sched_meta,
        "recent_alerts": store.list_recent_alerts(count=20),
        "audit": store.list_audit(limit=60),
    }


@app.post("/cameras")
def add_camera(req: CreateCameraRequest) -> dict[str, Any]:
    cam_id = req.cam_id.strip().upper()
    if store.get_camera(cam_id):
        raise HTTPException(status_code=409, detail=f"Kamera {cam_id} sudah terdaftar.")

    needs_gpu = req.pkg in ("Pro", "Bisnis")
    detectors = (
        ["VadCLIP", "Zona Pagar", "Running", "Loitering"]
        if needs_gpu
        else ["Zona Pagar", "Running", "Loitering"]
    )
    cam = CameraAssignment(
        cam_id=cam_id,
        name=req.name.strip(),
        location=req.location.strip(),
        pkg=req.pkg,
        needs_gpu=needs_gpu,
        target_fps=req.target_fps,
        effective_fps=req.target_fps,
        detectors=detectors,
        vram_margin_gb=0.5 if needs_gpu else 0.0,
        is_idle=req.is_idle,
        state="UNASSIGNED",
        epoch=0,
    )
    store.save_camera(cam)
    return {"status": "queued_for_placement", "camera": cam.to_dict()}


@app.delete("/cameras/{cam_id}")
def remove_camera(cam_id: str) -> dict[str, Any]:
    if not store.delete_camera(cam_id):
        raise HTTPException(status_code=404, detail=f"Kamera {cam_id} tidak ditemukan.")
    return {"deleted": cam_id}


@app.patch("/cameras/{cam_id}/idle")
def toggle_camera_idle(cam_id: str, req: IdleToggleRequest) -> dict[str, Any]:
    cam = store.get_camera(cam_id)
    if not cam:
        raise HTTPException(status_code=404, detail=f"Kamera {cam_id} tidak ditemukan.")
    cam.is_idle = req.is_idle
    store.save_camera(cam)
    return {"cam_id": cam_id, "is_idle": cam.is_idle}


@app.post("/nodes/{node_id}/stress")
def set_node_stress(node_id: str, req: StressRequest) -> dict[str, Any]:
    clear = req.util_pct is None
    baseline_cams = None
    if not clear:
        nodes = store.list_healthy_nodes()
        if node_id in nodes:
            baseline_cams = nodes[node_id].active_cams
    ctrl = store.set_node_control(
        node_id,
        stress_override=req.util_pct,
        stress_baseline_cams=baseline_cams,
        clear_stress=clear,
    )
    return {"node_id": node_id, "control": ctrl.to_dict()}


@app.post("/nodes/reset-stress")
def reset_all_stress() -> dict[str, Any]:
    store.reset_all_controls()
    return {"status": "all_controls_cleared"}


@app.post("/nodes/{node_id}/drain")
def set_node_drain(node_id: str, req: DrainRequest) -> dict[str, Any]:
    ctrl = store.set_node_control(node_id, drain=req.drain)
    return {"node_id": node_id, "control": ctrl.to_dict()}


@app.post("/alerts")
def receive_alert(req: AlertRequest) -> dict[str, Any]:
    event = AlertEvent(
        cam_id=req.cam_id,
        node_id=req.node_id,
        epoch=req.epoch,
        detector=req.detector,
        score=req.score,
        ts=time.time(),
    )
    status, detail = store.ingest_alert(event, dedup_ttl_sec=5)
    return {"status": status, "detail": detail, "event": event.to_dict()}


@app.post("/demo/test-zombie/{cam_id}")
def simulate_zombie_alert(cam_id: str) -> dict[str, Any]:
    cam = store.get_camera(cam_id)
    if not cam:
        raise HTTPException(status_code=404, detail=f"Kamera {cam_id} tidak ditemukan.")
    stale_epoch = max(0, cam.epoch - 1)
    event = AlertEvent(
        cam_id=cam.cam_id,
        node_id="worker-gpu-2-zombie",
        epoch=stale_epoch,
        detector="VadCLIP: Perkelahian",
        score=0.88,
        ts=time.time(),
    )
    status, detail = store.ingest_alert(event, dedup_ttl_sec=5)
    return {"status": status, "detail": detail, "active_epoch": cam.epoch, "sent_epoch": stale_epoch}


@app.post("/demo/test-duplicate/{cam_id}")
def simulate_duplicate_alert(cam_id: str) -> dict[str, Any]:
    cam = store.get_camera(cam_id)
    if not cam:
        raise HTTPException(status_code=404, detail=f"Kamera {cam_id} tidak ditemukan.")
    now = time.time()
    detector = "Behavior: Loitering"
    first = AlertEvent(cam.cam_id, cam.owner_node or "worker", cam.epoch, detector, 0.79, now)
    second = AlertEvent(cam.cam_id, cam.owner_node or "worker", cam.epoch, detector, 0.81, now + 0.05)
    s1, d1 = store.ingest_alert(first, dedup_ttl_sec=5)
    s2, d2 = store.ingest_alert(second, dedup_ttl_sec=5)
    return {"first": {"status": s1, "detail": d1}, "second": {"status": s2, "detail": d2}}


@app.post("/demo/reset")
def reset_demo() -> dict[str, Any]:
    cams = store.seed_demo_cameras(force=True)
    return {"status": "demo_reset", "cameras": [c.cam_id for c in cams]}


@app.get("/cameras/{cam_id}/snapshot")
def get_camera_snapshot(cam_id: str) -> Response:
    data = store.get_camera_snapshot(cam_id.strip().upper())
    if not data:
        raise HTTPException(status_code=404, detail="Snapshot belum tersedia.")
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/audit/csv", response_class=PlainTextResponse)
def download_audit_csv() -> PlainTextResponse:
    csv_body = store.export_audit_csv()
    return PlainTextResponse(
        content=csv_body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=satpamku_audit_metrics.csv"},
    )


@app.get("/audit/xlsx")
def download_audit_xlsx() -> Response:
    xlsx_bytes = store.export_audit_xlsx()
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": "attachment; filename=satpamku_laporan_audit.xlsx"},
    )
