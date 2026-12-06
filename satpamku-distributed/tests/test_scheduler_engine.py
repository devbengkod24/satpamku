from __future__ import annotations

import pytest

from core.models import (
    AbortShadow,
    CameraAssignment,
    FailoverCamera,
    NodeControl,
    NodeMetrics,
    PlaceCamera,
    PromoteShadow,
    SchedulerConfig,
    SetLoadShedding,
    StartShadow,
)
from core.scheduler_engine import SchedulerEngine, is_node_eligible, score_node


def _node(
    node_id: str,
    tier: str = "GPU",
    util: float = 40.0,
    cams: int = 1,
    cap: int = 4,
    vram_used: float = 10.0,
    vram_max: float = 24.0,
    temp: float = 60.0,
    lat: float = 120.0,
) -> NodeMetrics:
    return NodeMetrics(
        node_id=node_id,
        tier=tier,
        hw_label="Sim",
        compute_util=util,
        vram_used_gb=vram_used,
        vram_max_gb=vram_max,
        temp_c=temp,
        lat_ms=lat,
        active_cams=cams,
        cap=cap,
        fps_avg=15.0,
    )


def _cam(
    cam_id: str,
    needs_gpu: bool = True,
    owner: str | None = None,
    state: str = "UNASSIGNED",
    epoch: int = 0,
    is_idle: bool = True,
    fps: int = 15,
    detectors: list[str] | None = None,
) -> CameraAssignment:
    return CameraAssignment(
        cam_id=cam_id,
        name=cam_id,
        location="Lab",
        pkg="Bisnis" if needs_gpu else "Dasar",
        needs_gpu=needs_gpu,
        target_fps=fps,
        effective_fps=fps,
        detectors=detectors or (["VadCLIP", "Running"] if needs_gpu else ["Zona Pagar"]),
        vram_margin_gb=0.5 if needs_gpu else 0.0,
        owner_node=owner,
        state=state,
        epoch=epoch,
        is_idle=is_idle,
    )


def test_capability_and_vram_hard_filter() -> None:
    cfg = SchedulerConfig()
    gpu_cam = _cam("C-900", needs_gpu=True)

    cpu = _node("worker-cpu-1", tier="CPU", util=10.0, vram_used=0.0, vram_max=0.0)
    ok, reason = is_node_eligible(cpu, gpu_cam, NodeControl(), cfg, for_migration=False)
    assert not ok
    assert reason == "capability_mismatch_cpu"

    low_vram_gpu = _node("worker-gpu-full", tier="GPU", util=30.0, vram_used=23.8, vram_max=24.0)
    ok, reason = is_node_eligible(low_vram_gpu, gpu_cam, NodeControl(), cfg, for_migration=False)
    assert not ok
    assert reason == "vram_hard_filter"


def test_a1_balanced_placement_prefers_least_loaded_and_cpu_for_basic() -> None:
    engine = SchedulerEngine()
    nodes = {
        "worker-gpu-1": _node("worker-gpu-1", util=70.0, cams=3, temp=72.0),
        "worker-gpu-3": _node("worker-gpu-3", util=30.0, cams=0, temp=55.0),
        "worker-cpu-1": _node("worker-cpu-1", tier="CPU", util=20.0, cams=0, vram_used=0.0, vram_max=0.0),
    }
    cameras = [
        _cam("C-NEW-GPU", needs_gpu=True),
        _cam("C-NEW-CPU", needs_gpu=False),
    ]
    actions = engine.evaluate(nodes, cameras, {}, now=100.0)
    placements = {a.cam_id: a for a in actions if isinstance(a, PlaceCamera)}

    assert placements["C-NEW-GPU"].target_node == "worker-gpu-3"
    assert placements["C-NEW-GPU"].new_epoch == 1
    assert placements["C-NEW-CPU"].target_node == "worker-cpu-1"
    assert score_node(nodes["worker-gpu-3"]) > score_node(nodes["worker-gpu-1"])


def test_a2_hysteresis_opportunistic_pick_shadow_and_atomic_promote() -> None:
    cfg = SchedulerConfig(hysteresis_sec=10.0, overload_pct=85.0, safe_target_pct=65.0)
    engine = SchedulerEngine(cfg)
    nodes = {
        "worker-gpu-2": _node("worker-gpu-2", util=92.0, cams=2, temp=82.0),
        "worker-gpu-3": _node("worker-gpu-3", util=35.0, cams=0, temp=58.0),
    }
    # C-201 has active track (is_idle=False); C-202 is idle and must be picked first.
    c201 = _cam("C-201", owner="worker-gpu-2", state="ACTIVE", epoch=1, is_idle=False, fps=20)
    c202 = _cam("C-202", owner="worker-gpu-2", state="ACTIVE", epoch=1, is_idle=True, fps=20)
    cameras = [c201, c202]

    # Before hysteresis elapses, no migration starts.
    assert engine.evaluate(nodes, cameras, {}, now=100.0) == []
    assert engine.evaluate(nodes, cameras, {}, now=109.0) == []

    # After 10s sustained overload, StartShadow fires for at most 1 idle camera (C-202).
    actions = engine.evaluate(nodes, cameras, {}, now=110.5)
    assert len(actions) == 1
    assert isinstance(actions[0], StartShadow)
    assert actions[0].cam_id == "C-202"
    assert actions[0].target_node == "worker-gpu-3"

    # Simulate worker-gpu-3 finishing SHADOW ring-buffer warmup 250ms later.
    c202.state = "MIGRATING"
    c202.shadow_node = "worker-gpu-3"
    c202.shadow_started_at = 110.5
    c202.shadow_ready = True

    promo_actions = engine.evaluate(nodes, cameras, {}, now=110.75)
    assert len(promo_actions) == 1
    promo = promo_actions[0]
    assert isinstance(promo, PromoteShadow)
    assert promo.expected_epoch == 1
    assert promo.new_epoch == 2
    assert promo.handoff_ms == pytest.approx(250.0, abs=1.0)


def test_a4_failover_and_drain() -> None:
    engine = SchedulerEngine()
    # worker-gpu-1 disappeared from healthy heartbeats.
    nodes = {
        "worker-gpu-2": _node("worker-gpu-2", util=55.0, cams=2),
        "worker-gpu-3": _node("worker-gpu-3", util=30.0, cams=0),
    }
    c101 = _cam("C-101", owner="worker-gpu-1", state="ACTIVE", epoch=1)
    c202 = _cam("C-202", owner="worker-gpu-2", state="ACTIVE", epoch=1)

    actions = engine.evaluate(
        nodes,
        [c101, c202],
        {"worker-gpu-2": NodeControl(drain=True)},
        now=200.0,
    )
    failovers = [a for a in actions if isinstance(a, FailoverCamera)]
    shadows = [a for a in actions if isinstance(a, StartShadow)]

    assert len(failovers) == 1
    assert failovers[0].cam_id == "C-101"
    assert failovers[0].target_node == "worker-gpu-3"
    assert failovers[0].new_epoch == 2

    assert len(shadows) == 1
    assert shadows[0].cam_id == "C-202"
    assert shadows[0].target_node == "worker-gpu-3"
    assert shadows[0].reason == "drain_evacuation"


def test_a5_load_shedding_when_all_gpu_nodes_saturated() -> None:
    cfg = SchedulerConfig(hysteresis_sec=5.0, overload_pct=85.0)
    engine = SchedulerEngine(cfg)
    nodes = {
        "worker-gpu-1": _node("worker-gpu-1", util=90.0, cams=2),
        "worker-gpu-2": _node("worker-gpu-2", util=92.0, cams=2),
        "worker-gpu-3": _node("worker-gpu-3", util=88.0, cams=2),
    }
    c202 = _cam("C-202", owner="worker-gpu-2", state="ACTIVE", epoch=1)

    actions = engine.evaluate(nodes, [c202], {}, now=100.0)
    assert any(isinstance(a, SetLoadShedding) and a.active for a in actions)
    assert not any(isinstance(a, StartShadow) for a in actions)

    # When gpu-3 recovers, load shedding turns back off.
    nodes["worker-gpu-3"].compute_util = 45.0
    actions2 = engine.evaluate(nodes, [c202], {}, now=106.0)
    assert any(isinstance(a, SetLoadShedding) and not a.active for a in actions2)


def test_shadow_aborts_if_target_node_dies_mid_warmup() -> None:
    engine = SchedulerEngine()
    nodes = {"worker-gpu-2": _node("worker-gpu-2", util=90.0, cams=2)}
    c202 = _cam("C-202", owner="worker-gpu-2", state="MIGRATING", epoch=1)
    c202.shadow_node = "worker-gpu-3"
    c202.shadow_started_at = 50.0

    actions = engine.evaluate(nodes, [c202], {}, now=55.0)
    assert AbortShadow(cam_id="C-202", reason="shadow_node_lost") in actions
    assert any(isinstance(a, SetLoadShedding) and a.active for a in actions)
