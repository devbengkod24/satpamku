from __future__ import annotations

from core.models import (
    AbortShadow,
    CameraAssignment,
    FailoverCamera,
    NodeControl,
    NodeMetrics,
    PlaceCamera,
    PromoteShadow,
    SchedulerAction,
    SchedulerConfig,
    SetLoadShedding,
    StartShadow,
)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def score_node(node: NodeMetrics) -> float:
    """Compute Weighted Least-Loaded headroom score in [0, 1]. Higher means freer."""
    u_compute = _clamp(node.compute_util / 100.0)
    c_ratio = _clamp(node.active_cams / max(1, node.cap))
    # Map hardware temperature (40C..90C) and inference latency (0..500ms) into [0, 1].
    t_norm = _clamp((node.temp_c - 40.0) / 50.0)
    l_norm = _clamp(node.lat_ms / 500.0)
    score = (
        0.45 * (1.0 - u_compute)
        + 0.25 * (1.0 - c_ratio)
        + 0.20 * (1.0 - t_norm)
        + 0.10 * (1.0 - l_norm)
    )
    return round(score, 4)


def is_node_eligible(
    node: NodeMetrics,
    cam: CameraAssignment,
    ctrl: NodeControl,
    config: SchedulerConfig,
    *,
    for_migration: bool,
    allow_high_load: bool = False,
) -> tuple[bool, str]:
    if ctrl.drain:
        return False, "draining"
    if node.node_id == cam.owner_node:
        return False, "current_owner"
    if cam.needs_gpu and node.tier != "GPU":
        return False, "capability_mismatch_cpu"
    if cam.needs_gpu and node.vram_free_gb < cam.vram_margin_gb:
        return False, "vram_hard_filter"
    if node.active_cams >= node.cap:
        return False, "capacity_full"
    if for_migration and node.compute_util >= config.safe_target_pct:
        return False, "target_above_safe_threshold"
    if not for_migration and not allow_high_load and node.compute_util >= config.overload_pct:
        return False, "target_overloaded"
    return True, "ok"


class SchedulerEngine:
    """Pure decision engine translating cluster telemetry into scheduling actions."""

    def __init__(self, config: SchedulerConfig | None = None) -> None:
        self.config = config or SchedulerConfig()
        self._overload_since: dict[str, float] = {}
        self._load_shedding_active: dict[str, bool] = {"GPU": False, "CPU": False}

    def select_best_node(
        self,
        cam: CameraAssignment,
        nodes: dict[str, NodeMetrics],
        controls: dict[str, NodeControl],
        *,
        for_migration: bool,
        allow_high_load: bool = False,
    ) -> tuple[NodeMetrics, float] | None:
        candidates: list[tuple[NodeMetrics, float]] = []
        for node_id, node in nodes.items():
            ctrl = controls.get(node_id, NodeControl())
            ok, _ = is_node_eligible(
                node,
                cam,
                ctrl,
                self.config,
                for_migration=for_migration,
                allow_high_load=allow_high_load,
            )
            if ok:
                candidates.append((node, score_node(node)))

        if not candidates:
            return None

        # Keep basic CPU-capable cameras on CPU nodes when headroom exists to preserve GPU slots.
        if not cam.needs_gpu:
            cpu_candidates = [(n, s) for n, s in candidates if n.tier == "CPU" and s >= 0.25]
            if cpu_candidates:
                candidates = cpu_candidates

        candidates.sort(key=lambda item: (-item[1], item[0].node_id))
        return candidates[0]

    def pick_rebalance_candidate(
        self,
        source_node: str,
        cameras: list[CameraAssignment],
        now: float,
    ) -> CameraAssignment | None:
        """Opportunistic pick: prefer idle cameras outside cooldown with highest load cost."""
        eligible = [
            c
            for c in cameras
            if c.owner_node == source_node
            and c.state == "ACTIVE"
            and now >= c.cooldown_until
        ]
        if not eligible:
            return None
        eligible.sort(key=lambda c: (not c.is_idle, -c.cost_weight, c.cam_id))
        return eligible[0]

    def evaluate(
        self,
        nodes: dict[str, NodeMetrics],
        cameras: list[CameraAssignment],
        controls: dict[str, NodeControl],
        now: float,
    ) -> list[SchedulerAction]:
        actions: list[SchedulerAction] = []
        # Track projected active counts within one evaluation pass to avoid piling placements onto one node.
        projected_nodes = {
            nid: NodeMetrics(**n.to_dict()) for nid, n in nodes.items()
        }
        migrating_sources: set[str] = set()

        for cam in cameras:
            if cam.state != "MIGRATING":
                continue
            if cam.owner_node:
                migrating_sources.add(cam.owner_node)
            if not cam.shadow_node or cam.shadow_node not in projected_nodes:
                actions.append(AbortShadow(cam_id=cam.cam_id, reason="shadow_node_lost"))
                continue
            started = cam.shadow_started_at or now
            if now - started > self.config.shadow_timeout_sec and not cam.shadow_ready:
                actions.append(AbortShadow(cam_id=cam.cam_id, reason="shadow_warmup_timeout"))
                continue
            if cam.shadow_ready and cam.owner_node:
                handoff_ms = round(max(1.0, (now - started) * 1000.0), 1)
                actions.append(
                    PromoteShadow(
                        cam_id=cam.cam_id,
                        source_node=cam.owner_node,
                        target_node=cam.shadow_node,
                        expected_epoch=cam.epoch,
                        new_epoch=cam.epoch + 1,
                        handoff_ms=handoff_ms,
                        reason="shadow_warmup_complete",
                    )
                )

        for cam in cameras:
            if cam.owner_node and cam.owner_node not in projected_nodes:
                picked = self.select_best_node(
                    cam, projected_nodes, controls, for_migration=False, allow_high_load=False
                )
                if not picked:
                    picked = self.select_best_node(
                        cam, projected_nodes, controls, for_migration=False, allow_high_load=True
                    )
                if picked:
                    target, sc = picked
                    target.active_cams += 1
                    actions.append(
                        FailoverCamera(
                            cam_id=cam.cam_id,
                            dead_node=cam.owner_node,
                            target_node=target.node_id,
                            expected_epoch=cam.epoch,
                            new_epoch=cam.epoch + 1,
                            score=sc,
                            reason="heartbeat_ttl_expired",
                        )
                    )

        for cam in cameras:
            if cam.state == "UNASSIGNED" or cam.owner_node is None:
                picked = self.select_best_node(
                    cam, projected_nodes, controls, for_migration=False, allow_high_load=False
                )
                if picked:
                    target, sc = picked
                    target.active_cams += 1
                    actions.append(
                        PlaceCamera(
                            cam_id=cam.cam_id,
                            target_node=target.node_id,
                            new_epoch=cam.epoch + 1,
                            score=sc,
                            reason="initial_balanced_placement",
                        )
                    )

        for node_id in sorted(projected_nodes.keys()):
            ctrl = controls.get(node_id, NodeControl())
            if not ctrl.drain or node_id in migrating_sources:
                continue
            drain_cams = [
                c for c in cameras if c.owner_node == node_id and c.state == "ACTIVE"
            ]
            if not drain_cams:
                continue
            candidate = sorted(drain_cams, key=lambda c: (not c.is_idle, c.cam_id))[0]
            picked = self.select_best_node(
                candidate, projected_nodes, controls, for_migration=False, allow_high_load=False
            )
            if picked:
                target, sc = picked
                target.active_cams += 1
                migrating_sources.add(node_id)
                actions.append(
                    StartShadow(
                        cam_id=candidate.cam_id,
                        source_node=node_id,
                        target_node=target.node_id,
                        score=sc,
                        reason="drain_evacuation",
                    )
                )

        # Evaluate cluster-wide GPU saturation before running overload rebalancing.
        active_gpu_nodes = [
            n
            for nid, n in projected_nodes.items()
            if n.tier == "GPU" and not controls.get(nid, NodeControl()).drain
        ]
        all_gpu_saturated = bool(active_gpu_nodes) and all(
            n.compute_util >= self.config.overload_pct for n in active_gpu_nodes
        )
        if all_gpu_saturated and not self._load_shedding_active["GPU"]:
            self._load_shedding_active["GPU"] = True
            actions.append(
                SetLoadShedding(
                    active=True,
                    tier="GPU",
                    fps_scale=self.config.load_shed_fps_ratio,
                    reason="all_gpu_nodes_over_85_pct",
                )
            )
        elif not all_gpu_saturated and self._load_shedding_active["GPU"]:
            self._load_shedding_active["GPU"] = False
            actions.append(
                SetLoadShedding(
                    active=False,
                    tier="GPU",
                    fps_scale=1.0,
                    reason="gpu_headroom_restored",
                )
            )

        # Prune hysteresis timers for dead nodes.
        for nid in list(self._overload_since.keys()):
            if nid not in projected_nodes:
                del self._overload_since[nid]

        if all_gpu_saturated:
            return actions

        for node_id in sorted(projected_nodes.keys()):
            node = projected_nodes[node_id]
            ctrl = controls.get(node_id, NodeControl())
            if ctrl.drain or node.compute_util < self.config.overload_pct:
                self._overload_since.pop(node_id, None)
                continue

            first_seen = self._overload_since.setdefault(node_id, now)
            if now - first_seen < self.config.hysteresis_sec:
                continue
            if node_id in migrating_sources:
                continue

            candidate = self.pick_rebalance_candidate(node_id, cameras, now)
            if not candidate:
                continue

            picked = self.select_best_node(
                candidate, projected_nodes, controls, for_migration=True
            )
            if not picked:
                continue

            target, sc = picked
            target.active_cams += 1
            migrating_sources.add(node_id)
            # Reset hysteresis timer so at most 1 camera migrates per stabilization window.
            self._overload_since[node_id] = now
            actions.append(
                StartShadow(
                    cam_id=candidate.cam_id,
                    source_node=node_id,
                    target_node=target.node_id,
                    score=sc,
                    reason=f"overload_{node.compute_util:.0f}pct_hysteresis_met",
                )
            )

        return actions

    def overload_duration(self, node_id: str, now: float) -> float:
        started = self._overload_since.get(node_id)
        if started is None:
            return 0.0
        return round(max(0.0, now - started), 1)
