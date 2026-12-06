from __future__ import annotations

import logging
import os
import signal
import sys
import time

from core.models import (
    AbortShadow,
    AuditRecord,
    FailoverCamera,
    PlaceCamera,
    PromoteShadow,
    SchedulerConfig,
    SetLoadShedding,
    StartShadow,
)
from core.scheduler_engine import SchedulerEngine
from core.state_store import RedisStateStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [SCHEDULER] %(levelname)s %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("scheduler")


def build_config() -> SchedulerConfig:
    return SchedulerConfig(
        overload_pct=float(os.getenv("OVERLOAD_PCT", "85")),
        safe_target_pct=float(os.getenv("SAFE_TARGET_PCT", "65")),
        hysteresis_sec=float(os.getenv("HYSTERESIS_SEC", "10")),
        cooldown_sec=float(os.getenv("COOLDOWN_SEC", "30")),
        shadow_timeout_sec=float(os.getenv("SHADOW_TIMEOUT_SEC", "15")),
    )


def main() -> None:
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    hb_ttl = int(os.getenv("HB_TTL_SEC", "10"))
    tick_sec = float(os.getenv("SCHEDULER_TICK_SEC", "1.0"))

    store = RedisStateStore(redis_url=redis_url, hb_ttl_sec=hb_ttl)
    cfg = build_config()
    engine = SchedulerEngine(cfg)

    while True:
        try:
            if store.ping():
                break
        except Exception:
            log.info("Waiting for Redis at %s...", redis_url)
            time.sleep(1.0)

    if os.getenv("SEED_DEMO", "true").lower() == "true":
        seeded = store.seed_demo_cameras(force=False)
        log.info("Camera desired state ready (%d cameras)", len(seeded))

    running = True

    def _stop(*_args: object) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    log.info(
        "Started (hysteresis=%ss, cooldown=%ss, hb_ttl=%ss, overload=%s%%, safe_target=%s%%)",
        cfg.hysteresis_sec,
        cfg.cooldown_sec,
        hb_ttl,
        cfg.overload_pct,
        cfg.safe_target_pct,
    )

    while running:
        now = time.time()
        try:
            nodes = store.list_healthy_nodes()
            cameras = store.list_cameras()
            controls = store.list_node_controls()
            actions = engine.evaluate(nodes, cameras, controls, now)

            for act in actions:
                if isinstance(act, PlaceCamera):
                    if store.commit_placement(act.cam_id, act.target_node, act.new_epoch):
                        msg = f"Placed {act.cam_id} -> {act.target_node} (score={act.score}, epoch={act.new_epoch})"
                        log.info(msg)
                        store.append_audit(
                            AuditRecord(
                                ts=now,
                                event_type="PLACE",
                                cam_id=act.cam_id,
                                source_node="",
                                target_node=act.target_node,
                                epoch=act.new_epoch,
                                handoff_ms=0.0,
                                detail=msg,
                            )
                        )

                elif isinstance(act, StartShadow):
                    if store.start_shadow(act.cam_id, act.target_node, now):
                        msg = (
                            f"Start SHADOW {act.cam_id}: {act.source_node} -> {act.target_node} "
                            f"(score={act.score}, reason={act.reason})"
                        )
                        log.info(msg)
                        store.append_audit(
                            AuditRecord(
                                ts=now,
                                event_type="SHADOW_START",
                                cam_id=act.cam_id,
                                source_node=act.source_node,
                                target_node=act.target_node,
                                epoch=0,
                                handoff_ms=0.0,
                                detail=msg,
                            )
                        )

                elif isinstance(act, PromoteShadow):
                    cooldown_until = now + cfg.cooldown_sec
                    ok = store.promote_or_failover_atomic(
                        cam_id=act.cam_id,
                        target_node=act.target_node,
                        expected_epoch=act.expected_epoch,
                        new_epoch=act.new_epoch,
                        cooldown_until=cooldown_until,
                    )
                    if ok:
                        msg = (
                            f"Promoted {act.cam_id}: {act.source_node} -> {act.target_node} "
                            f"(epoch {act.expected_epoch}->{act.new_epoch}, handoff={act.handoff_ms}ms)"
                        )
                        log.info(msg)
                        store.append_audit(
                            AuditRecord(
                                ts=now,
                                event_type="MIGRATE_PROMOTED",
                                cam_id=act.cam_id,
                                source_node=act.source_node,
                                target_node=act.target_node,
                                epoch=act.new_epoch,
                                handoff_ms=act.handoff_ms,
                                detail=msg,
                            )
                        )

                elif isinstance(act, AbortShadow):
                    store.abort_shadow(act.cam_id)
                    msg = f"Aborted SHADOW {act.cam_id}: {act.reason}"
                    log.warning(msg)
                    store.append_audit(
                        AuditRecord(
                            ts=now,
                            event_type="SHADOW_ABORTED",
                            cam_id=act.cam_id,
                            source_node="",
                            target_node="",
                            epoch=0,
                            handoff_ms=0.0,
                            detail=msg,
                        )
                    )

                elif isinstance(act, FailoverCamera):
                    cooldown_until = now + cfg.cooldown_sec
                    ok = store.promote_or_failover_atomic(
                        cam_id=act.cam_id,
                        target_node=act.target_node,
                        expected_epoch=act.expected_epoch,
                        new_epoch=act.new_epoch,
                        cooldown_until=cooldown_until,
                    )
                    if ok:
                        msg = (
                            f"Failover {act.cam_id}: {act.dead_node} (dead) -> {act.target_node} "
                            f"(epoch {act.expected_epoch}->{act.new_epoch}, score={act.score})"
                        )
                        log.warning(msg)
                        store.append_audit(
                            AuditRecord(
                                ts=now,
                                event_type="FAILOVER",
                                cam_id=act.cam_id,
                                source_node=act.dead_node,
                                target_node=act.target_node,
                                epoch=act.new_epoch,
                                handoff_ms=0.0,
                                detail=msg,
                            )
                        )

                elif isinstance(act, SetLoadShedding):
                    store.set_cluster_flag(
                        "load_shedding",
                        {
                            "active": act.active,
                            "tier": act.tier,
                            "fps_scale": act.fps_scale,
                            "reason": act.reason,
                            "ts": now,
                        },
                    )
                    store.apply_fps_scale(act.tier, act.fps_scale, min_fps=cfg.min_shed_fps)
                    event_type = "LOAD_SHEDDING_ON" if act.active else "LOAD_SHEDDING_OFF"
                    msg = f"{event_type} ({act.tier}): {act.reason}, fps_scale={act.fps_scale}"
                    log.warning(msg)
                    store.append_audit(
                        AuditRecord(
                            ts=now,
                            event_type=event_type,
                            cam_id="*",
                            source_node="",
                            target_node="",
                            epoch=0,
                            handoff_ms=0.0,
                            detail=msg,
                        )
                    )

            overload_timers = {
                nid: engine.overload_duration(nid, now) for nid in nodes
            }
            store.set_cluster_flag(
                "scheduler_meta",
                {
                    "last_tick": now,
                    "overload_timers": overload_timers,
                    "hysteresis_sec": cfg.hysteresis_sec,
                    "cooldown_sec": cfg.cooldown_sec,
                    "hb_ttl_sec": hb_ttl,
                    "overload_pct": cfg.overload_pct,
                    "safe_target_pct": cfg.safe_target_pct,
                },
            )
        except Exception as exc:
            log.exception("Scheduler loop error: %s", exc)

        time.sleep(tick_sec)


if __name__ == "__main__":
    main()
