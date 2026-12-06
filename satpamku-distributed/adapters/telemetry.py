from __future__ import annotations

import psutil

from core.models import NodeControl, NodeMetrics


class TelemetryCollector:
    """Combines real container psutil metrics with optional synthetic stress overrides."""

    def __init__(
        self,
        node_id: str,
        tier: str,
        hw_label: str,
        cap: int,
        vram_max_gb: float,
        stream_mode: str,
    ) -> None:
        self.node_id = node_id
        self.tier = tier
        self.hw_label = hw_label
        self.cap = cap
        self.vram_max_gb = vram_max_gb
        self.stream_mode = stream_mode
        # Prime psutil so subsequent non-blocking calls return accurate deltas.
        psutil.cpu_percent(interval=None)

    def sample(
        self,
        active_cams: int,
        fps_avg: float,
        ctrl: NodeControl,
    ) -> NodeMetrics:
        real_cpu = float(psutil.cpu_percent(interval=None))
        # Estimate base compute utilization from active camera ratio when container is lightly loaded.
        cam_ratio = active_cams / max(1, self.cap)
        base_compute = round(min(98.0, 12.0 + cam_ratio * 62.0), 1)
        compute_util = round(max(real_cpu, base_compute), 1)

        if ctrl.stress_override is not None:
            # Drop simulated stress realistically (~28% per camera migrated off the node).
            dropped_cams = 0
            if ctrl.stress_baseline_cams is not None and ctrl.stress_baseline_cams > 0:
                dropped_cams = max(0, ctrl.stress_baseline_cams - active_cams)
            effective_stress = float(ctrl.stress_override) - (dropped_cams * 28.0)
            compute_util = round(max(base_compute, min(100.0, effective_stress)), 1)

        # Shared model instance: VRAM holds base weights once loaded and grows slightly per stream buffer.
        if self.tier == "GPU":
            vram_used = round(min(self.vram_max_gb, 8.4 + active_cams * 0.65), 2)
        else:
            vram_used = 0.0

        temp_c = round(46.0 + (compute_util / 100.0) * 39.0, 1)
        lat_ms = round(65.0 + (compute_util / 100.0) * 260.0 + active_cams * 8.0, 1)

        return NodeMetrics(
            node_id=self.node_id,
            tier=self.tier,
            hw_label=self.hw_label,
            compute_util=compute_util,
            vram_used_gb=vram_used,
            vram_max_gb=self.vram_max_gb,
            temp_c=temp_c,
            lat_ms=lat_ms,
            active_cams=active_cams,
            cap=self.cap,
            fps_avg=round(fps_avg, 1),
            stream_mode=self.stream_mode,
        )
