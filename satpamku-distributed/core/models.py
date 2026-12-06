from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class NodeMetrics:
    node_id: str
    tier: str  # "GPU" or "CPU"
    hw_label: str
    compute_util: float
    vram_used_gb: float
    vram_max_gb: float
    temp_c: float
    lat_ms: float
    active_cams: int
    cap: int
    fps_avg: float
    stream_mode: str = "sim"
    updated_at: float = 0.0

    @property
    def vram_free_gb(self) -> float:
        return max(0.0, self.vram_max_gb - self.vram_used_gb)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NodeMetrics:
        return cls(**data)


@dataclass
class NodeControl:
    drain: bool = False
    stress_override: float | None = None
    stress_baseline_cams: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NodeControl:
        return cls(
            drain=bool(data.get("drain", False)),
            stress_override=data.get("stress_override"),
            stress_baseline_cams=data.get("stress_baseline_cams"),
        )


@dataclass
class CameraAssignment:
    cam_id: str
    name: str
    location: str
    pkg: str  # "Dasar", "Pro", "Bisnis"
    needs_gpu: bool
    target_fps: int
    effective_fps: int
    detectors: list[str]
    vram_margin_gb: float = 0.5
    rtsp_path: str = ""
    owner_node: str | None = None
    shadow_node: str | None = None
    shadow_ready: bool = False
    shadow_started_at: float | None = None
    state: str = "UNASSIGNED"  # "UNASSIGNED", "ACTIVE", "MIGRATING"
    epoch: int = 0
    is_idle: bool = True
    cooldown_until: float = 0.0

    def __post_init__(self) -> None:
        if not self.rtsp_path:
            self.rtsp_path = f"cam-{self.cam_id.lower()}"

    @property
    def cost_weight(self) -> float:
        gpu_factor = 1.5 if self.needs_gpu else 1.0
        return round(self.target_fps * max(1, len(self.detectors)) * gpu_factor, 2)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraAssignment:
        return cls(**data)


@dataclass
class AlertEvent:
    cam_id: str
    node_id: str
    epoch: int
    detector: str
    score: float
    ts: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SchedulerConfig:
    overload_pct: float = 85.0
    safe_target_pct: float = 65.0
    hysteresis_sec: float = 10.0
    cooldown_sec: float = 30.0
    shadow_timeout_sec: float = 15.0
    load_shed_fps_ratio: float = 0.5
    min_shed_fps: int = 5


@dataclass(frozen=True)
class PlaceCamera:
    cam_id: str
    target_node: str
    new_epoch: int
    score: float
    reason: str


@dataclass(frozen=True)
class StartShadow:
    cam_id: str
    source_node: str
    target_node: str
    score: float
    reason: str


@dataclass(frozen=True)
class PromoteShadow:
    cam_id: str
    source_node: str
    target_node: str
    expected_epoch: int
    new_epoch: int
    handoff_ms: float
    reason: str


@dataclass(frozen=True)
class AbortShadow:
    cam_id: str
    reason: str


@dataclass(frozen=True)
class FailoverCamera:
    cam_id: str
    dead_node: str
    target_node: str
    expected_epoch: int
    new_epoch: int
    score: float
    reason: str


@dataclass(frozen=True)
class SetLoadShedding:
    active: bool
    tier: str
    fps_scale: float
    reason: str


SchedulerAction = (
    PlaceCamera
    | StartShadow
    | PromoteShadow
    | AbortShadow
    | FailoverCamera
    | SetLoadShedding
)


@dataclass
class AuditRecord:
    ts: float
    event_type: str
    cam_id: str
    source_node: str
    target_node: str
    epoch: int
    handoff_ms: float
    detail: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
