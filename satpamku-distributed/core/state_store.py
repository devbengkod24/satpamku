from __future__ import annotations

import csv
import datetime
import io
import json
import time
from typing import Any

import redis

from core.models import AlertEvent, AuditRecord, CameraAssignment, NodeControl, NodeMetrics

WIB = datetime.timezone(datetime.timedelta(hours=7))

# Atomic compare-and-swap prevents stale or concurrent promotions from racing on epoch.
_CAS_PROMOTE_LUA = """
local raw = redis.call('GET', KEYS[1])
if not raw then return 0 end
local obj = cjson.decode(raw)
if tonumber(obj.epoch) ~= tonumber(ARGV[1]) then return -1 end
obj.owner_node = ARGV[2]
obj.shadow_node = cjson.null
obj.shadow_ready = false
obj.shadow_started_at = cjson.null
obj.state = 'ACTIVE'
obj.epoch = tonumber(ARGV[3])
obj.cooldown_until = tonumber(ARGV[4])
redis.call('SET', KEYS[1], cjson.encode(obj))
return 1
"""


class RedisStateStore:
    """Deep data-contract module encapsulating all Redis keys, TTLs, CAS epoch, and streams."""

    def __init__(self, redis_url: str = "redis://localhost:6379/0", hb_ttl_sec: int = 10) -> None:
        self.client = redis.Redis.from_url(redis_url, decode_responses=True)
        self.raw_client = redis.Redis.from_url(redis_url, decode_responses=False)
        self.hb_ttl_sec = hb_ttl_sec
        self._cas_promote = self.client.register_script(_CAS_PROMOTE_LUA)

    def save_camera_snapshot(self, cam_id: str, jpeg_bytes: bytes, ttl_sec: int = 6) -> None:
        self.raw_client.set(f"cam:frame:{cam_id}", jpeg_bytes, ex=ttl_sec)

    def get_camera_snapshot(self, cam_id: str) -> bytes | None:
        return self.raw_client.get(f"cam:frame:{cam_id}")

    def ping(self) -> bool:
        return bool(self.client.ping())

    def publish_heartbeat(self, metrics: NodeMetrics) -> None:
        metrics.updated_at = time.time()
        self.client.set(
            f"node:hb:{metrics.node_id}",
            json.dumps(metrics.to_dict()),
            ex=self.hb_ttl_sec,
        )

    def list_healthy_nodes(self) -> dict[str, NodeMetrics]:
        result: dict[str, NodeMetrics] = {}
        for key in self.client.scan_iter("node:hb:*"):
            raw = self.client.get(key)
            if raw:
                node = NodeMetrics.from_dict(json.loads(raw))
                result[node.node_id] = node
        return result

    def get_node_control(self, node_id: str) -> NodeControl:
        raw = self.client.get(f"node:ctrl:{node_id}")
        if not raw:
            return NodeControl()
        return NodeControl.from_dict(json.loads(raw))

    def list_node_controls(self) -> dict[str, NodeControl]:
        result: dict[str, NodeControl] = {}
        for key in self.client.scan_iter("node:ctrl:*"):
            node_id = key.split("node:ctrl:", 1)[1]
            raw = self.client.get(key)
            if raw:
                result[node_id] = NodeControl.from_dict(json.loads(raw))
        return result

    def set_node_control(
        self,
        node_id: str,
        *,
        drain: bool | None = None,
        stress_override: float | None = None,
        stress_baseline_cams: int | None = None,
        clear_stress: bool = False,
    ) -> NodeControl:
        ctrl = self.get_node_control(node_id)
        if drain is not None:
            ctrl.drain = drain
        if clear_stress:
            ctrl.stress_override = None
            ctrl.stress_baseline_cams = None
        elif stress_override is not None:
            ctrl.stress_override = stress_override
            ctrl.stress_baseline_cams = stress_baseline_cams
        self.client.set(f"node:ctrl:{node_id}", json.dumps(ctrl.to_dict()))
        return ctrl

    def reset_all_controls(self) -> None:
        for key in self.client.scan_iter("node:ctrl:*"):
            self.client.delete(key)

    def save_camera(self, cam: CameraAssignment) -> None:
        self.client.set(f"cam:desired:{cam.cam_id}", json.dumps(cam.to_dict()))

    def get_camera(self, cam_id: str) -> CameraAssignment | None:
        raw = self.client.get(f"cam:desired:{cam_id}")
        return CameraAssignment.from_dict(json.loads(raw)) if raw else None

    def delete_camera(self, cam_id: str) -> bool:
        return bool(self.client.delete(f"cam:desired:{cam_id}"))

    def list_cameras(self) -> list[CameraAssignment]:
        cams: list[CameraAssignment] = []
        for key in self.client.scan_iter("cam:desired:*"):
            raw = self.client.get(key)
            if raw:
                cams.append(CameraAssignment.from_dict(json.loads(raw)))
        cams.sort(key=lambda c: c.cam_id)
        return cams

    def commit_placement(self, cam_id: str, target_node: str, new_epoch: int) -> bool:
        cam = self.get_camera(cam_id)
        if not cam:
            return False
        cam.owner_node = target_node
        cam.shadow_node = None
        cam.shadow_ready = False
        cam.shadow_started_at = None
        cam.state = "ACTIVE"
        cam.epoch = new_epoch
        self.save_camera(cam)
        return True

    def start_shadow(self, cam_id: str, target_node: str, now: float) -> bool:
        cam = self.get_camera(cam_id)
        if not cam or cam.state == "MIGRATING":
            return False
        cam.shadow_node = target_node
        cam.shadow_ready = False
        cam.shadow_started_at = now
        cam.state = "MIGRATING"
        self.save_camera(cam)
        return True

    def mark_shadow_ready(self, cam_id: str, node_id: str) -> bool:
        cam = self.get_camera(cam_id)
        if not cam or cam.state != "MIGRATING" or cam.shadow_node != node_id:
            return False
        if not cam.shadow_ready:
            cam.shadow_ready = True
            self.save_camera(cam)
        return True

    def abort_shadow(self, cam_id: str) -> bool:
        cam = self.get_camera(cam_id)
        if not cam:
            return False
        cam.shadow_node = None
        cam.shadow_ready = False
        cam.shadow_started_at = None
        cam.state = "ACTIVE" if cam.owner_node else "UNASSIGNED"
        self.save_camera(cam)
        return True

    def promote_or_failover_atomic(
        self,
        cam_id: str,
        target_node: str,
        expected_epoch: int,
        new_epoch: int,
        cooldown_until: float,
    ) -> bool:
        res = self._cas_promote(
            keys=[f"cam:desired:{cam_id}"],
            args=[expected_epoch, target_node, new_epoch, cooldown_until],
        )
        return int(res) == 1

    def set_cluster_flag(self, name: str, payload: dict[str, Any]) -> None:
        self.client.set(f"cluster:flag:{name}", json.dumps(payload))

    def get_cluster_flag(self, name: str) -> dict[str, Any]:
        raw = self.client.get(f"cluster:flag:{name}")
        return json.loads(raw) if raw else {}

    def apply_fps_scale(self, tier: str, fps_scale: float, min_fps: int = 5) -> None:
        for cam in self.list_cameras():
            if tier == "GPU" and not cam.needs_gpu:
                continue
            new_fps = max(min_fps, int(round(cam.target_fps * fps_scale)))
            if cam.effective_fps != new_fps:
                cam.effective_fps = new_fps
                self.save_camera(cam)

    def ingest_alert(self, alert: AlertEvent, dedup_ttl_sec: int = 5) -> tuple[str, str]:
        cam = self.get_camera(alert.cam_id)
        if not cam:
            return "REJECTED_UNKNOWN_CAM", f"Camera {alert.cam_id} not found"

        if alert.epoch < cam.epoch:
            detail = f"Stale epoch {alert.epoch} < active {cam.epoch} from {alert.node_id}"
            self.append_audit(
                AuditRecord(
                    ts=alert.ts,
                    event_type="REJECTED_STALE_EPOCH",
                    cam_id=alert.cam_id,
                    source_node=alert.node_id,
                    target_node=cam.owner_node or "",
                    epoch=alert.epoch,
                    handoff_ms=0.0,
                    detail=detail,
                )
            )
            return "REJECTED_STALE_EPOCH", detail

        dedup_key = f"dedup:{alert.cam_id}:{alert.detector}"
        acquired = self.client.set(dedup_key, str(alert.epoch), nx=True, ex=dedup_ttl_sec)
        if not acquired:
            detail = f"Duplicate {alert.detector} on {alert.cam_id} dropped within {dedup_ttl_sec}s window"
            self.append_audit(
                AuditRecord(
                    ts=alert.ts,
                    event_type="DROPPED_DEDUP_5S",
                    cam_id=alert.cam_id,
                    source_node=alert.node_id,
                    target_node=cam.owner_node or "",
                    epoch=alert.epoch,
                    handoff_ms=0.0,
                    detail=detail,
                )
            )
            return "DROPPED_DEDUP_5S", detail

        self.client.xadd(
            "stream:alerts",
            {k: str(v) for k, v in alert.to_dict().items()},
            maxlen=500,
            approximate=True,
        )
        detail = f"{alert.detector} (score={alert.score:.2f}) accepted at epoch={alert.epoch}"
        self.append_audit(
            AuditRecord(
                ts=alert.ts,
                event_type="ALERT_ACCEPTED",
                cam_id=alert.cam_id,
                source_node=alert.node_id,
                target_node=cam.owner_node or "",
                epoch=alert.epoch,
                handoff_ms=0.0,
                detail=detail,
            )
        )
        return "ACCEPTED", detail

    def list_recent_alerts(self, count: int = 30) -> list[dict[str, Any]]:
        entries = self.client.xrevrange("stream:alerts", count=count)
        return [{"stream_id": sid, **fields} for sid, fields in entries]

    def append_audit(self, record: AuditRecord) -> None:
        self.client.lpush("audit:migrations", json.dumps(record.to_dict()))
        self.client.ltrim("audit:migrations", 0, 499)

    def list_audit(self, limit: int = 100) -> list[dict[str, Any]]:
        raw_items = self.client.lrange("audit:migrations", 0, limit - 1)
        return [json.loads(item) for item in raw_items]

    @staticmethod
    def _fmt_wib(ts: Any) -> str:
        if not ts:
            return "-"
        try:
            return datetime.datetime.fromtimestamp(float(ts), tz=WIB).strftime("%Y-%m-%d %H:%M:%S WIB")
        except Exception:
            return str(ts)

    def export_audit_csv(self) -> str:
        buf = io.StringIO()
        # Write UTF-8 BOM so Microsoft Excel detects encoding cleanly.
        buf.write("\ufeff")
        writer = csv.writer(buf)
        writer.writerow(
            [
                "Waktu (WIB)",
                "Jenis Aksi",
                "Kamera",
                "Server Asal",
                "Server Tujuan",
                "Versi Kunci (Epoch)",
                "Durasi Handoff (ms)",
                "Keterangan",
            ]
        )
        for item in reversed(self.list_audit(limit=500)):
            writer.writerow(
                [
                    self._fmt_wib(item.get("ts")),
                    item.get("event_type", ""),
                    item.get("cam_id", ""),
                    item.get("source_node", "") or "-",
                    item.get("target_node", "") or "-",
                    item.get("epoch", 0),
                    item.get("handoff_ms", 0.0) or "-",
                    item.get("detail", ""),
                ]
            )
        return buf.getvalue()

    def export_audit_xlsx(self) -> bytes:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter

        wb = Workbook()
        thin_border = Border(
            left=Side(style="thin", color="D5DAE0"),
            right=Side(style="thin", color="D5DAE0"),
            top=Side(style="thin", color="D5DAE0"),
            bottom=Side(style="thin", color="D5DAE0"),
        )
        header_fill = PatternFill(start_color="114D91", end_color="114D91", fill_type="solid")
        header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        title_font = Font(name="Calibri", size=14, bold=True, color="003366")
        sub_font = Font(name="Calibri", size=10, italic=True, color="555E68")
        body_font = Font(name="Calibri", size=10, color="1F2937")
        bold_font = Font(name="Calibri", size=10, bold=True, color="1F2937")

        items = list(reversed(self.list_audit(limit=500)))
        nodes = self.list_healthy_nodes()
        cameras = self.list_cameras()

        # Sheet 1: Executive summary of experiment metrics.
        ws_sum = wb.active
        ws_sum.title = "Ringkasan Eksperimen"
        ws_sum["A1"] = "Laporan Audit Eksperimen Distributed Computing Satpamku"
        ws_sum["A1"].font = title_font
        ws_sum["A2"] = f"Diekspor pada: {self._fmt_wib(time.time())}"
        ws_sum["A2"].font = sub_font

        migrations = [i for i in items if i.get("event_type") == "MIGRATE_PROMOTED"]
        handoffs = [float(i["handoff_ms"]) for i in migrations if i.get("handoff_ms")]
        avg_handoff = round(sum(handoffs) / len(handoffs), 1) if handoffs else 0.0
        failovers = [i for i in items if i.get("event_type") == "FAILOVER"]
        zombies = [i for i in items if i.get("event_type") == "REJECTED_STALE_EPOCH"]
        dedups = [i for i in items if i.get("event_type") == "DROPPED_DEDUP_5S"]
        sheds = [i for i in items if i.get("event_type") == "LOAD_SHEDDING_ON"]

        sum_headers = ["Metrik Eksperimen", "Nilai", "Penjelasan Singkat"]
        for col_idx, text in enumerate(sum_headers, start=1):
            cell = ws_sum.cell(row=4, column=col_idx, value=text)
            cell.fill = header_fill
            cell.font = header_font
            cell.border = thin_border
            cell.alignment = Alignment(vertical="center")
        ws_sum.row_dimensions[4].height = 24

        summary_rows = [
            ("Total Server Worker Aktif", len(nodes), "Jumlah container worker yang aktif mengirim heartbeat."),
            ("Total Kamera Terdaftar", len(cameras), "Jumlah kamera CCTV dalam Desired State Table."),
            ("Total Kejadian Audit", len(items), "Seluruh aktivitas penempatan, migrasi, failover, dan alert."),
            ("Migrasi Sukses (SHADOW -> ACTIVE)", len(migrations), "Perpindahan kamera otomatis saat overload/drain tanpa blind spot."),
            ("Rata-rata Durasi Handoff (ms)", avg_handoff if handoffs else "-", "Waktu rata-rata warmup SHADOW hingga promosi atomik Epoch++."),
            ("Auto-Failover Sukses", len(failovers), "Kamera yang diselamatkan otomatis saat server worker mati (TTL habis)."),
            ("Zombie Alert Ditolak (Anti-Zombie)", len(zombies), "Alarm dengan Epoch lama yang ditolak Backend (REJECTED_STALE_EPOCH)."),
            ("Alert Ganda Dibuang (Dedup 5 dtk)", len(dedups), "Alarm kembar dalam jendela 5 detik yang dibuang (DROPPED_DEDUP_5S)."),
            ("Aktivasi Load Shedding", len(sheds), "Penurunan FPS 50% saat seluruh GPU klaster melebihi 85%."),
        ]
        for r_idx, (metric, val, desc) in enumerate(summary_rows, start=5):
            c1 = ws_sum.cell(row=r_idx, column=1, value=metric)
            c2 = ws_sum.cell(row=r_idx, column=2, value=val)
            c3 = ws_sum.cell(row=r_idx, column=3, value=desc)
            c1.font = bold_font
            c2.font = body_font
            c3.font = body_font
            c2.alignment = Alignment(horizontal="center")
            for c in (c1, c2, c3):
                c.border = thin_border
            ws_sum.row_dimensions[r_idx].height = 20

        ws_sum.column_dimensions["A"].width = 36
        ws_sum.column_dimensions["B"].width = 16
        ws_sum.column_dimensions["C"].width = 66

        # Sheet 2: Detailed chronological audit log with readable WIB timestamps and event shading.
        ws_log = wb.create_sheet(title="Log Audit Lengkap")
        headers = [
            "No",
            "Waktu (WIB)",
            "Jenis Aksi",
            "Kamera",
            "Server Asal",
            "Server Tujuan",
            "Versi Kunci (Epoch)",
            "Handoff (ms)",
            "Keterangan Lengkap",
        ]
        for col_idx, text in enumerate(headers, start=1):
            cell = ws_log.cell(row=1, column=col_idx, value=text)
            cell.fill = header_fill
            cell.font = header_font
            cell.border = thin_border
            cell.alignment = Alignment(horizontal="center" if col_idx in (1, 4, 7, 8) else "left", vertical="center")
        ws_log.row_dimensions[1].height = 24
        ws_log.freeze_panes = "A2"

        fill_map = {
            "MIGRATE_PROMOTED": PatternFill(start_color="E8F5E9", end_color="E8F5E9", fill_type="solid"),
            "PLACE": PatternFill(start_color="EEF4FC", end_color="EEF4FC", fill_type="solid"),
            "SHADOW_START": PatternFill(start_color="FEF9E7", end_color="FEF9E7", fill_type="solid"),
            "LOAD_SHEDDING_ON": PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid"),
            "FAILOVER": PatternFill(start_color="FDEDEC", end_color="FDEDEC", fill_type="solid"),
            "REJECTED_STALE_EPOCH": PatternFill(start_color="FDEDEC", end_color="FDEDEC", fill_type="solid"),
            "DROPPED_DEDUP_5S": PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid"),
        }

        for idx, item in enumerate(items, start=1):
            ev = item.get("event_type", "")
            row_vals = [
                idx,
                self._fmt_wib(item.get("ts")),
                ev,
                item.get("cam_id", ""),
                item.get("source_node", "") or "-",
                item.get("target_node", "") or "-",
                item.get("epoch", 0),
                item.get("handoff_ms", 0.0) if item.get("handoff_ms") else "-",
                item.get("detail", ""),
            ]
            row_fill = fill_map.get(ev)
            for col_idx, val in enumerate(row_vals, start=1):
                cell = ws_log.cell(row=idx + 1, column=col_idx, value=val)
                cell.font = bold_font if col_idx == 3 else body_font
                cell.border = thin_border
                if row_fill:
                    cell.fill = row_fill
                if col_idx in (1, 4, 7, 8):
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                else:
                    cell.alignment = Alignment(horizontal="left", vertical="center")
            ws_log.row_dimensions[idx + 1].height = 20

        ws_log.auto_filter.ref = f"A1:I{max(1, len(items) + 1)}"
        col_widths = [6, 24, 24, 10, 18, 18, 18, 14, 62]
        for col_idx, width in enumerate(col_widths, start=1):
            ws_log.column_dimensions[get_column_letter(col_idx)].width = width

        out = io.BytesIO()
        wb.save(out)
        return out.getvalue()

    def seed_demo_cameras(self, force: bool = False) -> list[CameraAssignment]:
        if not force and self.list_cameras():
            return self.list_cameras()
        if force:
            for key in self.client.scan_iter("cam:desired:*"):
                self.client.delete(key)
            self.client.delete("audit:migrations")
            self.client.delete("stream:alerts")
            self.reset_all_controls()
            self.set_cluster_flag("load_shedding", {"active": False, "reason": "reset"})

        # Initial cameras match satpamku-admin-mockup.html so worker-gpu-3 stays free as migration target.
        defaults = [
            CameraAssignment(
                cam_id="C-101",
                name="Kasir",
                location="Lantai 1",
                pkg="Pro",
                needs_gpu=True,
                target_fps=15,
                effective_fps=15,
                detectors=["VadCLIP", "Running", "Loitering"],
                owner_node="worker-gpu-1",
                state="ACTIVE",
                epoch=1,
                is_idle=True,
            ),
            CameraAssignment(
                cam_id="C-201",
                name="Gerbang Utama",
                location="Pos 1",
                pkg="Bisnis",
                needs_gpu=True,
                target_fps=20,
                effective_fps=20,
                detectors=["VadCLIP", "Zona Pagar", "Running", "Loitering", "Crowded"],
                owner_node="worker-gpu-2",
                state="ACTIVE",
                epoch=1,
                is_idle=False,
            ),
            CameraAssignment(
                cam_id="C-202",
                name="Dok Bongkar 1",
                location="Gudang A",
                pkg="Bisnis",
                needs_gpu=True,
                target_fps=20,
                effective_fps=20,
                detectors=["VadCLIP", "Running", "Loitering", "Crowded"],
                owner_node="worker-gpu-2",
                state="ACTIVE",
                epoch=1,
                is_idle=True,
            ),
            CameraAssignment(
                cam_id="C-301",
                name="Halaman Depan",
                location="Rumah",
                pkg="Dasar",
                needs_gpu=False,
                target_fps=10,
                effective_fps=10,
                detectors=["Zona Pagar", "Running", "Loitering"],
                vram_margin_gb=0.0,
                owner_node="worker-cpu-1",
                state="ACTIVE",
                epoch=1,
                is_idle=True,
            ),
        ]
        for cam in defaults:
            self.save_camera(cam)
        return defaults
