from __future__ import annotations

import subprocess
import sys
import time
from typing import Any

import requests

API = "http://localhost:8000"


def get_state() -> dict[str, Any]:
    r = requests.get(f"{API}/cluster/state", timeout=5)
    r.raise_for_status()
    return r.json()


def wait_until(predicate, timeout_s: float = 25.0, interval_s: float = 1.0, label: str = "") -> Any:
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(interval_s)
    raise AssertionError(f"Timed out waiting for: {label} (last={last})")


def main() -> None:
    print("0) Wait for API and 4 healthy workers...")
    wait_until(lambda: len(get_state()["nodes"]) == 4, timeout_s=30, label="4 healthy nodes")
    requests.post(f"{API}/demo/reset", timeout=5).raise_for_status()
    time.sleep(2.5)

    # A1: Balanced placement + Capability filter
    print("1) Verify A1: Balanced Placement & Capability Matching...")
    r_gpu = requests.post(
        f"{API}/cameras",
        json={"cam_id": "C-405", "name": "Gudang Timur", "location": "Gudang B", "pkg": "Pro", "target_fps": 15},
        timeout=5,
    )
    r_gpu.raise_for_status()
    r_cpu = requests.post(
        f"{API}/cameras",
        json={"cam_id": "C-406", "name": "Teras Belakang", "location": "Rumah", "pkg": "Dasar", "target_fps": 10},
        timeout=5,
    )
    r_cpu.raise_for_status()

    def _a1_done():
        cams = {c["cam_id"]: c for c in get_state()["cameras"]}
        c405 = cams.get("C-405")
        c406 = cams.get("C-406")
        if c405 and c406 and c405["owner_node"] and c406["owner_node"]:
            return c405, c406
        return None

    c405, c406 = wait_until(_a1_done, timeout_s=12, label="A1 placement")
    assert c405["owner_node"] != "worker-cpu-1", f"GPU camera placed on CPU: {c405}"
    assert c405["owner_node"] == "worker-gpu-3", f"Expected freest GPU node worker-gpu-3, got {c405['owner_node']}"
    assert c406["owner_node"] == "worker-cpu-1", f"Expected Dasar camera on worker-cpu-1, got {c406['owner_node']}"
    print(f"   PASS A1: C-405(Pro) -> {c405['owner_node']}, C-406(Dasar) -> {c406['owner_node']}")

    # Clean temporary test cameras before Skenario 2 so worker-gpu-3 is clean.
    requests.delete(f"{API}/cameras/C-405", timeout=5).raise_for_status()
    requests.delete(f"{API}/cameras/C-406", timeout=5).raise_for_status()
    time.sleep(2.0)

    # A2: Overload hysteresis -> SHADOW warmup -> Atomic Epoch++ -> ACTIVE
    print("2) Verify A2: Auto-Rebalancing C-202 (worker-gpu-2 -> worker-gpu-3)...")
    requests.post(f"{API}/nodes/worker-gpu-2/stress", json={"util_pct": 92.0}, timeout=5).raise_for_status()

    def _a2_done():
        cams = {c["cam_id"]: c for c in get_state()["cameras"]}
        c202 = cams.get("C-202")
        if c202 and c202["owner_node"] == "worker-gpu-3" and c202["state"] == "ACTIVE" and c202["epoch"] >= 2:
            return c202
        return None

    c202 = wait_until(_a2_done, timeout_s=28, label="A2 migration C-202 -> worker-gpu-3")
    st_now = get_state()
    migrated_log = next(
        (a for a in st_now["audit"] if a["event_type"] == "MIGRATE_PROMOTED" and a["cam_id"] == "C-202"),
        None,
    )
    assert migrated_log is not None, "Missing MIGRATE_PROMOTED audit entry"
    print(
        f"   PASS A2: C-202 -> {c202['owner_node']} (epoch={c202['epoch']}, handoff={migrated_log['handoff_ms']}ms)"
    )

    # A3: Anti-Zombie stale epoch + Dedup 5s window
    print("3) Verify A3: Anti-Zombie Fencing Epoch & Dedup Window 5s...")
    z = requests.post(f"{API}/demo/test-zombie/C-202", timeout=5).json()
    assert z["status"] == "REJECTED_STALE_EPOCH", f"Unexpected zombie result: {z}"
    d = requests.post(f"{API}/demo/test-duplicate/C-202", timeout=5).json()
    assert d["first"]["status"] == "ACCEPTED" and d["second"]["status"] == "DROPPED_DEDUP_5S", f"Unexpected dedup: {d}"
    print(f"   PASS A3: Zombie={z['status']} (sent={z['sent_epoch']}<active={z['active_epoch']}), Dedup=#1 {d['first']['status']} / #2 {d['second']['status']}")

    # Reset stress before Skenario 3 (anti-tabrakan skenario).
    requests.post(f"{API}/nodes/reset-stress", timeout=5).raise_for_status()
    time.sleep(2.5)

    # A4a: Mode Drain on worker-gpu-3 (evacuates C-202 gracefully)
    print("4) Verify A4a: Mode Drain on worker-gpu-3...")
    requests.post(f"{API}/nodes/worker-gpu-3/drain", json={"drain": True}, timeout=5).raise_for_status()

    def _drain_done():
        cams = {c["cam_id"]: c for c in get_state()["cameras"]}
        c = cams.get("C-202")
        if c and c["owner_node"] != "worker-gpu-3" and c["state"] == "ACTIVE":
            return c
        return None

    c202_drained = wait_until(_drain_done, timeout_s=15, label="A4a drain worker-gpu-3")
    requests.post(f"{API}/nodes/worker-gpu-3/drain", json={"drain": False}, timeout=5).raise_for_status()
    print(f"   PASS A4a: Drained C-202 -> {c202_drained['owner_node']} (epoch={c202_drained['epoch']})")

    # A4b: Auto-Failover via docker stop worker-gpu-1
    print("5) Verify A4b: Auto-Failover (docker stop worker-gpu-1)...")
    subprocess.run(["docker", "stop", "worker-gpu-1"], check=True, stdout=subprocess.DEVNULL)
    t_stop = time.time()
    try:
        def _failover_done():
            cams = {c["cam_id"]: c for c in get_state()["cameras"]}
            c101 = cams.get("C-101")
            if c101 and c101["owner_node"] and c101["owner_node"] != "worker-gpu-1":
                return c101
            return None

        c101 = wait_until(_failover_done, timeout_s=20, label="A4b failover C-101")
        failover_sec = round(time.time() - t_stop, 1)
        print(f"   PASS A4b: C-101 failed over to {c101['owner_node']} (epoch={c101['epoch']}) in {failover_sec}s")
    finally:
        subprocess.run(["docker", "start", "worker-gpu-1"], check=True, stdout=subprocess.DEVNULL)
    wait_until(lambda: len(get_state()["nodes"]) == 4, timeout_s=20, label="worker-gpu-1 recovery")

    # A5: Load Shedding when all GPU nodes > 85%
    print("6) Verify A5: Load Shedding (all GPU nodes 90%)...")
    for nid in ("worker-gpu-1", "worker-gpu-2", "worker-gpu-3"):
        requests.post(f"{API}/nodes/{nid}/stress", json={"util_pct": 90.0}, timeout=5).raise_for_status()

    wait_until(lambda: get_state()["load_shedding"].get("active") is True, timeout_s=10, label="A5 load shedding on")
    cams_shed = {c["cam_id"]: c for c in get_state()["cameras"]}
    assert cams_shed["C-202"]["effective_fps"] < cams_shed["C-202"]["target_fps"], "Expected FPS reduction under load shedding"
    print(f"   PASS A5: Load Shedding ON, C-202 FPS scaled {cams_shed['C-202']['target_fps']} -> {cams_shed['C-202']['effective_fps']}")

    # CSV export check + clean reset ready for demo.
    csv_resp = requests.get(f"{API}/audit/csv", timeout=5)
    csv_resp.raise_for_status()
    lines = [ln for ln in csv_resp.text.splitlines() if ln.strip()]
    assert len(lines) >= 6, f"Expected audit CSV rows, got {len(lines)}"
    print(f"7) PASS CSV Export: {len(lines) - 1} audit rows exported.")

    requests.post(f"{API}/demo/reset", timeout=5).raise_for_status()
    print("ALL E2E CHECKS PASSED.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"E2E FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
