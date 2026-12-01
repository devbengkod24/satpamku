"""Alat optimasi model CPU (ONNX Runtime) untuk Satpamku.

Mengekspor model detektor YOLO (``yolo26n.pt`` / ``yolo26s.pt``) dan model
Re-ID ringan (``osnet_x0_25_msmt17``) ke format ``.onnx`` di folder ``models/``
agar otomatis dipakai oleh ``PersonTracker`` saat berjalan di CPU.

Contoh penggunaan:
    python src/optimize_cpu.py                                # ekspor yolo26n + yolo26s (jika ada) + osnet_x0_25
    python src/optimize_cpu.py --det-model yolo26s.pt --only-yolo
    python src/optimize_cpu.py --reid-model osnet_x0_25_msmt17 --only-reid
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vad_engine import REPO_ROOT

MODELS_DIR = REPO_ROOT / "models"
os.environ.setdefault("YOLO_CONFIG_DIR", str(MODELS_DIR))


def export_yolo_onnx(det_model: str, imgsz: int = 480, dynamic: bool = True, opset: int = 17) -> Path:
    """Ekspor bobot YOLO .pt ke .onnx (dynamic shape direkomendasikan untuk CCTV 16:9/4:3)."""
    from ultralytics import YOLO

    MODELS_DIR.mkdir(exist_ok=True)
    p = Path(det_model)
    if not p.is_absolute() and p.parent == Path("."):
        p = MODELS_DIR / p.name
    print(f"[Optimize] Memuat YOLO {p.name}...")
    model = YOLO(str(p))
    exported = Path(model.export(format="onnx", imgsz=imgsz, simplify=False, dynamic=dynamic, opset=opset))
    target = MODELS_DIR / exported.name
    if exported.resolve() != target.resolve():
        shutil.move(str(exported), str(target))
    print(f"[Optimize] YOLO ONNX tersimpan: {target}")
    return target


def export_reid_onnx(reid_model: str = "osnet_x0_25_msmt17", dynamic: bool = True) -> Path:
    """Ekspor bobot Re-ID BoxMOT ke .onnx di folder models/ via torch.onnx.export
    (tanpa terkena cek pin versi paket internal BoxMOT) + cek paritas kosinus."""
    import onnxruntime as ort
    import torch
    from boxmot.reid.core.registry import ReIDModelRegistry
    from boxmot.reid.core.runtime import ReID
    from boxmot.reid.exporters.config import resolve_export_weights
    from boxmot.reid.exporters.model_setup import default_export_img_size

    MODELS_DIR.mkdir(exist_ok=True)
    weight_name = reid_model if str(reid_model).endswith(".pt") else f"{reid_model}.pt"
    weights_path = resolve_export_weights(Path(weight_name))

    print(f"[Optimize] Mengekspor Re-ID {weights_path.name} ke ONNX...")
    reid = ReID(weights=weights_path, device="cpu", half=False)
    model = reid.model.model.eval().cpu()
    model_name = ReIDModelRegistry.get_model_name(weights_path)
    img_h, img_w = default_export_img_size(weights_path, model_name)

    torch.manual_seed(0)
    dummy = torch.randn(2 if dynamic else 1, 3, img_h, img_w, dtype=torch.float32)
    target = MODELS_DIR / f"{weights_path.stem}.onnx"

    export_kwargs = dict(
        input_names=["images"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=True,
    )
    if dynamic:
        export_kwargs["dynamic_axes"] = {"images": {0: "batch"}, "output": {0: "batch"}}

    # PyTorch 2.6+ default dynamo=True membutuhkan onnxscript; pakai legacy exporter (dynamo=False)
    # yang hanya membutuhkan `onnx` standar dan sangat stabil untuk OSNet/LMBN/ResNet.
    try:
        torch.onnx.export(model, dummy, str(target), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(target), **export_kwargs)

    # Verifikasi paritas kosinus terhadap PyTorch
    with torch.inference_mode():
        ref = model(dummy).detach().cpu().numpy().astype(np.float32)
    sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    out = sess.run(None, {sess.get_inputs()[0].name: dummy.numpy()})[0].astype(np.float32)
    ref_n = ref / np.maximum(np.linalg.norm(ref, axis=1, keepdims=True), 1e-8)
    out_n = out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-8)
    cos = float(np.mean(np.sum(ref_n * out_n, axis=1)))
    print(f"[Optimize] Re-ID ONNX tersimpan: {target} (cosine parity={cos:.6f})")
    return target


def benchmark_yolo(pt_path: Path, onnx_path: Path, imgsz: int = 480, runs: int = 5) -> None:
    from ultralytics import YOLO

    img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    timings = {}
    for label, path in (("PyTorch (.pt)", pt_path), ("ONNX Runtime (.onnx)", onnx_path)):
        if not path.is_file():
            continue
        m = YOLO(str(path), task="detect")
        m.predict(img, classes=[0], conf=0.15, imgsz=imgsz, device="cpu", verbose=False)
        t0 = time.perf_counter()
        for _ in range(runs):
            m.predict(img, classes=[0], conf=0.15, imgsz=imgsz, device="cpu", verbose=False)
        ms = (time.perf_counter() - t0) / runs * 1000.0
        timings[label] = ms
        print(f"  - {label:22s} ({path.name}, imgsz={imgsz}): {ms:6.1f} ms/frame ({1000.0 / ms:5.1f} fps)")
    if len(timings) == 2:
        pt_ms = timings["PyTorch (.pt)"]
        ox_ms = timings["ONNX Runtime (.onnx)"]
        print(f"  => Speedup ONNX CPU: {pt_ms / max(ox_ms, 1e-6):.2f}x")


def benchmark_reid(reid_model: str, onnx_path: Path, runs: int = 10) -> None:
    from reid_gallery import BoxMOTReIDEmbedder

    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    boxes = np.array([[100, 80, 200, 340], [320, 90, 410, 350]], dtype=np.float32)
    timings = {}
    for label, spec in (("PyTorch", reid_model), ("ONNX Runtime", str(onnx_path))):
        emb = BoxMOTReIDEmbedder(model=spec, device="cpu", precision="fp32")
        if emb.encode_boxes(frame, boxes) is None:
            continue
        t0 = time.perf_counter()
        for _ in range(runs):
            emb.encode_boxes(frame, boxes)
        ms = (time.perf_counter() - t0) / runs * 1000.0
        timings[label] = ms
        print(f"  - Re-ID {label:14s} (2 orang): {ms:6.1f} ms/call ({ms / 2.0:.1f} ms/orang)")
    if len(timings) == 2:
        print(f"  => Speedup Re-ID ONNX CPU: {timings['PyTorch'] / max(timings['ONNX Runtime'], 1e-6):.2f}x")


def main() -> None:
    ap = argparse.ArgumentParser(description="Optimasi model Satpamku untuk CPU (ekspor ONNX Runtime)")
    ap.add_argument("--det-model", default="yolo26n.pt",
                    help="Model YOLO yang diekspor ke ONNX (default: yolo26n.pt; paling cepat di CPU)")
    ap.add_argument("--reid-model", default="osnet_x0_25_msmt17",
                    help="Model Re-ID ringan yang diekspor ke ONNX (default: osnet_x0_25_msmt17)")
    ap.add_argument("--imgsz", type=int, default=480, help="Ukuran referensi ekspor YOLO (default: 480)")
    ap.add_argument("--only-yolo", action="store_true", help="Hanya ekspor YOLO")
    ap.add_argument("--only-reid", action="store_true", help="Hanya ekspor Re-ID")
    ap.add_argument("--no-bench", action="store_true", help="Lewati benchmark setelah ekspor")
    args = ap.parse_args()

    if not args.only_reid:
        targets = [args.det_model]
        # Jika yolo26s.pt juga ada lokal dan bukan target utama, ikut ekspor agar siap pakai
        if args.det_model != "yolo26s.pt" and (MODELS_DIR / "yolo26s.pt").is_file() and not (MODELS_DIR / "yolo26s.onnx").is_file():
            targets.append("yolo26s.pt")
        for dm in targets:
            try:
                ox = export_yolo_onnx(dm, imgsz=args.imgsz, dynamic=True)
                if not args.no_bench:
                    pt = Path(dm) if Path(dm).is_absolute() else (MODELS_DIR / Path(dm).name)
                    benchmark_yolo(pt, ox, imgsz=args.imgsz)
            except Exception as exc:
                print(f"[Optimize] Gagal ekspor YOLO '{dm}': {exc}")

    if not args.only_yolo:
        try:
            ox_reid = export_reid_onnx(args.reid_model, dynamic=True)
            if not args.no_bench:
                benchmark_reid(args.reid_model, ox_reid)
        except Exception as exc:
            print(f"[Optimize] Gagal ekspor Re-ID '{args.reid_model}': {exc}")


if __name__ == "__main__":
    main()
