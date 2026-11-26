"""Aktivasi GPU 0 untuk Satpamku.

Cara pakai di setiap skrip (PALING ATAS, sebelum import torch/model):

    import gpu_setup
    gpu_setup.select_gpu(gpu_setup.gpu_from_argv())   # default GPU 0
    ...
    device = gpu_setup.activate_gpu()                 # -> torch.device("cuda:0")

Kenapa harus paling atas: CUDA membaca CUDA_VISIBLE_DEVICES saat pertama kali
diinisialisasi, dan `clip/clip.py` sudah memanggil torch.cuda.is_available()
begitu di-import.

Setelah dibatasi, GPU yang dipilih selalu terlihat sebagai `cuda:0` di dalam
proses. Ini juga penting karena VadCLIP (utils/layers.py -> DistanceAdj)
memakai `.to('cuda')` secara hardcode, jadi model ini WAJIB jalan di GPU.
"""

import os
import sys

_selected = None


def gpu_from_argv(default: int = 0) -> int:
    """Ambil nilai --gpu dari command line tanpa mengganggu argparse skrip."""
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == "--gpu" and i + 1 < len(argv):
            return int(argv[i + 1])
        if a.startswith("--gpu="):
            return int(a.split("=", 1)[1])
    return int(os.environ.get("SATPAM_GPU", default))


def select_gpu(gpu_id: int = 0):
    """Batasi proses hanya melihat satu GPU. Panggil sebelum CUDA dipakai."""
    global _selected
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"   # index sama dengan nvidia-smi
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    _selected = gpu_id


def activate_gpu(gpu_id: int = None):
    """Pastikan GPU aktif dan kembalikan torch.device untuknya."""
    if gpu_id is not None and gpu_id != _selected:
        select_gpu(gpu_id)
    elif _selected is None:
        select_gpu(0)

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            f"GPU {_selected} tidak terdeteksi oleh PyTorch. Pastikan driver NVIDIA "
            "terpasang dan PyTorch versi CUDA (bukan CPU) yang ter-install."
        )

    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True

    props = torch.cuda.get_device_properties(0)
    print(
        f"[GPU] Aktif: GPU {_selected} -> {props.name} "
        f"({props.total_memory / 1024**3:.1f} GB), CUDA {torch.version.cuda}, "
        f"PyTorch {torch.__version__}"
    )
    return torch.device("cuda:0")


if __name__ == "__main__":
    select_gpu(gpu_from_argv())
    activate_gpu()
