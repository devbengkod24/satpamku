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
    """Pastikan GPU aktif jika tersedia, atau fallback ke CPU jika tidak ada GPU."""
    if gpu_id is not None and gpu_id != _selected:
        select_gpu(gpu_id)
    elif _selected is None:
        select_gpu(0)

    import torch

    if not torch.cuda.is_available():
        cpu_count = os.cpu_count() or 4
        # Pada CPU hybrid modern (mis. Intel Core Ultra P+E+LPE), memakai semua
        # core logis sering justru memperlambat PyTorch karena menunggu LPE-core.
        default_threads = min(10, max(4, cpu_count // 2 + 1))
        env_threads = os.environ.get("SATPAM_CPU_THREADS")
        n_threads = int(env_threads) if env_threads and env_threads.isdigit() else default_threads
        torch.set_num_threads(max(1, n_threads))
        print(
            f"[Perangkat] GPU NVIDIA tidak terdeteksi. Berjalan otomatis dalam mode CPU "
            f"({torch.get_num_threads()}/{cpu_count} thread)."
        )
        return torch.device("cpu")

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
