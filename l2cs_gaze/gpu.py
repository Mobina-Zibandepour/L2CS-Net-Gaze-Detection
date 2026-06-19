from __future__ import annotations

import multiprocessing as mp

import torch


def optimize_gpu(memory_fraction: float = 0.9) -> None:
    if not torch.cuda.is_available():
        print("CUDA not available.")
        return
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(memory_fraction)
    print(f"GPU cache cleared, memory fraction={memory_fraction}")


def optimize_gpu_advanced() -> bool:
    if not torch.cuda.is_available():
        print("CUDA not available.")
        return False

    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(0.95)

    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.enabled = True
    torch.set_num_threads(min(8, mp.cpu_count()))
    print("Advanced GPU optimizations applied.")
    return True


def quick_gpu_boost() -> None:
    optimize_gpu_advanced()
