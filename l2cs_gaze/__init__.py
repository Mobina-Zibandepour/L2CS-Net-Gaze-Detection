"""L2CS-Net gaze detection utilities."""

from .analysis import GazeDataCollector, analyze_full_video, quick_gaze_analysis
from .config import GazeConfig
from .gpu import optimize_gpu, quick_gpu_boost
from .pipeline import (
    download_video,
    load_pipeline,
    preview_video,
    process_and_preview,
    process_video,
    quick_preview,
)
from .preview import create_html_player, find_videos

__all__ = [
    "GazeConfig",
    "GazeDataCollector",
    "analyze_full_video",
    "create_html_player",
    "download_video",
    "find_videos",
    "load_pipeline",
    "optimize_gpu",
    "preview_video",
    "process_and_preview",
    "process_video",
    "quick_gaze_analysis",
    "quick_gpu_boost",
    "quick_preview",
    "FLOPSCounter",
    "benchmark_model",
    "process_video_with_flops",
]


def __getattr__(name: str):
    if name in {"FLOPSCounter", "benchmark_model", "process_video_with_flops"}:
        from . import flops as _flops
        return getattr(_flops, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
