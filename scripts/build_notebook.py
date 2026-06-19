"""Generate the cleaned L2CS_Net.ipynb notebook."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "source": source.splitlines(keepends=True),
        "outputs": [],
        "execution_count": None,
    }


cells = [
    md(
        """# L2CS-Net Video Gaze Detection

Estimate gaze direction from video using [L2CS-Net](https://github.com/edavalosanaya/L2CS-Net) with the **Gaze360** pretrained model.

**Workflow**
1. Install dependencies and L2CS-Net
2. Set paths to your video and model weights
3. Run one of the sections below: video output, pitch/yaw plots, or FLOPS benchmark

> Requires a **CUDA GPU** (Google Colab GPU runtime or local NVIDIA GPU).
"""
    ),
    md("## 1. Setup (run once)"),
    code(
        """# Optional: Google Colab only
# from google.colab import drive
# drive.mount('/content/drive')

# Install L2CS-Net (uncomment on first run)
# !pip install torch torchvision opencv-python-headless matplotlib scikit-image gdown tqdm thop
# !pip install git+https://github.com/edavalosanaya/L2CS-Net.git
"""
    ),
    code(
        """from pathlib import Path
import sys

# Add project root to path (works in repo root or notebooks/ subfolder)
PROJECT_ROOT = Path('.').resolve()
if not (PROJECT_ROOT / 'l2cs_gaze').exists() and (PROJECT_ROOT.parent / 'l2cs_gaze').exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from l2cs_gaze import GazeConfig, load_pipeline, optimize_gpu

# --- Edit these paths ---
config = GazeConfig(
    project_root=PROJECT_ROOT,
    video_path=PROJECT_ROOT / 'data' / 'sample_video.mp4',
    model_path=PROJECT_ROOT / 'data' / 'models' / 'L2CSNet_gaze360.pkl',
    output_video_path=PROJECT_ROOT / 'outputs' / 'gaze_detection_output.mp4',
    gaze_data_path=PROJECT_ROOT / 'outputs' / 'gaze_data.csv',
    # Colab example:
    # video_path=Path('/content/drive/MyDrive/L2CS-NET/your_video.mp4'),
    # model_path=Path('/content/drive/MyDrive/L2CSNet/Gaze360/L2CSNet_gaze360.pkl'),
    # drive_output_path=Path('/content/drive/MyDrive/gaze_detection_output.mp4'),
)

optimize_gpu()
pipeline = load_pipeline(config)
print('Ready.')
"""
    ),
    md("## 2. Quick preview"),
    code(
        """from l2cs_gaze import quick_preview

quick_preview(pipeline, config.video_path, start_second=0, duration_seconds=5)
"""
    ),
    md("## 3. Process video (annotated output)"),
    code(
        """from l2cs_gaze import process_and_preview

process_and_preview(
    pipeline,
    config,
    fps_limit=15,
    skip_frames=2,
    preview_after=True,
)
"""
    ),
    md("## 4. Pitch / yaw analysis (no output video)"),
    code(
        """from l2cs_gaze import analyze_full_video, quick_gaze_analysis

# Full video — saves CSV to outputs/gaze_data.csv
success, collector = analyze_full_video(pipeline, config, skip_frames=1)

# Or a short clip only:
# collector = quick_gaze_analysis(pipeline, config, start_second=5, duration_seconds=10)
"""
    ),
    md("## 5. FLOPS benchmark (optional)"),
    code(
        """from l2cs_gaze import FLOPSCounter, benchmark_model, process_video_with_flops

counter = FLOPSCounter()
theoretical_flops, _ = counter.compute_model_flops(pipeline.model)

# Synthetic benchmark
benchmark_model(pipeline, counter, theoretical_flops, num_frames=30)

# Or measure during video processing:
# process_video_with_flops(pipeline, config, counter, theoretical_flops, skip_frames=2)
"""
    ),
    md("## 6. GPU boost (optional)"),
    code(
        """from l2cs_gaze import quick_gpu_boost

quick_gpu_boost()
"""
    ),
    md("## Utilities"),
    code(
        """from l2cs_gaze import find_videos, preview_video, create_html_player, download_video

find_videos()
# preview_video(config.output_video_path)
# create_html_player(config.output_video_path)
# download_video(config)  # Colab only
"""
    ),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "cells": cells,
}

out_path = ROOT / "L2CS_Net.ipynb"
out_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Wrote {out_path} ({len(cells)} cells)")
