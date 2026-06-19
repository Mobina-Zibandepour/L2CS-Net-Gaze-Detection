from __future__ import annotations

import base64
import glob
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, display


def find_videos(*patterns: str) -> list[str]:
    if not patterns:
        patterns = ("outputs/*.mp4", "data/*.mp4", "/content/*.mp4")
    found: list[str] = []
    for pattern in patterns:
        found.extend(glob.glob(pattern))
    for i, video in enumerate(found, 1):
        size = os.path.getsize(video) / (1024 * 1024)
        print(f"{i}. {video} ({size:.1f} MB)")
    return found


def preview_video(
    video_path,
    start_time: float = 0,
    duration: float = 10,
    max_frames: int = 20,
) -> None:
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = int(start_time * fps)
    end_frame = min(start_frame + int(duration * fps), total_frames)
    frame_indices = np.linspace(start_frame, end_frame, min(max_frames, end_frame - start_frame), dtype=int)

    preview_frames = []
    timestamps = []
    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ret, frame = cap.read()
        if ret:
            preview_frames.append(frame)
            timestamps.append(frame_idx / fps)
    cap.release()

    if not preview_frames:
        print("No frames extracted.")
        return

    cols = min(4, len(preview_frames))
    rows = (len(preview_frames) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    axes = np.atleast_1d(axes).flatten()

    for ax, frame, ts in zip(axes, preview_frames, timestamps):
        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{ts:.1f}s")
        ax.axis("off")
    for ax in axes[len(preview_frames) :]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def create_html_player(video_path) -> None:
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    encoded = base64.b64encode(video_path.read_bytes()).decode()
    size_mb = video_path.stat().st_size / (1024 * 1024)
    html = f"""
    <div style="text-align:center;">
        <h3>Gaze detection output</h3>
        <video width="800" controls>
            <source src="data:video/mp4;base64,{encoded}" type="video/mp4">
        </video>
        <p>{video_path.name} ({size_mb:.1f} MB)</p>
    </div>
    """
    display(HTML(html))
