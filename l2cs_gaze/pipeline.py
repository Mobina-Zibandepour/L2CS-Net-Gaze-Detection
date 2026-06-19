from __future__ import annotations

import time
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from .config import GazeConfig
from .preview import create_html_player, preview_video


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Use a GPU runtime (Colab GPU or local CUDA).")
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    return device


def load_pipeline(config: GazeConfig, device: torch.device | None = None) -> Any:
    from l2cs import Pipeline

    config.validate()
    local_weights = config.cache_model()
    device = device or require_cuda()
    torch.cuda.empty_cache()

    pipeline = Pipeline(weights=str(local_weights), arch=config.arch, device=device)
    print("L2CS-Net model loaded.")
    return pipeline


def _video_writer(output_path, fps: int, width: int, height: int) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))


def process_video(
    pipeline,
    config: GazeConfig,
    input_path=None,
    output_path=None,
    fps_limit: int | None = None,
    skip_frames: int = 1,
    on_frame=None,
) -> bool:
    from l2cs import render

    input_path = input_path or config.video_path
    output_path = output_path or config.output_video_path

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    original_fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_fps = fps_limit or original_fps

    print(f"Video: {width}x{height}, {original_fps} FPS, {total_frames} frames")
    print(f"Output: {output_path} ({output_fps} FPS, skip every {skip_frames} frame(s))")

    out = _video_writer(output_path, output_fps, width, height)
    frame_count = 0
    processed_count = 0
    start_time = time.time()
    pbar = tqdm(total=max(1, total_frames // skip_frames), desc="Processing video")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count % skip_frames != 0:
                continue

            timestamp = frame_count / original_fps
            try:
                results = pipeline.step(frame)
                if on_frame:
                    on_frame(results, frame_count, timestamp)
                output_frame = render(frame, results)
                cv2.putText(
                    output_frame,
                    f"Frame {frame_count}/{total_frames}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
            except Exception as exc:
                print(f"Frame {frame_count} failed: {exc}")
                output_frame = frame

            out.write(output_frame)
            processed_count += 1
            pbar.update(1)

            if processed_count % 30 == 0:
                elapsed = time.time() - start_time
                pbar.set_postfix({"FPS": f"{processed_count / elapsed:.1f}"})
    finally:
        cap.release()
        out.release()
        pbar.close()

    elapsed = time.time() - start_time
    print(f"Done: {processed_count} frames in {elapsed:.1f}s ({processed_count / elapsed:.1f} FPS)")
    config.copy_output_to_drive(output_path)
    return True


def quick_preview(
    pipeline,
    video_path,
    start_second: float = 0,
    duration_seconds: float = 10,
    frame_step: int = 5,
) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    start_frame = int(start_second * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames_to_process = int(duration_seconds * fps)

    from l2cs import render

    preview_frames = []
    for _ in tqdm(range(0, frames_to_process, frame_step), desc="Preview"):
        ret, frame = cap.read()
        if not ret:
            break
        try:
            results = pipeline.step(frame)
            preview_frames.append(render(frame, results))
        except Exception:
            preview_frames.append(frame)

    cap.release()

    if preview_frames:
        count = min(4, len(preview_frames))
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for ax, idx in zip(axes.flatten(), np.linspace(0, len(preview_frames) - 1, count, dtype=int)):
            ax.imshow(cv2.cvtColor(preview_frames[idx], cv2.COLOR_BGR2RGB))
            ax.set_title(f"Frame {idx}")
            ax.axis("off")
        plt.tight_layout()
        plt.show()

    return len(preview_frames)


def process_and_preview(
    pipeline,
    config: GazeConfig,
    preview_after: bool = True,
    html_player: bool = True,
    **kwargs,
) -> bool:
    process_video(pipeline, config, **kwargs)
    if preview_after:
        preview_video(config.output_video_path, duration=10, max_frames=8)
        size_mb = config.output_video_path.stat().st_size / (1024 * 1024)
        if html_player and size_mb < 50:
            create_html_player(config.output_video_path)
    return True


def download_video(config: GazeConfig) -> None:
    try:
        from google.colab import files
    except ImportError as exc:
        raise RuntimeError("download_video() is only available in Google Colab.") from exc

    for path in (config.output_video_path, config.drive_output_path):
        if path.exists():
            print(f"Downloading {path}")
            files.download(str(path))
            return
    raise FileNotFoundError("No processed video found to download.")
