from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import GazeConfig


class GazeDataCollector:
    """Collect pitch/yaw gaze angles frame by frame."""

    def __init__(self) -> None:
        self.gaze_data: dict[str, list] = defaultdict(list)
        self.frame_count = 0

    def add_frame_data(self, results, frame_number: int, timestamp: float) -> None:
        self.frame_count += 1
        self.gaze_data["frame"].append(frame_number)
        self.gaze_data["timestamp"].append(timestamp)

        faces_processed = 0
        try:
            if results is not None and hasattr(results, "pitch") and hasattr(results, "yaw"):
                pitches = results.pitch if hasattr(results.pitch, "__iter__") else [results.pitch]
                yaws = results.yaw if hasattr(results.yaw, "__iter__") else [results.yaw]
                for face_idx, (pitch, yaw) in enumerate(zip(pitches, yaws)):
                    key = f"face_{face_idx}"
                    self.gaze_data[f"{key}_pitch"].append(float(pitch))
                    self.gaze_data[f"{key}_yaw"].append(float(yaw))
                    faces_processed += 1
            elif results is not None:
                pitch = getattr(results, "pitch", np.nan)
                yaw = getattr(results, "yaw", np.nan)
                self.gaze_data["face_0_pitch"].append(float(pitch))
                self.gaze_data["face_0_yaw"].append(float(yaw))
                faces_processed = 1
        except Exception as exc:
            print(f"Could not parse gaze result: {exc}")
            self.gaze_data["face_0_pitch"].append(np.nan)
            self.gaze_data["face_0_yaw"].append(np.nan)

        if faces_processed == 0:
            self.gaze_data["face_0_pitch"].append(np.nan)
            self.gaze_data["face_0_yaw"].append(np.nan)

    def get_dataframe(self) -> pd.DataFrame:
        max_len = len(self.gaze_data["frame"])
        for values in self.gaze_data.values():
            while len(values) < max_len:
                values.append(np.nan)
        return pd.DataFrame(self.gaze_data)

    def save_data(self, filepath) -> pd.DataFrame:
        df = self.get_dataframe()
        df.to_csv(filepath, index=False)
        print(f"Gaze data saved to {filepath}")
        return df

    def plot_gaze_over_time(self, face_id: int = 0, save_plot: bool = False, output_dir=None):
        df = self.get_dataframe()
        pitch_col = f"face_{face_id}_pitch"
        yaw_col = f"face_{face_id}_yaw"
        if pitch_col not in df.columns:
            print(f"No data for face {face_id}")
            return None

        valid = df.dropna(subset=[pitch_col, yaw_col])
        if valid.empty:
            print(f"No valid gaze data for face {face_id}")
            return None

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        ax1.plot(valid["frame"], valid[pitch_col], color="steelblue")
        ax1.set_ylabel("Pitch (rad)")
        ax1.set_title("Pitch over time")
        ax1.grid(True, alpha=0.3)
        ax1.axhline(0, color="red", linestyle="--", alpha=0.5)

        ax2.plot(valid["frame"], valid[yaw_col], color="steelblue")
        ax2.set_ylabel("Yaw (rad)")
        ax2.set_xlabel("Frame")
        ax2.set_title("Yaw over time")
        ax2.grid(True, alpha=0.3)
        ax2.axhline(0, color="red", linestyle="--", alpha=0.5)
        plt.tight_layout()

        if save_plot and output_dir is not None:
            plot_path = Path(output_dir) / "gaze_analysis_plot.png"
            plt.savefig(plot_path, dpi=300, bbox_inches="tight")
            print(f"Plot saved to {plot_path}")

        plt.show()
        return fig

    def plot_multiple_faces(self, max_faces: int = 3):
        df = self.get_dataframe()
        faces = [
            face_id
            for face_id in range(max_faces)
            if f"face_{face_id}_pitch" in df.columns and not df[f"face_{face_id}_pitch"].isna().all()
        ]
        if not faces:
            print("No face data to plot.")
            return None

        fig, axes = plt.subplots(2, len(faces), figsize=(5 * len(faces), 8), sharex=True)
        if len(faces) == 1:
            axes = np.array(axes).reshape(2, 1)

        for i, face_id in enumerate(faces):
            pitch_col = f"face_{face_id}_pitch"
            yaw_col = f"face_{face_id}_yaw"
            valid = df.dropna(subset=[pitch_col, yaw_col])
            axes[0, i].plot(valid["frame"], valid[pitch_col])
            axes[0, i].set_title(f"Face {face_id} pitch")
            axes[1, i].plot(valid["frame"], valid[yaw_col])
            axes[1, i].set_title(f"Face {face_id} yaw")
            axes[1, i].set_xlabel("Frame")
        plt.tight_layout()
        plt.show()
        return fig


def analyze_full_video(
    pipeline,
    config: GazeConfig,
    skip_frames: int = 1,
    plot_results: bool = True,
) -> tuple[bool, GazeDataCollector]:
    collector = GazeDataCollector()

    cap = cv2.VideoCapture(str(config.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {config.video_path}")

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_count = 0
    processed = 0
    start = time.time()
    pbar = tqdm(total=max(1, total_frames // skip_frames), desc="Analyzing gaze")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            if frame_count % skip_frames != 0:
                continue
            results = pipeline.step(frame)
            collector.add_frame_data(results, frame_count, frame_count / fps)
            processed += 1
            pbar.update(1)
    finally:
        cap.release()
        pbar.close()

    elapsed = time.time() - start
    print(f"Analyzed {processed} frames in {elapsed:.1f}s")

    if collector.frame_count:
        collector.save_data(config.gaze_data_path)
        if plot_results:
            collector.plot_gaze_over_time(save_plot=True, output_dir=config.gaze_data_path.parent)
            collector.plot_multiple_faces()
    return True, collector


def quick_gaze_analysis(
    pipeline,
    config: GazeConfig,
    start_second: float = 0,
    duration_seconds: float = 10,
    frame_step: int = 2,
) -> GazeDataCollector | None:
    cap = cv2.VideoCapture(str(config.video_path))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    start_frame = int(start_second * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    collector = GazeDataCollector()
    for i in tqdm(range(0, int(duration_seconds * fps), frame_step), desc="Quick analysis"):
        ret, frame = cap.read()
        if not ret:
            break
        results = pipeline.step(frame)
        collector.add_frame_data(results, start_frame + i, (start_frame + i) / fps)

    cap.release()
    if collector.frame_count:
        collector.plot_gaze_over_time()
        return collector
    return None
