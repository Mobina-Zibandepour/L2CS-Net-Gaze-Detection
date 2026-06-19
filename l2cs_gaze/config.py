from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path


def _default_project_root() -> Path:
    return Path.cwd()


@dataclass
class GazeConfig:
    """Paths and runtime settings for L2CS-Net gaze detection."""

    project_root: Path = field(default_factory=_default_project_root)
    video_path: Path | None = None
    model_path: Path | None = None
    output_video_path: Path | None = None
    gaze_data_path: Path | None = None
    drive_output_path: Path | None = None
    local_model_path: Path | None = None
    arch: str = "ResNet50"
    use_colab: bool = False

    def __post_init__(self) -> None:
        root = Path(self.project_root)
        data = root / "data"
        outputs = root / "outputs"
        outputs.mkdir(parents=True, exist_ok=True)
        (data / "models").mkdir(parents=True, exist_ok=True)

        if self.video_path is None:
            self.video_path = data / "sample_video.mp4"
        else:
            self.video_path = Path(self.video_path)

        if self.model_path is None:
            self.model_path = data / "models" / "L2CSNet_gaze360.pkl"
        else:
            self.model_path = Path(self.model_path)

        if self.output_video_path is None:
            self.output_video_path = outputs / "gaze_detection_output.mp4"
        else:
            self.output_video_path = Path(self.output_video_path)

        if self.gaze_data_path is None:
            self.gaze_data_path = outputs / "gaze_data.csv"
        else:
            self.gaze_data_path = Path(self.gaze_data_path)

        if self.drive_output_path is None:
            self.drive_output_path = self.output_video_path
        else:
            self.drive_output_path = Path(self.drive_output_path)

        if self.local_model_path is None:
            cache = root / ".cache"
            cache.mkdir(parents=True, exist_ok=True)
            self.local_model_path = cache / "l2cs_model.pkl"
        else:
            self.local_model_path = Path(self.local_model_path)

        self.use_colab = self.use_colab or os.path.exists("/content")

    def validate(self) -> None:
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video not found: {self.video_path}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

    def cache_model(self) -> Path:
        if not self.local_model_path.exists() or (
            self.model_path.stat().st_mtime > self.local_model_path.stat().st_mtime
        ):
            shutil.copy2(self.model_path, self.local_model_path)
        return self.local_model_path

    def copy_output_to_drive(self, path: Path | None = None) -> None:
        src = path or self.output_video_path
        if self.drive_output_path and self.drive_output_path != src:
            try:
                self.drive_output_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, self.drive_output_path)
                print(f"Copied output to: {self.drive_output_path}")
            except OSError as exc:
                print(f"Could not copy to drive path: {exc}")
