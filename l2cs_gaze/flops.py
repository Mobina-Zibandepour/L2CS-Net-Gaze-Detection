from __future__ import annotations

import time

import numpy as np
import torch
from tqdm import tqdm

from .config import GazeConfig


class FLOPSCounter:
    def __init__(self) -> None:
        self.inference_times: list[float] = []
        self.frame_count = 0

    @staticmethod
    def format_flops(flops: float) -> str:
        if flops >= 1e12:
            return f"{flops / 1e12:.2f} TFLOPs"
        if flops >= 1e9:
            return f"{flops / 1e9:.2f} GFLOPs"
        if flops >= 1e6:
            return f"{flops / 1e6:.2f} MFLOPs"
        return f"{flops:.2f} FLOPs"

    def compute_model_flops(self, model, input_size=(3, 224, 224)):
        try:
            import thop
        except ImportError:
            print("Install thop: pip install thop")
            return None, None

        dummy = torch.randn(1, *input_size).cuda()
        flops, params = thop.profile(model, inputs=(dummy,), verbose=False)
        print(f"Theoretical FLOPs/inference: {self.format_flops(flops)}")
        print(f"Parameters: {params / 1e6:.2f}M")
        return flops, params

    def update(self, inference_time: float) -> None:
        self.frame_count += 1
        self.inference_times.append(inference_time)

    def summary(self, theoretical_flops: float | None = None) -> None:
        if not self.inference_times:
            print("No timing data collected.")
            return
        avg = float(np.mean(self.inference_times))
        print(f"Avg inference: {avg * 1000:.2f} ms ({1 / avg:.2f} FPS)")
        if theoretical_flops:
            print(f"Throughput: {self.format_flops(theoretical_flops / avg)}/s")


def process_video_with_flops(
    pipeline,
    config: GazeConfig,
    counter: FLOPSCounter,
    theoretical_flops: float | None,
    **kwargs,
) -> bool:
    from l2cs import render

    def timed_callback(results, frame_number, timestamp):
        del results, frame_number, timestamp

    # Wrap pipeline.step timing inside process_video via custom loop
    input_path = kwargs.get("input_path") or config.video_path
    output_path = kwargs.get("output_path") or config.output_video_path
    skip_frames = kwargs.get("skip_frames", 1)
    fps_limit = kwargs.get("fps_limit")

    import cv2

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    original_fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_fps = fps_limit or original_fps

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, output_fps, (width, height))

    frame_count = 0
    processed = 0
    start = time.time()
    pbar = tqdm(total=max(1, total_frames // skip_frames), desc="Processing (FLOPS)")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            if frame_count % skip_frames != 0:
                continue

            t0 = time.time()
            results = pipeline.step(frame)
            counter.update(time.time() - t0)
            timed_callback(results, frame_count, frame_count / original_fps)
            output_frame = render(frame, results)
            out.write(output_frame)
            processed += 1
            pbar.update(1)
    finally:
        cap.release()
        out.release()
        pbar.close()

    elapsed = time.time() - start
    print(f"Processed {processed} frames in {elapsed:.1f}s")
    counter.summary(theoretical_flops)
    config.copy_output_to_drive(output_path)
    return True


def benchmark_model(pipeline, counter: FLOPSCounter, theoretical_flops, num_frames: int = 50):
    import cv2
    import numpy as np

    dummy = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    bench = FLOPSCounter()
    for _ in tqdm(range(num_frames), desc="Benchmark"):
        t0 = time.time()
        pipeline.step(dummy)
        bench.update(time.time() - t0)
    bench.summary(theoretical_flops)
    return bench
