# L2CS-Net Gaze Detection

Video-based gaze estimation using [L2CS-Net](https://github.com/edavalosanaya/L2CS-Net) and the **Gaze360** pretrained model.

## Contents

| File | Description |
|------|-------------|
| [L2CS_Net.ipynb](L2CS_Net.ipynb) | Main notebook — setup, video processing, pitch/yaw plots |
| [l2cs_gaze/](l2cs_gaze/) | Python helpers (pipeline, analysis, preview, FLOPS, GPU) |
| [data/](data/) | Place your video and model weights here |
| [outputs/](outputs/) | Generated videos, CSV, and plots |

## Quick start

### Local (with NVIDIA GPU)

```bash
git clone https://github.com/YOUR_USERNAME/l2cs-net-gaze.git
cd l2cs-net-gaze
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install git+https://github.com/edavalosanaya/L2CS-Net.git
```

1. Download `L2CSNet_gaze360.pkl` from the [L2CS-Net repo](https://github.com/edavalosanaya/L2CS-Net) into `data/models/`
2. Add your video as `data/sample_video.mp4`
3. Open and run [L2CS_Net.ipynb](L2CS_Net.ipynb)

### Google Colab

1. Upload this repo to Drive or open from GitHub
2. Select **Runtime → Change runtime type → GPU**
3. Uncomment the Colab setup cells in the notebook
4. Set `video_path` and `model_path` to your Drive folders

## Notebook sections

1. **Setup** — paths and model loading
2. **Quick preview** — 5-second sample with gaze overlay
3. **Process video** — full annotated output MP4
4. **Pitch / yaw analysis** — export CSV and time-series plots
5. **FLOPS benchmark** — optional performance measurement
6. **GPU boost** — optional CUDA tuning

## Data layout

```
data/
├── sample_video.mp4
└── models/
    └── L2CSNet_gaze360.pkl
```

See [data/README.md](data/README.md) for details.

## Requirements

- Python 3.9+
- CUDA-capable GPU
- PyTorch, OpenCV, L2CS-Net (see [requirements.txt](requirements.txt))

## Acknowledgements

- [L2CS-Net](https://github.com/edavalosanaya/L2CS-Net) — gaze estimation model

## License

MIT — see [LICENSE](LICENSE). L2CS-Net has its own license.
