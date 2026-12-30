# HandVista: Scaling and Diversifying 3D Hand Pose Data through Rendering-Conditioned Image Generation

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2612.46295-B31B1B)](https://arxiv.org/abs/2612.46295)
[![PDF](https://img.shields.io/badge/Paper-PDF-B31B1B)](https://arxiv.org/pdf/2612.46295)
[![Project Page](https://img.shields.io/badge/Project-Page-2563EB)](https://thundervvv.github.io/HandVista/)
[![Dataset](https://img.shields.io/badge/Dataset-ModelScope-624AFF)](https://modelscope.cn/datasets/ThunderVVV/HandVista)
[![ModelScope Checkpoint](https://img.shields.io/badge/ModelScope-Checkpoint-624AFF)](https://modelscope.cn/models/ThunderVVV/WiLoR-Plus-HandVista)

[Image Demo](#image-demo) | [Evaluation Guide](docs/EVAL.md)

</div>

**WiLoR-Plus-HandVista** is a camera-conditioned 3D hand reconstruction model trained with synthetic HandVista data. This repository provides image inference, mesh overlays, and OBJ export.

![examples](assets/teaser.jpg)

## Features

- Trained on **large-scale synthetic data for monocular 3D hand pose estimation** mixed with **real data**, with a combined training set **3.2×** the size of WiLoR's.
- **Camera conditioning.**
- **State-of-the-art performance.**

## Release Checklist

- [x] [HandVista dataset](https://modelscope.cn/datasets/ThunderVVV/HandVista)
- [x] [WiLoR-Plus-HandVista checkpoint and inference configuration](https://modelscope.cn/models/ThunderVVV/WiLoR-Plus-HandVista)
- [x] [Image demo](#image-demo) and [example images with camera intrinsics](examples/)
- [x] [evaluation code](docs/EVAL.md)
- [ ] WiLoR-Plus-HandVista training code
- [ ] HandVista data synthesis code

## Image Demo

### 1. Clone the Repository

```bash
git clone https://github.com/ThunderVVV/HandVista.git
cd HandVista
```

### 2. Install Dependencies

We recommend Linux, Python 3.10, and a CUDA GPU. These commands install PyTorch for CUDA 12.8. If you already have a compatible environment, skip the environment creation and PyTorch installation steps.

```bash
conda create -n handvista python=3.10 pip git -y
conda activate handvista
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Overlays use PyTorch3D and do not require EGL or a display. Use an existing PyTorch3D build that matches your PyTorch and CUDA versions, or build it after installing the dependencies above. A CUDA build requires a matching CUDA Toolkit with `nvcc` and a C++ compiler:

```bash
python -m pip install --no-build-isolation -r requirements-render.txt
```

OBJ export does not require PyTorch3D. Use `--no-render --save-mesh` to export meshes only.

### 3. Set Up MANO

Obtain `MANO_RIGHT.pkl` from the [official MANO website](https://mano.is.tue.mpg.de/) under its license and place it in `_DATA/data/mano/`. Download the mean parameters from WiLoR:

```bash
mkdir -p _DATA/data/mano
curl -fL https://raw.githubusercontent.com/rolpotamias/WiLoR/main/mano_data/mano_mean_params.npz -o _DATA/data/mano_mean_params.npz
```

### 4. Download the Checkpoint and Detector

The weights and inference configuration are publicly available at [ThunderVVV/WiLoR-Plus-HandVista on ModelScope](https://modelscope.cn/models/ThunderVVV/WiLoR-Plus-HandVista). Download the model files and the separate WiLoR hand detector:

```bash
python -m pip install modelscope
modelscope download --model ThunderVVV/WiLoR-Plus-HandVista --local_dir weights/WiLoR-Plus-HandVista
mkdir -p weights
curl -fL https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt -o weights/detector.pt
```

You do not need WiLoR's original reconstruction checkpoint. After setup, the asset directories should look like this:

```text
weights/
├── WiLoR-Plus-HandVista/
│   ├── inference.yaml
│   └── wilor_plus_handvista.ckpt
└── detector.pt
_DATA/data/
├── mano/MANO_RIGHT.pkl
└── mano_mean_params.npz
```

For offline inference, point `--model-dir`, `--detector`, and `--mano-root` at your local assets. `--mano-root` is the directory containing `data/`. Use `--checkpoint` and `--cfg` to override the checkpoint and configuration individually.

### 5. Run the Image Demo

Run the four HOT3D examples with their bundled camera intrinsics:

```bash
python demo.py --img-folder examples --intrinsics examples/intrinsics.json --out-folder outputs/demo --save-mesh
```

For your own JPG, JPEG, or PNG images, set `--img-folder` to the input directory and pass the required `--intrinsics` JSON file. It can contain one shared 3×3 camera matrix or a mapping from each filename (including its extension) to its matrix, as in [`examples/intrinsics.json`](examples/intrinsics.json).

Use intrinsics in pixels at the input image resolution. For in-the-wild images without calibration, first estimate the intrinsics with a tool such as [MoGe-2](https://github.com/microsoft/MoGe). If the estimate is normalized by image size, multiply the first row by the image width and the second row by the image height. The demo uses `fx` and assumes a centered principal point.

The demo writes one overlay per image with detected hands. Use `--alpha` to adjust opacity (default: `0.9`). With `--save-mesh`, it also exports one OBJ per hand. The demo selects CUDA when available, otherwise CPU; use `--device` to override it.

The demo follows WiLoR-Plus box preprocessing: YOLO confidence `0.2`, integer coordinates padded by 10% of each coordinate value, and a crop scale (`--rescale-factor`) of `1.0` after padding.

---

## Acknowledgments and Licenses

HandVista's code, model, and data are licensed under the [MIT License](LICENSE.md). Projects that HandVista depends on, such as WiLoR, HaMeR, and MANO, retain their respective [licenses](THIRD_PARTY_NOTICES.md).
