# APNas: Target Recognition of SAR Complex Images Based on Neural Architecture Search

This repository contains the official PyTorch implementation of **APNas**, a physics-driven neural architecture search (NAS) framework for synthetic aperture radar (SAR) automatic target recognition (ATR).

APNas deeply integrates electromagnetic scattering mechanisms into NAS via three core components:
- **Complex-Data Collaborative Processing (CDP)**: jointly optimizes amplitude and phase via complex-valued convolutions to suppress speckle noise while preserving deterministic scattering features.
- **Phase Feature Extraction Branch (PFEB)**: translates interferometric phase principles into learnable, boundary-aware attention to provide geometric constraints for contour-sensitive learning.
- **Neural Architecture Search Supernet (NASS)**: discovers lightweight, SAR-optimal backbones under physical guidance. The searched architecture strongly prefers large kernels (7×7), whose receptive fields naturally bridge spatially separated scattering centers.

> **Note**: This codebase is released for research purposes. Due to data-use agreements, the dataset is **not** included in this repository. Please refer to the Dataset section below for details on how to obtain and prepare the data.

---

## Requirements

The code was developed and tested with the following environment:
- Python 3.8+
- PyTorch 1.8.0+
- torchvision
- tensorboard (optional, for training visualization)
- thop (for FLOPs/params profiling)
- numpy, matplotlib, Pillow, opencv-python, scikit-learn

You can install the core dependencies via:
```bash
pip install torch torchvision tensorboard thop numpy matplotlib Pillow opencv-python scikit-learn
```

---

## Dataset

We use the **MSTAR (Moving and Stationary Target Acquisition and Recognition)** dataset for experimental validation. MSTAR is the de facto benchmark for SAR ATR research, released by DARPA and AFRL. It contains high-resolution X-band SAR images of stationary military ground vehicles captured under controlled conditions.

**The dataset is NOT provided in this repository.** You need to obtain it through the official channel and prepare it according to the following structure:

```
./data/MSTAR/
├── train/
│   ├── class_A/
│   │   ├── image_1.jpg
│   │   ├── image_2.jpg
│   │   └── ...
│   ├── class_B/
│   └── ...
└── val/
    ├── class_A/
    ├── class_B/
    └── ...
```

Two typical experimental protocols are supported:
- **SOC (Standard Operating Conditions)**: 17° depression angle for training, 15° for testing (10 classes).
- **EOC (Extended Operating Conditions)**: 17° for training, 30° for testing (4 classes, more challenging).

When running the code, specify the root path to your prepared data with `-data_path`.

---

## Project Structure

```
.
├── models/                     # Network definitions
├── nasmodule/                  # NAS supernet & lookup table builders
├── conf/                       # Configuration files
├── data/                       # Dataset directory (not included)
├── checkpoint/                 # Saved model weights
├── image_samples/              # Output directory for visualizations
├── train_mydata_nas.py         # NAS training script (recommended)
├── test_detail_v3.py           # Confusion matrix & accuracy evaluation
├── test_detail_featuremap_v3.py# Feature map visualization
├── test_detail_heatmap_v2.py   # Attention heatmap visualization
├── utils.py                    # Helper functions
├── modify_tool.py              # Custom dataset loader utilities
└── class_indices.json          # Auto-generated class index mapping
```

---

## Usage

### 1. NAS Training

The primary training entry point is `train_mydata_nas.py`, which supports both amplitude-only and amplitude-phase combination inputs.

**Example: train with amplitude-phase combination on GPU**
```bash
python train_mydata_nas.py \
  -net mobilenetv2_mix_search_net \
  -gpu \
  -b 16 \
  -lr 0.001 \
  -epochs 300 \
  -warm 1 \
  -data_path ./data/MSTAR \
  -MSTAR_type combination \
  -num_works 8
```

**Example: train with amplitude-only on GPU**
```bash
python train_mydata_nas.py \
  -net mobilenetv2_mix_search_net \
  -gpu \
  -b 16 \
  -lr 0.001 \
  -epochs 300 \
  -warm 1 \
  -data_path ./data/MSTAR \
  -MSTAR_type amplitude \
  -num_works 8
```

Key arguments:
- `-net`: network architecture name (e.g., `mobilenetv2_mix_search_net`, `resnet18_complex_nas`, etc.).
- `-gpu`: use GPU for training.
- `-b`: batch size (default 16).
- `-lr`: initial learning rate (default 0.001).
- `-epochs`: total training epochs (default 400).
- `-warm`: warmup epochs (default 1).
- `-data_path`: root path of your dataset.
- `-MSTAR_type`: choose `amplitude` or `combination` to match the input modality.
- `-num_works`: number of DataLoader workers.
- `-resume`: resume training from the most recent checkpoint.

During training, the best checkpoint (by validation accuracy) will be saved under `./checkpoint/{net}/{timestamp}/{net}-{epoch}-best.pth`.

### 2. TensorBoard (optional)

```bash
mkdir -p runs
tensorboard --logdir='runs' --port=6006 --host='localhost'
```

### 3. Evaluation & Visualization

We provide three visualization scripts. **These are the final recommended versions.**

#### a) Confusion Matrix & Metrics — `test_detail_v3.py`
```bash
python test_detail_v3.py \
  -net mobilenetv2_mix_search_net \
  -weights checkpoint/mobilenetv2_mix_search_net/.../mobilenetv2_mix_search_net-xxx-best.pth \
  -gpu \
  -b 16 \
  -data_path ./data/MSTAR \
  -num_works 8 \
  -save_path ./image_samples/
```

#### b) Feature Map Visualization — `test_detail_featuremap_v3.py`
```bash
python test_detail_featuremap_v3.py \
  -net mobilenetv2_mix_search_net \
  -weights checkpoint/mobilenetv2_mix_search_net/.../mobilenetv2_mix_search_net-xxx-best.pth \
  -image_path ./image_samples/ \
  -image_name your_image_combination.jpg \
  -gpu
```

#### c) Attention Heatmap Visualization — `test_detail_heatmap_v2.py`
```bash
python test_detail_heatmap_v2.py \
  -net mobilenetv2_mix_search_net \
  -weights checkpoint/mobilenetv2_mix_search_net/.../mobilenetv2_mix_search_net-xxx-best.pth \
  -image_path ./image_samples/ \
  -image_name your_image_combination.jpg \
  -amplitude_name your_image_amplitude.jpg \
  -gpu
```

---

## Supported Networks

In addition to the NAS backbones, the repository implements many classical CNNs for baseline comparisons:

- `vgg11` / `vgg13` / `vgg16` / `vgg19`
- `googlenet` / `googlenet_modify`
- `inceptionv3` / `inceptionv4` / `inceptionresnetv2`
- `resnet18` / `resnet34` / `resnet50` / `resnet101`
- `densenet121` / `densenet161` / `densenet169` / `densenet201`
- `mobilenet` / `mobilenetv2`
- `shufflenet` / `shufflenetv2`
- `xception` / `nasnet` / `wideresnet`
- `attention56` / `attention92`
- `seresnet18` / `seresnet34` / `seresnet50` / `seresnet101` / `seresnet152`
- `resnext50` / `resnext101` / `resnext152`
- `stochasticdepth18` / `stochasticdepth34` / `stochasticdepth50` / `stochasticdepth101`
- SAR-specific variants: `resnet18_complex`, `resnet18_complex_nas`, `mobilenetv2_mix`, `mobilenetv2_mix_search_net`, etc.

---

## Results

On the MSTAR dataset, APNas achieves:
- **SOC accuracy**: 99.71%
- **EOC accuracy**: 99.57%

with only **2.63M parameters** and **1.24G FLOPs** (about 12.3% of ResNet34's parameters).

For detailed quantitative comparisons and ablation studies, please refer to the paper.

---

## Citation

If you find this work useful for your research, please consider citing our paper:

```bibtex
@article{fang2025apnas,
  title={Target Recognition of SAR Complex Images Based on Neural Architecture Search},
  author={Fang, Yunke and Wan, Huiyao and Nurmamat, Pazilat and Chen, Jie and Huang, Zhixiang and Li, Yingsong and Cao, Yice},
  journal={IEEE Transactions on Aerospace and Electronic Systems},
  year={2025}
}
```

---

## License

This project is licensed under the MIT License. See [LICENSE](./LICENSE) for details.
