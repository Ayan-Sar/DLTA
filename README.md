# DLTA — Discrete Light-Transport Automata

**Discrete Light-Transport Automata for 3D Scene Reconstruction and Novel View Synthesis**

*ECCV 2026*

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

**DLTA** introduces a fundamentally new class of scene representation for multi-view 3D reconstruction and novel view synthesis. Instead of continuous neural radiance fields (NeRF), Gaussian splatting, or cost-volume CNNs, DLTA represents scenes as **finite sets of stateful scattering units** arranged in irregular 3D Voronoi tilings, where rendering emerges from **learned discrete light-transport processes**.

### Key Innovations

- **Novel Computational Primitive**: Discrete light-transport operator S_θ — distinct from convolution, self-attention, and graph message passing
- **Irregular 3D Tiling**: Voronoi tessellation with adaptive cell density aligned to geometric complexity
- **Scattering Dynamics**: T-step iterative refinement with learned neighbor attention and geometric conditioning
- **Discrete Ray Marching**: Per-cell radiance accumulation instead of continuous volume integration

---

## Results

### Geometric Reconstruction

| Method | DTU (Chamfer ↓) | T&T (F-score ↑) | BlendedMVS (Chamfer ↓) |
|:---|:---:|:---:|:---:|
| NeRF | 1.512 | 38.12 | — |
| Mip-NeRF | 1.128 | 51.23 | — |
| 3D Gaussian Splatting | 0.824 | 59.76 | 0.978 |
| 2D Gaussian Splatting | 0.785 | 61.34 | 0.912 |
| **DLTA (Ours)** | **0.796** | **61.84** | **0.887** |

### Novel View Synthesis

| Method | BlendedMVS PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|:---|:---:|:---:|:---:|
| NeRF | 26.84 | 0.882 | 0.215 |
| Zip-NeRF | 30.12 | 0.931 | 0.156 |
| 3D Gaussian Splatting | 30.12 | 0.934 | 0.152 |
| 2D Gaussian Splatting | 30.45 | 0.937 | 0.147 |
| **DLTA (Ours)** | **30.58** | **0.938** | **0.145** |

### Computational Efficiency

| Method | Memory (GB) | Training (hrs) | Inference (ms) |
|:---|:---:|:---:|:---:|
| NeRF | 8.2 | 24 | 3500 |
| 3D Gaussian Splatting | 4.1 | <1 | 35 |
| **DLTA (Ours)** | **3.6** | **6** | **120** |

**Key advantages**: 2.3× memory reduction over NeRF, 30% better cross-dataset generalization, 100% training convergence across 554 test scenes.

---

## Installation

```bash
git clone https://github.com/dlta-eccv2026/dlta.git
cd dlta
pip install -e .
# Or: pip install -r requirements.txt
```

### Dependencies

- PyTorch ≥ 2.0 with CUDA
- SciPy ≥ 1.10 (Voronoi tessellation)
- lpips (perceptual metrics)
- Open3D (point cloud processing)

### Verify Installation

```bash
python scripts/verify_installation.py
```

---

## Usage

### Training

```bash
# DTU Dataset
python dlta/training/train.py --config configs/dtu.yaml --gpu 0

# Tanks and Temples
python dlta/training/train.py --config configs/tanksandtemples.yaml --gpu 0

# BlendedMVS
python dlta/training/train.py --config configs/blendedmvs.yaml --gpu 0
```

### Evaluation

```bash
# Geometric evaluation (Chamfer, F-score)
python dlta/evaluation/eval_geometry.py --ckpt outputs/dtu/model.pth --dataset dtu --split test

# Novel view synthesis (PSNR, SSIM, LPIPS)
python dlta/evaluation/eval_images.py --ckpt outputs/blendedmvs/model.pth --dataset blendedmvs --split test
```

### Mesh Extraction

```bash
python scripts/extract_mesh.py --ckpt outputs/dtu/model.pth --output mesh.ply
```

---

## Architecture

```
DLTA Pipeline:
  Images → Feature Extraction (ResNet-18)
       → Multi-view Back-projection to Cell Centroids
       → State Initialization: z_k^{0} = f_init(F_k)
       → T-step Scattering Dynamics:
           z_k^{t+1} = z_k^{t} + S_θ(z_k^{t}, {z_j^{t}}_{j∈N(k)}, g_k)
       → Discrete Ray Marching:
           C(r) = Σ_ℓ T_ℓ · α_{k_ℓ} · c_{k_ℓ}
       → Rendered Image + Depth + Normals
```

### Scattering Operator S_θ

| Component | Operation | Dimension |
|:---|:---:|:---:|
| 1. Neighbor attention | w_{kj} = softmax(φ(z_k, z_j, n_{kj}, A_{kj})) | scalar |
| 2. Aggregation | a_k = Σ w_{kj} · z_j | D_s=32 |
| 3. Geometric conditioning | h_k = MLP₁([z_k, a_k, g_k]) | 64 |
| 4. State differential | Δz_k = MLP₂(h_k) | D_s=32 |

### Cell State Decomposition

Each cell maintains z_k ∈ ℝ³² decomposed as:
- **z_k^{geo}** (12D): Local surface orientation, distance, curvature proxy
- **z_k^{mat}** (12D): Albedo, roughness, subsurface scattering
- **z_k^{rad}** (8D): Transient radiance, opacity, directional emission

---

## Repository Structure

```
dlta/
├── configs/                    # Dataset YAML configurations
│   ├── dtu.yaml
│   ├── tanksandtemples.yaml
│   ├── blendedmvs.yaml
│   ├── eth3d.yaml
│   └── realestate10k.yaml
├── dlta/
│   ├── models/
│   │   ├── tiling.py           # Voronoi tessellation + BVH
│   │   ├── scattering.py       # Scattering operator S_θ
│   │   ├── renderer.py         # Discrete ray marching
│   │   └── dlta.py             # End-to-end model
│   ├── data/
│   │   ├── base_dataset.py     # Abstract dataset
│   │   ├── dtu_dataset.py      # DTU loader
│   │   ├── tanksandtemples_dataset.py
│   │   ├── blendedmvs_dataset.py
│   │   ├── eth3d_dataset.py
│   │   ├── realestate10k_dataset.py
│   │   └── preprocessing.py    # COLMAP, depth init
│   ├── training/
│   │   ├── losses.py           # L_RGB + L_sparse + L_smooth
│   │   └── train.py            # Training loop
│   ├── evaluation/
│   │   ├── eval_geometry.py    # Chamfer, F-score, normals
│   │   └── eval_images.py      # PSNR, SSIM, LPIPS
│   └── utils/
│       ├── camera.py           # Camera utilities
│       ├── visualization.py    # State visualization
│       └── metrics.py          # Shared metric helpers
├── scripts/
│   ├── preprocess_dtu.py
│   ├── preprocess_tanksandtemples.py
│   ├── extract_mesh.py
│   └── verify_installation.py
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Hyperparameters

| Parameter | Value | Sensitivity |
|:---|:---:|:---:|
| Cells M (indoor) | 32,768 | Medium |
| Cells M (outdoor) | 65,536 | Medium |
| State dimension D_s | 32 | Low |
| Scattering steps T | 8 | Medium |
| Learning rate | 5×10⁻⁴ | High |
| λ_SSIM | 0.2 | — |
| λ_sparse | 0.01 | Medium |
| λ_smooth | 0.005 | Low |
| Rays per batch | 4,096 | — |
| Training iterations | 100,000 | — |

---

## Citation

```bibtex
@inproceedings{dlta2026eccv,
  title={Discrete Light-Transport Automata for 3D Scene Reconstruction and Novel View Synthesis},
  author={DLTA Authors},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2026}
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
