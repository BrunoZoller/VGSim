# SliceAI Pipeline

Standalone pipeline for reconstructing 3D meshes from 256³ voxel grids.

## Overview

This pipeline uses a trained neural network to predict filled cross-section slices along each of the three cardinal axes (X, Y, Z), then combines them using simple averaging to create a smooth 3D mesh.

## Requirements

```
torch
numpy
trimesh
scikit-image
Pillow
torchvision
```

Install with:
```bash
pip install torch numpy trimesh scikit-image Pillow torchvision
```

## Usage

### Command Line
```bash
python reconstruct.py --input path/to/voxels.npy --output output_mesh.stl
```

### Options
- `--input` / `-i`: Path to input voxels.npy file (256x256x256)
- `--output` / `-o`: Path to output mesh file (.stl, .ply, .obj)
- `--model` / `-m`: Path to model weights (default: model.pth in script directory)
- `--threshold` / `-t`: Marching cubes threshold (default: 0.5)
- `--device` / `-d`: Device to use (cuda/cpu, default: auto-detect)

### Python API
```python
import numpy as np
from reconstruct import SliceSuperResNet, reconstruct_mesh
import torch

# Load model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SliceSuperResNet().to(device)
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

# Load voxels
voxels = np.load("voxels.npy")

# Reconstruct
mesh = reconstruct_mesh(voxels, model, device)
mesh.export("output.stl")
```

## How It Works

1. **Multi-axis Prediction**: The neural network predicts filled 2D cross-sections from the low-resolution voxel input for each of the 3 axes
2. **Volume Fusion**: The 3 predicted volumes are averaged together
3. **Mesh Extraction**: Marching cubes extracts the final mesh from the combined volume

## Files

- `reconstruct.py` - Main pipeline script with embedded model architecture
- `model.pth` - Trained model weights
- `README.md` - This file
