"""
AI Prediction Module - Voxel2Mesh Neural Network

Uses the trained Voxel2Mesh model from myOwnApproach to generate 
mesh predictions from voxel data.
"""

import sys
from pathlib import Path

# Add myOwnApproach to path for imports
# Path: ai_prediction.py -> ai_prediction/ -> algorithm_comparison/ -> myApproachV2/ -> VolumeGraphicSimulation/
MYOWNAPPROACH_DIR = Path(__file__).resolve().parent.parent.parent.parent / "myOwnApproach"
if str(MYOWNAPPROACH_DIR) not in sys.path:
    sys.path.insert(0, str(MYOWNAPPROACH_DIR))

import numpy as np
import torch
import trimesh
from scipy import ndimage


def load_voxel2mesh_model(checkpoint_path: Path = None, device: str = None):
    """
    Load a trained Voxel2Mesh model from checkpoint.
    """
    from models.voxel2mesh import Voxel2MeshModel
    
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    if checkpoint_path is None:
        checkpoint_path = MYOWNAPPROACH_DIR / "checkpoints" / "firstReasonableResult" / "best.pth"
    
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Initialize config with defaults first (from pipeline/6.1_visualize_current.py)
    config = {
        'voxel_resolution': 64,
        'template_subdivisions': 4,
        'encoder_channels': 32,
        'encoder_levels': 4,
        'graph_channels': 128,
        'num_graph_layers': 4,
        'num_deform_iterations': 5
    }
    
    # Update from checkpoint if available
    if isinstance(checkpoint, dict) and 'config' in checkpoint:
        print("Using config from checkpoint")
        config = checkpoint['config']
    
    print(f"Model config: {config}")
    
    # Create model with config values
    model = Voxel2MeshModel(
        voxel_resolution=config.get('voxel_resolution', 64),
        template_subdivisions=config.get('template_subdivisions', 4),
        encoder_channels=config.get('encoder_channels', 32),
        encoder_levels=config.get('encoder_levels', 4),
        graph_channels=config.get('graph_channels', 128),
        num_graph_layers=config.get('num_graph_layers', 4),
        num_deform_iterations=config.get('num_deform_iterations', 5)
    ).to(device)
    
    # Load weights
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    # Load with strict=False to handle minor mismatches
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys:
        print(f"Warning: Missing keys: {len(incompatible.missing_keys)}")
    if incompatible.unexpected_keys:
        print(f"Warning: Unexpected keys: {len(incompatible.unexpected_keys)}")
    
    model.eval()
    return model, device


def preprocess_voxels(voxels: np.ndarray, target_resolution: int = 64) -> np.ndarray:
    """
    Preprocess voxels for model input.
    - Resize to target resolution
    - Normalize values
    """
    # Handle different input formats
    if len(voxels.shape) == 4:
        voxels = voxels[0]
    elif len(voxels.shape) == 5:
        voxels = voxels[0, 0]
    
    # Resize if needed
    current_res = voxels.shape[0]
    if current_res != target_resolution:
        zoom_factor = target_resolution / current_res
        voxels = ndimage.zoom(voxels, zoom_factor, order=1)
    
    # Add channel dimension
    voxels = voxels[np.newaxis, ...]  # (1, D, H, W)
    
    return voxels.astype(np.float32)


def voxels_to_mesh_ai(voxels: np.ndarray, model=None, device=None) -> trimesh.Trimesh:
    """
    Convert voxel data to mesh using trained AI model.
    """
    # Load model if not provided
    if model is None:
        model, device = load_voxel2mesh_model(device=device)
    
    # Preprocess voxels
    voxels_processed = preprocess_voxels(voxels)
    
    # Convert to tensor
    voxels_tensor = torch.from_numpy(voxels_processed).unsqueeze(0).to(device)  # (B, C, D, H, W)
    
    # Run inference
    with torch.no_grad():
        vertices, faces = model(voxels_tensor)
    
    # Convert to numpy
    vertices_np = vertices[0].cpu().numpy()
    faces_np = faces.cpu().numpy()
    
    # Create mesh
    mesh = trimesh.Trimesh(vertices=vertices_np, faces=faces_np)
    
    return mesh


# Global model cache to avoid reloading for each prediction
_cached_model = None
_cached_device = None


def get_cached_model():
    """Get or create cached model instance."""
    global _cached_model, _cached_device
    if _cached_model is None:
        _cached_model, _cached_device = load_voxel2mesh_model()
        print(f"Loaded Voxel2Mesh model on {_cached_device}")
    return _cached_model, _cached_device


def voxels_to_mesh_ai_cached(voxels: np.ndarray) -> trimesh.Trimesh:
    """
    Convert voxels to mesh using cached AI model.
    """
    model, device = get_cached_model()
    return voxels_to_mesh_ai(voxels, model=model, device=device)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="AI mesh generation from voxels")
    parser.add_argument("input", type=str, help="Path to input voxel .npy file")
    parser.add_argument("--output", "-o", type=str, help="Path to output STL file")
    parser.add_argument("--checkpoint", "-c", type=str, help="Path to model checkpoint")
    
    args = parser.parse_args()
    
    # Load voxels
    voxels = np.load(args.input)
    print(f"Loaded voxels: shape={voxels.shape}, dtype={voxels.dtype}")
    
    # Generate mesh
    model, device = load_voxel2mesh_model(
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None
    )
    mesh = voxels_to_mesh_ai(voxels, model=model, device=device)
    
    print(f"Generated mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
    
    # Save if output specified
    if args.output:
        mesh.export(args.output)
        print(f"Saved to {args.output}")
