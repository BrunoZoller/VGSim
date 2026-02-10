"""
Marching Cubes Algorithm Implementation

Standard marching cubes for extracting isosurface from voxel data.
Uses scikit-image's marching_cubes implementation.
"""

import numpy as np
import trimesh
from pathlib import Path
from skimage import measure


def voxels_to_mesh_marching_cubes(voxels: np.ndarray, threshold: float = None, 
                                   spacing: tuple = (1.0, 1.0, 1.0)) -> trimesh.Trimesh:
    """
    Convert voxel data to mesh using Marching Cubes algorithm.
    
    Args:
        voxels: 3D numpy array of voxel occupancy/density values
        threshold: Isosurface threshold value (auto-detected if None)
        spacing: Voxel spacing in each dimension
        
    Returns:
        trimesh.Trimesh: Extracted mesh
    """
    # Ensure voxels are float type
    voxels = voxels.astype(np.float32)
    
    # Auto-detect threshold based on data range
    if threshold is None:
        vmin, vmax = voxels.min(), voxels.max()
        if vmin < 0 and vmax > 0:  # SDF format (surface at 0)
            threshold = 0.0
        elif vmin >= 0 and vmax <= 1:  # Binary/occupancy format
            threshold = 0.5
        else:  # Other format - use midpoint
            threshold = (vmin + vmax) / 2
    
    # Check if threshold is within data range
    if threshold < voxels.min() or threshold > voxels.max():
        print(f"Warning: Threshold {threshold} outside data range [{voxels.min():.3f}, {voxels.max():.3f}]")
        threshold = (voxels.min() + voxels.max()) / 2
        print(f"  Using midpoint threshold: {threshold:.3f}")
    
    # Apply marching cubes
    try:
        vertices, faces, normals, values = measure.marching_cubes(
            voxels, level=threshold, spacing=spacing
        )
    except ValueError as e:
        # Handle case where no surface is found
        print(f"Warning: Could not extract surface: {e}")
        return trimesh.Trimesh(vertices=np.array([]), faces=np.array([]))
    
    # Center the mesh
    vertices = vertices - np.mean(vertices, axis=0)
    
    # Normalize to unit cube
    max_extent = np.max(np.abs(vertices))
    if max_extent > 0:
        vertices = vertices / max_extent
    
    # Create mesh
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_normals=normals)
    
    return mesh


def process_voxel_file(voxel_path: Path, output_path: Path = None, 
                       threshold: float = 0.5) -> trimesh.Trimesh:
    """
    Load voxels from file and convert to mesh.
    
    Args:
        voxel_path: Path to .npy voxel file
        output_path: Optional path to save STL output
        threshold: Isosurface threshold
        
    Returns:
        trimesh.Trimesh: The extracted mesh
    """
    # Load voxel data
    voxels = np.load(voxel_path)
    
    # Handle different voxel formats
    if len(voxels.shape) == 4:
        # (C, D, H, W) format - take first channel
        voxels = voxels[0]
    elif len(voxels.shape) == 5:
        # (B, C, D, H, W) format
        voxels = voxels[0, 0]
    
    # Convert to mesh
    mesh = voxels_to_mesh_marching_cubes(voxels, threshold=threshold)
    
    # Save if output path provided
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(output_path))
        print(f"Saved mesh to {output_path}")
    
    return mesh


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Marching Cubes mesh extraction")
    parser.add_argument("input", type=str, help="Path to input voxel .npy file")
    parser.add_argument("--output", "-o", type=str, help="Path to output STL file")
    parser.add_argument("--threshold", "-t", type=float, default=0.5,
                        help="Isosurface threshold (default: 0.5)")
    
    args = parser.parse_args()
    
    mesh = process_voxel_file(
        Path(args.input),
        Path(args.output) if args.output else None,
        threshold=args.threshold
    )
    
    print(f"Extracted mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
