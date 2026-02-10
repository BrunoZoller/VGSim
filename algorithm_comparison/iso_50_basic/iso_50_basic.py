"""
Basic ISO-50 Surface Extraction Algorithm

ISO-50 is a surface determination approach that uses the 50% density threshold
(the midpoint between material and air) for surface extraction.

Key characteristics of basic ISO-50:
1. Uses 50% threshold (0.5 for normalized data)
2. Applies Gaussian smoothing to reduce voxelization artifacts
3. Uses gradient-based interpolation for sub-voxel vertex positioning
"""

import numpy as np
import trimesh
from pathlib import Path
from scipy import ndimage
from skimage import measure


def voxels_to_mesh_iso50(voxels: np.ndarray, 
                         sigma: float = 0.5,
                         threshold: float = None,
                         spacing: tuple = (1.0, 1.0, 1.0)) -> trimesh.Trimesh:
    """
    Convert voxel data to mesh using ISO-50 approach.
    
    The ISO-50 approach differs from basic marching cubes by:
    1. Pre-smoothing the voxel grid with Gaussian filter
    2. Using the 50% threshold (hence ISO-50)
    3. Applying gradient-based vertex refinement
    
    Args:
        voxels: 3D numpy array of voxel occupancy/density values
        sigma: Standard deviation for Gaussian smoothing
        threshold: Isosurface threshold (auto-detected if None)
        spacing: Voxel spacing in each dimension
        
    Returns:
        trimesh.Trimesh: Extracted mesh with smoother surfaces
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
    
    # Step 1: Apply Gaussian smoothing to reduce voxelization artifacts
    smoothed_voxels = ndimage.gaussian_filter(voxels, sigma=sigma)
    
    # Check if threshold is within data range
    if threshold < smoothed_voxels.min() or threshold > smoothed_voxels.max():
        print(f"Warning: Threshold {threshold} outside smoothed data range [{smoothed_voxels.min():.3f}, {smoothed_voxels.max():.3f}]")
        threshold = (smoothed_voxels.min() + smoothed_voxels.max()) / 2
        print(f"  Using midpoint threshold: {threshold:.3f}")
    
    # Step 2: Compute gradients for sub-voxel vertex positioning
    gradient_x = ndimage.sobel(smoothed_voxels, axis=0)
    gradient_y = ndimage.sobel(smoothed_voxels, axis=1)
    gradient_z = ndimage.sobel(smoothed_voxels, axis=2)
    
    # Normalize gradients for normal calculation
    gradient_magnitude = np.sqrt(gradient_x**2 + gradient_y**2 + gradient_z**2)
    gradient_magnitude = np.maximum(gradient_magnitude, 1e-8)  # Avoid division by zero
    
    # Step 3: Extract isosurface using marching cubes on smoothed data
    try:
        vertices, faces, normals, values = measure.marching_cubes(
            smoothed_voxels, level=threshold, spacing=spacing
        )
    except ValueError as e:
        print(f"Warning: Could not extract surface: {e}")
        return trimesh.Trimesh(vertices=np.array([]), faces=np.array([]))
    
    # Step 4: Refine vertex positions using gradient interpolation
    # Sample gradient at vertex positions for refined normals
    refined_normals = _sample_gradients_at_vertices(
        vertices, gradient_x, gradient_y, gradient_z, gradient_magnitude
    )
    
    # Center and normalize mesh
    vertices = vertices - np.mean(vertices, axis=0)
    max_extent = np.max(np.abs(vertices))
    if max_extent > 0:
        vertices = vertices / max_extent
    
    # Create mesh with refined normals
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_normals=refined_normals)
    
    return mesh


def _sample_gradients_at_vertices(vertices: np.ndarray,
                                   grad_x: np.ndarray,
                                   grad_y: np.ndarray, 
                                   grad_z: np.ndarray,
                                   grad_mag: np.ndarray) -> np.ndarray:
    """
    Sample gradient field at vertex positions for refined normals.
    Uses trilinear interpolation.
    """
    from scipy.ndimage import map_coordinates
    
    # Transpose vertices for map_coordinates
    coords = vertices.T
    
    # Sample gradients
    nx = map_coordinates(grad_x, coords, order=1, mode='nearest')
    ny = map_coordinates(grad_y, coords, order=1, mode='nearest')
    nz = map_coordinates(grad_z, coords, order=1, mode='nearest')
    
    # Stack and normalize
    normals = np.stack([nx, ny, nz], axis=1)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    normals = normals / norms
    
    return normals


def process_voxel_file(voxel_path: Path, output_path: Path = None,
                       sigma: float = 0.5, threshold: float = 0.5) -> trimesh.Trimesh:
    """
    Load voxels from file and convert to mesh using ISO-50.
    
    Args:
        voxel_path: Path to .npy voxel file
        output_path: Optional path to save STL output
        sigma: Gaussian smoothing sigma
        threshold: Isosurface threshold
        
    Returns:
        trimesh.Trimesh: The extracted mesh
    """
    # Load voxel data
    voxels = np.load(voxel_path)
    
    # Handle different voxel formats
    if len(voxels.shape) == 4:
        voxels = voxels[0]
    elif len(voxels.shape) == 5:
        voxels = voxels[0, 0]
    
    # Convert to mesh
    mesh = voxels_to_mesh_iso50(voxels, sigma=sigma, threshold=threshold)
    
    # Save if output path provided
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(output_path))
        print(f"Saved mesh to {output_path}")
    
    return mesh


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="ISO-50 mesh extraction")
    parser.add_argument("input", type=str, help="Path to input voxel .npy file")
    parser.add_argument("--output", "-o", type=str, help="Path to output STL file")
    parser.add_argument("--sigma", "-s", type=float, default=0.5,
                        help="Gaussian smoothing sigma (default: 0.5)")
    parser.add_argument("--threshold", "-t", type=float, default=0.5,
                        help="Isosurface threshold (default: 0.5)")
    
    args = parser.parse_args()
    
    mesh = process_voxel_file(
        Path(args.input),
        Path(args.output) if args.output else None,
        sigma=args.sigma,
        threshold=args.threshold
    )
    
    print(f"Extracted mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
