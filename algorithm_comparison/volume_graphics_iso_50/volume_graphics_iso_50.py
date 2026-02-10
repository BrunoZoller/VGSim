"""
Volume Graphics (VG) ISO-50 Implementation

This script implements an enhanced isosurface extraction algorithm mimicking 
Volume Graphics' "Advanced Surface Determination".

Key Features:
1. Sub-voxel precision using iterative refinement (Newton-Raphson).
2. Tricubic interpolation for smooth values and gradients.
3. Adaptive thresholding (auto-detected).

This provides significantly higher accuracy and smoother surfaces than standard 
grid-aligned Marching Cubes.
"""

import numpy as np
import trimesh
from skimage import measure
from scipy import ndimage


class VolumeGraphicsISO:
    def __init__(self, voxels, spacing=(1.0, 1.0, 1.0), sigma=1.0, upsample=2):
        self.raw_voxels = voxels.astype(np.float32)
        
        # Preprocessing for High-Quality Surface
        # 1. Gaussian Smoothing (Anti-aliasing / Search Distance)
        #    This creates gradients from binary/discrete data.
        print(f"VG Preprocessing: Gaussian Smoothing (sigma={sigma})")
        smoothed_voxels = ndimage.gaussian_filter(self.raw_voxels, sigma=sigma)
        
        # 2. Upsampling (Oversampling)
        #    Increase grid resolution for smoother mesh.
        if upsample > 1:
            print(f"VG Preprocessing: Upsampling (x{upsample})")
            # Zoom the smoothed field
            self.voxels = ndimage.zoom(smoothed_voxels, zoom=upsample, order=3) 
            self.spacing = tuple(s / upsample for s in spacing)
        else:
            self.voxels = smoothed_voxels
            self.spacing = spacing
            
        print(f"  Smoothed Stats - Range: [{self.voxels.min():.4f}, {self.voxels.max():.4f}], Mean: {self.voxels.mean():.4f}")
            
        self.shape = self.voxels.shape

    def get_value_and_gradient(self, points):
        """
        Compute interpolated value and gradient at arbitrary points.
        Uses cubic spline interpolation (order=3) for smoothness.
        
        Args:
            points: (N, 3) array of coordinates in voxel space
            
        Returns:
            values: (N,) array of interpolated values
            gradients: (N, 3) array of gradients
        """
        # Transpose points for map_coordinates (3, N)
        coords = points.T
        
        # Interpolate values (cubic spline)
        values = ndimage.map_coordinates(self.voxels, coords, order=3, mode='nearest')
        
        # Compute gradients using central differences on the interpolated field
        # Note: Ideally we'd analytically differentiate the spline, but central diff
        # on the spline field is a good approximation if step size is small.
        # Alternatively, we can use map_coordinates on pre-computed gradients.
        # For efficiency and smoothness, we pre-compute gradients can be heavy.
        # Let's use small epsilon offset:
        epsilon = 1e-3
        gradients = np.zeros_like(points)
        
        for i in range(3):
            # Perturb +epsilon
            coords_plus = coords.copy()
            coords_plus[i] += epsilon
            val_plus = ndimage.map_coordinates(self.voxels, coords_plus, order=3, mode='nearest')
            
            # Perturb -epsilon
            coords_minus = coords.copy()
            coords_minus[i] -= epsilon
            val_minus = ndimage.map_coordinates(self.voxels, coords_minus, order=3, mode='nearest')
            
            gradients[:, i] = (val_plus - val_minus) / (2 * epsilon)
            
        return values, gradients

    def refine_vertices(self, vertices, threshold, iterations=3):
        """
        Refine vertices using Newton-Raphson iteration to find precise iso-surface.
        v_new = v - (f(v) - target) * normal / |grad|^2 * grad
        Simplified: v_new = v - (f(v) - target) * grad / |grad|^2
        """
        refined = vertices.copy()
        
        for i in range(iterations):
            values, gradients = self.get_value_and_gradient(refined)
            
            # Newton step
            # delta = -(f(v) - threshold) * grad / |grad|^2
            diff = values - threshold
            grad_sq_norm = np.sum(gradients**2, axis=1)
            
            # Avoid division by zero
            mask = grad_sq_norm > 1e-6
            
            delta = np.zeros_like(refined)
            
            if np.any(mask):
                 # Explicit breakdown for safety
                 d_diff = diff[mask]          # (M,)
                 d_grads = gradients[mask]    # (M, 3)
                 d_norm = grad_sq_norm[mask]  # (M,)
                 
                 # Compute update: - (diff / norm) * grad
                 # (M, 1) / (M, 1) * (M, 3) -> (M, 3)
                 scalar_term = -(d_diff / d_norm)
                 update = scalar_term[:, np.newaxis] * d_grads
                 
                 delta[mask] = update
            
            # Limit step size to avoid overshooting (e.g. max 0.4 voxel)
            step_norms = np.linalg.norm(delta, axis=1)
            limit_mask = step_norms > 0.4
            if np.any(limit_mask):
                delta[limit_mask] *= 0.4 / step_norms[limit_mask, np.newaxis]
            
            refined += delta
            
        return refined

    def extract_surface(self, threshold=None):
        """Extract high-quality isosurface."""
        
        # Auto-detect threshold if needed
        if threshold is None:
            vmin, vmax = self.voxels.min(), self.voxels.max()
            if vmin < 0 and vmax > 0:  # SDF
                threshold = 0.0
            elif vmin >= 0 and vmax <= 1:  # Binary/Prob
                threshold = 0.5
            else:
                threshold = (vmin + vmax) / 2
        
        print(f"VG ISO: Extracting surface at threshold {threshold:.4f}")
        
        # 1. Initial Extraction (Marching Cubes)
        # Use simple MC to get topology
        verts, faces, normals, values = measure.marching_cubes(
            self.voxels, level=threshold, spacing=self.spacing, allow_degenerate=False
        )
        
        # 2. Refine Vertices (Sub-voxel precision)
        # Note: MC output varies in scale depending on spacing.
        # We need voxel coordinates for interpolation.
        # verts are in spatial units (indices * spacing).
        # Convert to voxel coords indices for interpolation
        voxel_coords = verts / np.array(self.spacing)
        
        refined_voxel_coords = self.refine_vertices(voxel_coords, threshold, iterations=5)
        
        # Convert back to spatial units
        refined_webs = refined_voxel_coords * np.array(self.spacing)
        
        # 3. Recompute Normals (High quality gradients)
        _, gradients = self.get_value_and_gradient(refined_voxel_coords)
        # Gradient of scalar field points in direction of increasing value.
        # For SDF (inside < 0), surface normal usually points OUT (increasing distance).
        # For Density (inside > threshold), gradient points IN (increasing density).
        # Voxel2Mesh often outputs occupancy (inside=1), so gradient points IN.
        # Standard mesh normals point OUT.
        # Check convention:
        # If voxels are occupancy (1 inside, 0 outside), gradient points TO CENTER.
        # We want normals pointing OUT. So usually -gradient.
        # However, let Trimesh handle it or check consistency?
        # Let's normalize gradients as normals
        norms = np.linalg.norm(gradients, axis=1, keepdims=True)
        new_normals = np.divide(gradients, norms, out=np.zeros_like(gradients), where=norms>1e-6)
        
        # Heuristic: if majority of corners are 0, then 1 is inside.
        # Gradient points 0->1 (inward). So normal = -gradient.
        # If SDF: -1 inside, +1 outside. Gradient points -1->1 (outward). So normal = gradient.
        
        if self.voxels.mean() < threshold: # Likely occupancy (mostly empty)
             # Higher value is inside? No, lower value (0) is outside.
             if self.voxels.max() > threshold:
                 # Occupancy: 1 is inside. Gradient points 0->1 (In).
                 new_normals = -new_normals
        
        # Create mesh
        mesh = trimesh.Trimesh(vertices=refined_webs, faces=faces, vertex_normals=new_normals)
        
        # Post-Processing: Laplacian Smoothing
        # This removes high-frequency geometric noise and improves visual quality.
        print("VG Post-Processing: Laplacian Mesh Smoothing")
        trimesh.smoothing.filter_laplacian(mesh, iterations=10)
        
        return mesh


def voxels_to_mesh_vg(voxels: np.ndarray, 
                      threshold: float = None,
                      spacing: tuple = (1.0, 1.0, 1.0),
                      sigma: float = 0.5,
                      upsample: int = 2) -> trimesh.Trimesh:
    """
    Wrapper function for Volume Graphics algorithm.
    """
    if threshold is None and voxels.max() <= 1.0001 and voxels.mean() < 0.1:
         # Sparse binary data heuristic:
         # After smoothing, peaks drop. Use lower threshold.
         threshold = 0.2
         print(f"VG Auto-Threshold: Detected sparse data, using threshold={threshold}")

    extractor = VolumeGraphicsISO(voxels, spacing, sigma=sigma, upsample=upsample)
    return extractor.extract_surface(threshold)
