"""
Contour-Guided Interpolation: Use perpendicular axis predictions to guide 
smooth interpolation between adjacent slices.

The idea:
1. Predict filled slices from all 3 axes
2. For the primary axis (e.g., X), between each pair of adjacent slices,
   sample the Y and Z axis predictions at intermediate positions
3. Use those samples to create smoother volume transitions
"""
import os
import torch
import numpy as np
import trimesh
from skimage import measure
from scipy import ndimage
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

from train_slice_model import SliceSuperResNet, CONFIG


def predict_all_slices(model, voxels, device):
    """Predict filled slices for all 3 axes."""
    transform = transforms.ToTensor()
    volumes = []
    
    for axis in range(3):
        print(f"Predicting axis {axis}...")
        volume = np.zeros((256, 256, 256), dtype=np.float32)
        
        with torch.no_grad():
            for i in range(256):
                if axis == 0:
                    voxel_slice = voxels[i, :, :]
                elif axis == 1:
                    voxel_slice = voxels[:, i, :]
                else:
                    voxel_slice = voxels[:, :, i]
                
                if voxel_slice.max() < 0.01:
                    continue
                
                voxel_img = (voxel_slice * 255).astype(np.uint8)
                voxel_pil = Image.fromarray(voxel_img)
                input_tensor = transform(voxel_pil).unsqueeze(0).to(device)
                
                pred_tensor = model(input_tensor)
                pred_np = pred_tensor.squeeze().cpu().numpy()
                
                pred_pil = Image.fromarray((pred_np * 255).astype(np.uint8))
                pred_256 = pred_pil.resize((256, 256), Image.BILINEAR)
                pred_arr = np.array(pred_256) / 255.0
                
                if axis == 0:
                    volume[i, :, :] = pred_arr
                elif axis == 1:
                    volume[:, i, :] = pred_arr
                else:
                    volume[:, :, i] = pred_arr
        
        volumes.append(volume)
    
    return volumes


def contour_guided_interpolation(volumes, interpolation_factor=4):
    """
    Use perpendicular axis predictions to guide smooth interpolation.
    
    For each axis, instead of just stacking slices:
    1. For positions between slices, sample from perpendicular axis predictions
    2. Blend the primary axis prediction with cross-axis information
    
    interpolation_factor: how many sub-slices to create between each slice
    """
    vol_x, vol_y, vol_z = volumes
    
    # Create higher resolution volume for smoother output
    new_size = 256  # Keep same size, but interpolate content
    result = np.zeros((new_size, new_size, new_size), dtype=np.float32)
    
    print("Performing contour-guided interpolation...")
    
    # For each voxel, combine information from all 3 axes
    # The key insight: at any point (x,y,z), we have 3 predictions:
    # - vol_x[x, y, z] from X-axis slicing (accurate for points on X slices)
    # - vol_y[x, y, z] from Y-axis slicing (accurate for points on Y slices)  
    # - vol_z[x, y, z] from Z-axis slicing (accurate for points on Z slices)
    
    # For points BETWEEN slices of axis X, use Y and Z predictions to guide
    # This is done by weighting based on distance from actual slice positions
    
    for x in range(new_size):
        for y in range(new_size):
            for z in range(new_size):
                # Distance to nearest slice in each axis (normalized 0-1)
                # Closer to a slice = more confident in that axis's prediction
                dx = abs((x % 1) - 0.5) * 2 if x < 255 else 0  # Distance from slice center
                dy = abs((y % 1) - 0.5) * 2 if y < 255 else 0
                dz = abs((z % 1) - 0.5) * 2 if z < 255 else 0
                
                # Weight each axis based on confidence
                # Primary axis gets higher weight when on its slice positions
                wx = 1.0 - dx * 0.3  # X-axis weight
                wy = 1.0 - dy * 0.3  # Y-axis weight
                wz = 1.0 - dz * 0.3  # Z-axis weight
                
                # Normalize weights
                total_w = wx + wy + wz
                wx, wy, wz = wx/total_w, wy/total_w, wz/total_w
                
                # Weighted average of predictions from all 3 axes
                result[x, y, z] = (
                    wx * vol_x[x, y, z] +
                    wy * vol_y[x, y, z] +
                    wz * vol_z[x, y, z]
                )
    
    return result


def contour_guided_fast(volumes):
    """
    Fast version using vectorized operations.
    Uses soft blending of axis predictions based on local gradient information.
    """
    vol_x, vol_y, vol_z = volumes
    
    print("Fast contour-guided interpolation...")
    
    # Compute gradients along each axis - high gradient = on a boundary
    grad_x = np.abs(np.gradient(vol_x, axis=0))
    grad_y = np.abs(np.gradient(vol_y, axis=1))
    grad_z = np.abs(np.gradient(vol_z, axis=2))
    
    # Higher gradient = more important for defining the surface
    # Use gradient magnitude as weighting
    eps = 1e-6
    wx = grad_x + eps
    wy = grad_y + eps
    wz = grad_z + eps
    
    # Normalize
    total = wx + wy + wz
    wx, wy, wz = wx / total, wy / total, wz / total
    
    # Weighted combination
    result = wx * vol_x + wy * vol_y + wz * vol_z
    
    return result


def contour_guided_smooth(volumes):
    """
    Smooth version: Apply gaussian smoothing along each axis before combining.
    This creates smoother transitions between slices.
    """
    vol_x, vol_y, vol_z = volumes
    
    print("Smooth contour-guided interpolation...")
    
    # Smooth each volume along its slicing direction
    sigma = 1.5
    vol_x_smooth = ndimage.gaussian_filter1d(vol_x, sigma=sigma, axis=0)
    vol_y_smooth = ndimage.gaussian_filter1d(vol_y, sigma=sigma, axis=1)
    vol_z_smooth = ndimage.gaussian_filter1d(vol_z, sigma=sigma, axis=2)
    
    # Combine using averaging (smoothed reduces stair-stepping)
    result = (vol_x_smooth + vol_y_smooth + vol_z_smooth) / 3.0
    
    return result


def main():
    base_dir = r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI"
    gt_dir = r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myOwnApproach\data\training_pairs2.3"
    model_path = os.path.join(base_dir, "best_filled_slice_model_v2.pth")
    
    device = CONFIG['device']
    print(f"Using device: {device}")
    
    # Load model
    model = SliceSuperResNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Load data
    model_name = "model_000003"
    voxels = np.load(os.path.join(gt_dir, model_name, "voxels.npy"))
    original_mesh = trimesh.load(os.path.join(gt_dir, model_name, "mesh.stl"), force='mesh')
    print(f"Loaded {model_name}")
    
    # Predict all axes
    volumes = predict_all_slices(model, voxels, device)
    
    # Try different interpolation methods
    print("\n--- Method 1: Gradient-Weighted ---")
    result_gradient = contour_guided_fast(volumes)
    
    print("\n--- Method 2: Smoothed ---")
    result_smooth = contour_guided_smooth(volumes)
    
    print("\n--- Method 3: Simple Average ---")
    result_avg = np.mean(volumes, axis=0)
    
    # Extract meshes
    meshes = {}
    for name, vol in [("Gradient-Weighted", result_gradient), 
                       ("Smoothed", result_smooth),
                       ("Simple Avg", result_avg)]:
        try:
            verts, faces, _, _ = measure.marching_cubes(vol, level=0.5)
            verts = verts / 256 - 0.5
            meshes[name] = trimesh.Trimesh(vertices=verts, faces=faces)
            print(f"{name}: {len(meshes[name].faces)} faces")
        except:
            meshes[name] = None
            print(f"{name}: Failed")
    
    # Visualize
    fig = plt.figure(figsize=(20, 5))
    
    all_meshes = [original_mesh, meshes["Gradient-Weighted"], meshes["Smoothed"], meshes["Simple Avg"]]
    titles = ["Ground Truth", "Gradient-Weighted", "Smoothed", "Simple Avg"]
    colors = ['lightblue', 'orchid', 'lightgreen', 'salmon']
    
    for idx, (mesh, title, color) in enumerate(zip(all_meshes, titles, colors)):
        ax = fig.add_subplot(1, 4, idx + 1, projection='3d')
        if mesh is not None:
            ax.plot_trisurf(mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2],
                           triangles=mesh.faces, color=color, alpha=0.9, edgecolor='none', shade=True)
            ax.set_title(f"{title}\n({len(mesh.faces)} faces)")
        ax.axis('off')
        ax.view_init(elev=20, azim=45)
    
    plt.suptitle(f"Contour-Guided Interpolation: {model_name}", fontsize=14)
    plt.tight_layout()
    output_path = os.path.join(base_dir, "contour_guided_comparison.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
