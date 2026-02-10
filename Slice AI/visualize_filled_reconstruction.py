"""
Visualize filled slice reconstruction as a 3D volume.
Uses the trained filled model to predict slices and stacks them into a volume.
"""
import os
import torch
import numpy as np
import trimesh
from skimage import measure
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from train_slice_model import SliceSuperResNet, CONFIG


def reconstruct_filled_volume(model_path, gt_dir, model_name="model_000003"):
    """Reconstruct a 3D volume from AI-predicted filled slices using original voxels."""
    device = CONFIG['device']
    
    # Load Model
    print(f"Loading model from {model_path}...")
    model = SliceSuperResNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Load original voxel data
    voxel_path = os.path.join(gt_dir, model_name, "voxels.npy")
    if not os.path.exists(voxel_path):
        print(f"Voxels not found: {voxel_path}")
        return None
    
    voxels = np.load(voxel_path)  # Shape (256, 256, 256)
    print(f"Loaded voxels: {voxels.shape}")
    
    # Volume container: predict 256 slices along Z-axis
    volume = np.zeros((256, 256, 256), dtype=np.float32)
    
    transform = transforms.ToTensor()
    
    print(f"Predicting 256 slices along axis 0...")
    with torch.no_grad():
        for z in tqdm(range(256)):
            # Get slice from voxel data (axis 0 = first dimension)
            voxel_slice = voxels[z, :, :]  # (256, 256) - slice along axis 0
            
            # Skip empty slices
            if voxel_slice.max() < 0.01:
                continue
                
            # Convert to image format
            voxel_img = (voxel_slice * 255).astype(np.uint8)
            voxel_pil = Image.fromarray(voxel_img)
            
            input_tensor = transform(voxel_pil).unsqueeze(0).to(device)
            
            # Predict 1024×1024 filled slice
            pred_tensor = model(input_tensor)
            pred_np = pred_tensor.squeeze().cpu().numpy()
            
            # Downsample to 256×256 for volume
            pred_pil = Image.fromarray((pred_np * 255).astype(np.uint8))
            pred_256 = pred_pil.resize((256, 256), Image.BILINEAR)
            volume[z, :, :] = np.array(pred_256) / 255.0
    
    print(f"Volume shape: {volume.shape}, non-zero voxels: {(volume > 0.5).sum()}")
    
    return volume


def visualize_volume_slices(volume, output_path, num_slices=9):
    """Visualize selected slices from the reconstructed volume."""
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    
    z_indices = np.linspace(0, volume.shape[0]-1, num_slices, dtype=int)
    
    for idx, ax in enumerate(axes.flat):
        z = z_indices[idx]
        ax.imshow(volume[z], cmap='gray', vmin=0, vmax=1)
        ax.set_title(f"Z = {z}")
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved slice visualization to {output_path}")
    plt.close()


def extract_mesh_from_volume(volume, output_stl_path):
    """Extract mesh from volume using marching cubes."""
    print("Extracting mesh via Marching Cubes...")
    
    try:
        # Marching cubes at 0.5 threshold
        verts, faces, normals, values = measure.marching_cubes(
            volume, 
            level=0.5,
            spacing=(1.0, 1.0, 1.0)
        )
        
        # Normalize to unit cube centered at origin
        verts = verts / np.array(volume.shape) - 0.5
        
        mesh = trimesh.Trimesh(vertices=verts, faces=faces)
        
        print(f"Extracted mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
        
        mesh.export(output_stl_path)
        print(f"Saved mesh to {output_stl_path}")
        
        return mesh
    except Exception as e:
        print(f"Marching cubes failed: {e}")
        return None


def visualize_comparison(original_path, reconstructed_path, output_image_path):
    """Create side-by-side comparison of original mesh and reconstructed mesh."""
    orig = trimesh.load(original_path, force='mesh')
    recon = trimesh.load(reconstructed_path, force='mesh')
    
    fig = plt.figure(figsize=(14, 6))
    
    # Original mesh
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot_trisurf(
        orig.vertices[:, 0], orig.vertices[:, 1], orig.vertices[:, 2],
        triangles=orig.faces, color='lightblue', alpha=0.8, edgecolor='none'
    )
    ax1.set_title(f"Ground Truth\n({len(orig.faces)} faces)")
    ax1.axis('off')
    
    # Reconstructed mesh
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.plot_trisurf(
        recon.vertices[:, 0], recon.vertices[:, 1], recon.vertices[:, 2],
        triangles=recon.faces, color='lightgreen', alpha=0.8, edgecolor='none'
    )
    ax2.set_title(f"AI Reconstructed\n({len(recon.faces)} faces)")
    ax2.axis('off')
    
    # Match view angles
    for ax in [ax1, ax2]:
        ax.view_init(elev=20, azim=45)
    
    plt.tight_layout()
    plt.savefig(output_image_path, dpi=150)
    print(f"Saved comparison to {output_image_path}")
    plt.close()


if __name__ == "__main__":
    base_dir = r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI"
    data_dir = os.path.join(base_dir, "data", "slice_dataset_filled")
    gt_dir = r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myOwnApproach\data\training_pairs2.3"
    
    model_name = "model_000000"
    
    # Paths
    model_path = os.path.join(base_dir, "best_filled_slice_model.pth")  # Original v1
    slices_output = os.path.join(base_dir, f"filled_slices_{model_name}_v1.png")
    mesh_output = os.path.join(base_dir, f"filled_reconstruction_{model_name}_v1.stl")
    comparison_output = os.path.join(base_dir, f"filled_comparison_{model_name}_v1.png")
    original_mesh = os.path.join(gt_dir, model_name, "mesh.stl")
    
    # Reconstruct volume from original voxels
    volume = reconstruct_filled_volume(model_path, gt_dir, model_name)
    
    if volume is not None:
        # Visualize slices
        visualize_volume_slices(volume, slices_output)
        
        # Extract mesh
        mesh = extract_mesh_from_volume(volume, mesh_output)
        
        if mesh is not None:
            # Compare with ground truth
            visualize_comparison(original_mesh, mesh_output, comparison_output)
