"""
Visualize reconstructions from all 3 cardinal axes (X, Y, Z) side by side with original mesh.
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


def reconstruct_from_axis(model, voxels, axis, device):
    """Reconstruct volume by slicing along specified axis."""
    volume = np.zeros((256, 256, 256), dtype=np.float32)
    transform = transforms.ToTensor()
    
    with torch.no_grad():
        for i in range(256):
            # Get slice along axis
            if axis == 0:
                voxel_slice = voxels[i, :, :]
            elif axis == 1:
                voxel_slice = voxels[:, i, :]
            else:  # axis == 2
                voxel_slice = voxels[:, :, i]
            
            # Skip empty slices
            if voxel_slice.max() < 0.01:
                continue
            
            # Convert to image
            voxel_img = (voxel_slice * 255).astype(np.uint8)
            voxel_pil = Image.fromarray(voxel_img)
            
            input_tensor = transform(voxel_pil).unsqueeze(0).to(device)
            
            # Predict
            pred_tensor = model(input_tensor)
            pred_np = pred_tensor.squeeze().cpu().numpy()
            
            # Downsample to 256x256
            pred_pil = Image.fromarray((pred_np * 255).astype(np.uint8))
            pred_256 = pred_pil.resize((256, 256), Image.BILINEAR)
            pred_arr = np.array(pred_256) / 255.0
            
            # Put back into volume
            if axis == 0:
                volume[i, :, :] = pred_arr
            elif axis == 1:
                volume[:, i, :] = pred_arr
            else:
                volume[:, :, i] = pred_arr
    
    return volume


def volume_to_mesh(volume, threshold=0.5):
    """Convert volume to mesh using marching cubes."""
    try:
        verts, faces, _, _ = measure.marching_cubes(volume, level=threshold, spacing=(1.0, 1.0, 1.0))
        verts = verts / np.array(volume.shape) - 0.5
        return trimesh.Trimesh(vertices=verts, faces=faces)
    except:
        return None


def visualize_4_meshes(original_mesh, meshes, axis_names, output_path, title):
    """Visualize original + 3 axis reconstructions."""
    fig = plt.figure(figsize=(20, 5))
    
    all_meshes = [original_mesh] + meshes
    labels = ["Ground Truth"] + [f"Axis {n}" for n in axis_names]
    colors = ['lightblue', 'lightgreen', 'salmon', 'lightyellow']
    
    for idx, (mesh, label, color) in enumerate(zip(all_meshes, labels, colors)):
        ax = fig.add_subplot(1, 4, idx + 1, projection='3d')
        
        if mesh is not None:
            ax.plot_trisurf(
                mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2],
                triangles=mesh.faces, color=color, alpha=0.9, edgecolor='none', shade=True
            )
            ax.set_title(f"{label}\n({len(mesh.faces)} faces)")
        else:
            ax.set_title(f"{label}\n(Failed)")
        
        ax.axis('off')
        ax.view_init(elev=20, azim=45)
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


def process_model(model_name, model_net, device, gt_dir, base_dir):
    """Process a single model - reconstruct from all 3 axes."""
    print(f"\n{'='*50}")
    print(f"Processing {model_name}")
    print(f"{'='*50}")
    
    # Load voxels
    voxel_path = os.path.join(gt_dir, model_name, "voxels.npy")
    voxels = np.load(voxel_path)
    print(f"Loaded voxels: {voxels.shape}")
    
    # Load original mesh
    mesh_path = os.path.join(gt_dir, model_name, "mesh.stl")
    original_mesh = trimesh.load(mesh_path, force='mesh')
    
    # Reconstruct from each axis
    meshes = []
    axis_names = ["X (axis 0)", "Y (axis 1)", "Z (axis 2)"]
    
    for axis in range(3):
        print(f"Reconstructing axis {axis}...")
        volume = reconstruct_from_axis(model_net, voxels, axis, device)
        print(f"  Volume non-zero: {(volume > 0.5).sum()}")
        
        mesh = volume_to_mesh(volume, threshold=0.5)
        if mesh:
            print(f"  Mesh: {len(mesh.faces)} faces")
        meshes.append(mesh)
    
    # Visualize
    output_path = os.path.join(base_dir, f"all_axes_{model_name}.png")
    visualize_4_meshes(original_mesh, meshes, axis_names, output_path, f"Reconstruction: {model_name}")
    
    return output_path


if __name__ == "__main__":
    base_dir = r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI"
    gt_dir = r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myOwnApproach\data\training_pairs2.3"
    model_path = os.path.join(base_dir, "best_filled_slice_model_v2.pth")
    
    device = CONFIG['device']
    print(f"Using device: {device}")
    
    # Load model
    model = SliceSuperResNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"Loaded model from {model_path}")
    
    # Process both models
    for model_name in ["model_000003"]:
        process_model(model_name, model, device, gt_dir, base_dir)
    
    print("\nDone!")
