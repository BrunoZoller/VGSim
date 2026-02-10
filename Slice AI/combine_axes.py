"""
Combine reconstructions from all 3 cardinal axes into one cleaner mesh.
Averages the 3 volumes to reduce directional artifacts.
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

from train_slice_model import SliceSuperResNet, CONFIG


def reconstruct_from_axis(model, voxels, axis, device):
    """Reconstruct volume by slicing along specified axis."""
    volume = np.zeros((256, 256, 256), dtype=np.float32)
    transform = transforms.ToTensor()
    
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
    
    return volume


def combine_volumes(volumes, method='average'):
    """Combine multiple volumes."""
    if method == 'average':
        return np.mean(volumes, axis=0)
    elif method == 'max':
        return np.max(volumes, axis=0)
    elif method == 'min':
        return np.min(volumes, axis=0)
    elif method == 'vote':
        # Majority voting (2 out of 3 must agree)
        binary = np.array(volumes) > 0.5
        return (np.sum(binary, axis=0) >= 2).astype(np.float32)
    return volumes[0]


def volume_to_mesh(volume, threshold=0.5):
    """Convert volume to mesh using marching cubes."""
    try:
        verts, faces, _, _ = measure.marching_cubes(volume, level=threshold, spacing=(1.0, 1.0, 1.0))
        verts = verts / np.array(volume.shape) - 0.5
        return trimesh.Trimesh(vertices=verts, faces=faces)
    except Exception as e:
        print(f"Marching cubes failed: {e}")
        return None


def visualize_comparison(original_mesh, single_meshes, combined_mesh, output_path, title):
    """Visualize original, 3 single axes, and combined result."""
    fig = plt.figure(figsize=(24, 5))
    
    meshes = [original_mesh] + single_meshes + [combined_mesh]
    labels = ["Ground Truth", "Axis X", "Axis Y", "Axis Z", "Combined (2/3)"]
    colors = ['lightblue', 'lightgreen', 'salmon', 'lightyellow', 'orchid']
    
    for idx, (mesh, label, color) in enumerate(zip(meshes, labels, colors)):
        ax = fig.add_subplot(1, 5, idx + 1, projection='3d')
        
        if mesh is not None:
            ax.plot_trisurf(
                mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2],
                triangles=mesh.faces, color=color, alpha=0.9, edgecolor='none', shade=True
            )
            ax.set_title(f"{label}\n({len(mesh.faces)} faces)", fontsize=10)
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
    """Process a single model - reconstruct from all axes and combine."""
    print(f"\n{'='*50}")
    print(f"Processing {model_name}")
    print(f"{'='*50}")
    
    # Load voxels and original mesh
    voxels = np.load(os.path.join(gt_dir, model_name, "voxels.npy"))
    original_mesh = trimesh.load(os.path.join(gt_dir, model_name, "mesh.stl"), force='mesh')
    print(f"Loaded voxels: {voxels.shape}")
    
    # Reconstruct from each axis
    volumes = []
    single_meshes = []
    
    for axis in range(3):
        print(f"Reconstructing axis {axis}...")
        vol = reconstruct_from_axis(model_net, voxels, axis, device)
        volumes.append(vol)
        mesh = volume_to_mesh(vol)
        single_meshes.append(mesh)
        if mesh:
            print(f"  Axis {axis}: {len(mesh.faces)} faces")
    
    # Combine volumes and create mesh
    print("Combining volumes (2/3 voting)...")
    combined_vol = combine_volumes(volumes, method='vote')
    combined_mesh = volume_to_mesh(combined_vol, threshold=0.5)
    
    if combined_mesh:
        print(f"Combined mesh: {len(combined_mesh.faces)} faces")
        # Save the combined mesh
        combined_mesh.export(os.path.join(base_dir, f"combined_mesh_{model_name}.stl"))
    
    # Visualize
    output_path = os.path.join(base_dir, f"combined_{model_name}.png")
    visualize_comparison(original_mesh, single_meshes, combined_mesh, output_path, f"Multi-Axis Fusion: {model_name}")
    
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
    
    # Process both models
    for model_name in ["model_000000", "model_000003"]:
        process_model(model_name, model, device, gt_dir, base_dir)
    
    print("\nDone!")
