"""
Run simple average reconstruction on multiple models.
"""
import os
import glob
import torch
import numpy as np
import trimesh
from skimage import measure
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt

from train_slice_model import SliceSuperResNet, CONFIG


def process_model(model_dir, model_net, device, transform):
    """Process a single model with simple averaging."""
    model_name = os.path.basename(model_dir)
    
    voxels = np.load(os.path.join(model_dir, "voxels.npy"))
    original_mesh = trimesh.load(os.path.join(model_dir, "mesh.stl"), force='mesh')
    
    # Predict all 3 axes
    volumes = []
    for axis in range(3):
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
                pred_tensor = model_net(input_tensor)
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
    
    # Simple average
    averaged = np.mean(volumes, axis=0)
    
    try:
        verts, faces, _, _ = measure.marching_cubes(averaged, level=0.5)
        verts = verts / 256 - 0.5
        recon_mesh = trimesh.Trimesh(vertices=verts, faces=faces)
        return model_name, original_mesh, recon_mesh
    except Exception as e:
        print(f"  Failed: {e}")
        return model_name, original_mesh, None


def main():
    base_dir = r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI"
    gt_dir = r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myOwnApproach\data\training_pairs2.3"
    model_path = os.path.join(base_dir, "best_filled_slice_model_v2.pth")
    
    device = CONFIG['device']
    print(f"Using device: {device}")
    
    model = SliceSuperResNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    transform = transforms.ToTensor()
    
    # Get models - first 12
    model_dirs = sorted(glob.glob(os.path.join(gt_dir, "model_*")))[:12]
    print(f"Processing {len(model_dirs)} models...")
    
    results = []
    for model_dir in model_dirs:
        model_name = os.path.basename(model_dir)
        print(f"\n{model_name}...")
        result = process_model(model_dir, model, device, transform)
        if result[2] is not None:
            results.append(result)
            print(f"  GT: {len(result[1].faces)}, Recon: {len(result[2].faces)}")
    
    # Visualize grid
    n_models = len(results)
    fig = plt.figure(figsize=(24, 12))
    
    for idx, (name, gt_mesh, recon_mesh) in enumerate(results):
        # Ground truth
        ax1 = fig.add_subplot(3, 8, idx * 2 + 1, projection='3d')
        ax1.plot_trisurf(gt_mesh.vertices[:, 0], gt_mesh.vertices[:, 1], gt_mesh.vertices[:, 2],
                         triangles=gt_mesh.faces, color='lightblue', alpha=0.9, edgecolor='none', shade=True)
        ax1.set_title(f"GT\n{len(gt_mesh.faces)}", fontsize=7)
        ax1.axis('off')
        ax1.view_init(elev=20, azim=45)
        
        # Reconstruction
        ax2 = fig.add_subplot(3, 8, idx * 2 + 2, projection='3d')
        ax2.plot_trisurf(recon_mesh.vertices[:, 0], recon_mesh.vertices[:, 1], recon_mesh.vertices[:, 2],
                         triangles=recon_mesh.faces, color='orchid', alpha=0.9, edgecolor='none', shade=True)
        ax2.set_title(f"Recon\n{len(recon_mesh.faces)}", fontsize=7)
        ax2.axis('off')
        ax2.view_init(elev=20, azim=45)
    
    plt.suptitle("Simple Average Reconstruction - 12 Models (GT | Recon)", fontsize=12)
    plt.tight_layout()
    output_path = os.path.join(base_dir, "multi_model_avg_results.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
