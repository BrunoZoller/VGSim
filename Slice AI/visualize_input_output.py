"""
Visualize input voxel slices alongside AI predictions for each axis.
Shows input -> AI output comparison for model_000003.
"""
import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt

from train_slice_model import SliceSuperResNet, CONFIG


def predict_slice(model, voxel_slice, device):
    """Run AI prediction on a single slice."""
    transform = transforms.ToTensor()
    
    voxel_img = (voxel_slice * 255).astype(np.uint8)
    voxel_pil = Image.fromarray(voxel_img)
    
    with torch.no_grad():
        input_tensor = transform(voxel_pil).unsqueeze(0).to(device)
        pred_tensor = model(input_tensor)
        pred_np = pred_tensor.squeeze().cpu().numpy()
    
    return pred_np


def visualize_input_vs_output(model_name, model_net, device, gt_dir, output_path, num_slices=6):
    """Create visualization showing input voxel + AI output for each axis."""
    voxels = np.load(os.path.join(gt_dir, model_name, "voxels.npy"))
    print(f"Loaded {model_name}: voxels {voxels.shape}")
    
    slice_positions = np.linspace(64, 192, num_slices).astype(int)
    axis_names = ["X (Axis 0)", "Y (Axis 1)", "Z (Axis 2)"]
    
    # Create figure: 3 rows (axes), num_slices*2 columns (input + output pairs)
    fig, axes = plt.subplots(3, num_slices * 2, figsize=(num_slices * 4, 8))
    
    for axis_idx in range(3):
        for slice_idx, voxel_pos in enumerate(slice_positions):
            # Get voxel slice
            if axis_idx == 0:
                voxel_slice = voxels[voxel_pos, :, :]
            elif axis_idx == 1:
                voxel_slice = voxels[:, voxel_pos, :]
            else:
                voxel_slice = voxels[:, :, voxel_pos]
            
            # Get AI prediction
            if voxel_slice.max() > 0.01:
                ai_output = predict_slice(model_net, voxel_slice, device)
            else:
                ai_output = np.zeros((1024, 1024))
            
            # Display input
            ax_in = axes[axis_idx, slice_idx * 2]
            ax_in.imshow(voxel_slice, cmap='gray', vmin=0, vmax=1)
            ax_in.set_title(f"z={voxel_pos}\nInput", fontsize=8)
            ax_in.axis('off')
            
            # Display AI output
            ax_out = axes[axis_idx, slice_idx * 2 + 1]
            ax_out.imshow(ai_output, cmap='gray', vmin=0, vmax=1)
            ax_out.set_title(f"z={voxel_pos}\nAI Output", fontsize=8)
            ax_out.axis('off')
            
            # Add colored border to distinguish input vs output
            for spine in ax_in.spines.values():
                spine.set_edgecolor('blue')
                spine.set_linewidth(2)
            for spine in ax_out.spines.values():
                spine.set_edgecolor('green')
                spine.set_linewidth(2)
        
        # Add axis label
        axes[axis_idx, 0].set_ylabel(axis_names[axis_idx], fontsize=10, rotation=0, 
                                      ha='right', va='center', labelpad=40)
    
    plt.suptitle(f"Input vs AI Output: {model_name}\n(Blue=Input, Green=AI Output)", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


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
    print(f"Loaded model")
    
    # Visualize model_000003
    output_path = os.path.join(base_dir, "input_vs_output_model_000003.png")
    visualize_input_vs_output("model_000003", model, device, gt_dir, output_path, num_slices=6)
    
    print("\nDone!")
