import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from train_slice_model import SliceSuperResNet, CONFIG

def visualize_raw_slice(model_path, data_dir, model_name="model_000003", slice_idx=111, output_path="raw_slice_output.png"):
    device = CONFIG['device']
    
    # Load Model
    model = SliceSuperResNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # File Path
    # Need to match filename format
    # model_000003_ax2_111.png
    fname = f"{model_name}_ax2_{slice_idx:03d}.png"
    img_path = os.path.join(data_dir, "images", fname)
    
    if not os.path.exists(img_path):
        print(f"File not found: {img_path}")
        return
        
    print(f"Loading {img_path}...")
    voxel_pil = Image.open(img_path).convert("L")
    transform = transforms.ToTensor()
    input_tensor = transform(voxel_pil).unsqueeze(0).to(device)
    
    with torch.no_grad():
        pred_tensor = model(input_tensor)
        pred_np = pred_tensor.squeeze().cpu().numpy() # 1024x1024 raw values (0-1)
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    # 1. Full View
    im1 = axes[0].imshow(pred_np, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title(f"Model Output (1024x1024 Pixels)\n{model_name} Slice {slice_idx}")
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    
    # 2. Zoomed View (to show pixels)
    # Center crop 64x64 pixels around a signal
    # Find bright spot
    y, x = np.unravel_index(np.argmax(pred_np), pred_np.shape)
    radius = 32
    y_min = max(0, y - radius)
    y_max = min(1024, y + radius)
    x_min = max(0, x - radius)
    x_max = min(1024, x + radius)
    
    crop = pred_np[y_min:y_max, x_min:x_max]
    
    im2 = axes[1].imshow(crop, cmap='viridis', vmin=0, vmax=1)
    axes[1].set_title(f"Zoomed In (64x64 Crop)\nShows Probability Pixels (NOT Vectors)")
    
    # Add pixel grid
    # axes[1].grid(which='major', axis='both', linestyle='-', color='white', linewidth=0.5)
    
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved raw slice visualization to {output_path}")

if __name__ == "__main__":
    visualize_raw_slice(
        r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI\best_slice_model.pth",
        r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI\data\slice_dataset",
        model_name="model_000003",
        slice_idx=111,
        output_path=r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI\raw_output_explanation.png"
    )
