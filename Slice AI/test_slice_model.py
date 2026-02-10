import os
import torch
import glob
import random
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from train_slice_model import SliceSuperResNet, CONFIG

def visualize_inference(model_path, data_dir, output_path, num_samples=5):
    device = CONFIG['device']
    
    # Load Model
    model = SliceSuperResNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Random Samples
    image_dir = os.path.join(data_dir, "images")
    mask_dir = os.path.join(data_dir, "masks")
    all_files = glob.glob(os.path.join(image_dir, "*.png"))
    samples = random.sample(all_files, num_samples)
    
    transform = transforms.ToTensor()
    
    # Plot
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    
    with torch.no_grad():
        for i, img_path in enumerate(samples):
            # Load Input
            img_name = os.path.basename(img_path)
            voxel_pil = Image.open(img_path).convert("L")
            voxel_tensor = transform(voxel_pil).unsqueeze(0).to(device)
            
            # Predict
            pred_tensor = model(voxel_tensor)
            pred_np = pred_tensor.squeeze().cpu().numpy()
            
            # Ground Truth
            mask_path = os.path.join(mask_dir, img_name)
            if os.path.exists(mask_path):
                mask_pil = Image.open(mask_path).convert("L")
            else:
                mask_pil = Image.new("L", (1024, 1024), 0)
            
            # Display
            # 1. Input Voxel
            axes[i][0].imshow(voxel_pil, cmap='gray')
            axes[i][0].set_title("Input Voxel (256x256)")
            axes[i][0].axis('off')
            
            # 2. Prediction
            axes[i][1].imshow(pred_np, cmap='gray')
            axes[i][1].set_title("AI Prediction (1024x1024)")
            axes[i][1].axis('off')
            
            # 3. Ground Truth
            axes[i][2].imshow(mask_pil, cmap='gray')
            axes[i][2].set_title("Ground Truth (1024x1024)")
            axes[i][2].axis('off')
            
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved inference results to {output_path}")

if __name__ == "__main__":
    visualize_inference(
        r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI\best_slice_model.pth",
        r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI\data\slice_dataset",
        r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI\inference_results.png"
    )
