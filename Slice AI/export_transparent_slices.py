import os
import torch
import numpy as np
import shutil
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from train_slice_model import SliceSuperResNet, CONFIG

def export_transparent_slices(model_path, data_dir, model_name="model_000003", output_dir="stacked_slices_png"):
    device = CONFIG['device']
    
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    
    # Load Model
    print(f"Loading model from {model_path}...")
    model = SliceSuperResNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Find input slice files
    # We want AXIS 2 (Z-axis) for nice stacking
    image_dir = os.path.join(data_dir, "images")
    slice_files = sorted([f for f in os.listdir(image_dir) if f.startswith(f"{model_name}_ax2_")])
    
    if not slice_files:
        print(f"No Z-axis slices found for {model_name}")
        return

    print(f"Processing {len(slice_files)} slices...")
    transform = transforms.ToTensor()
    
    with torch.no_grad():
        for fname in tqdm(slice_files):
            # Load Input
            img_path = os.path.join(image_dir, fname)
            voxel_pil = Image.open(img_path).convert("L")
            
            # Ensure input size
            if voxel_pil.size != (256, 256):
                 voxel_pil = voxel_pil.resize((256, 256))
            
            input_tensor = transform(voxel_pil).unsqueeze(0).to(device)
            
            # Predict
            pred_tensor = model(input_tensor)
            pred_np = pred_tensor.squeeze().cpu().numpy() # 1024x1024, 0-1
            
            # Convert to RGBA
            # Color: White (255, 255, 255)
            # Alpha: Prediction * 255
            
            alpha = (pred_np * 255).astype(np.uint8)
            
            # Create White Image
            white = np.full((1024, 1024), 255, dtype=np.uint8)
            
            # Merge
            # (H, W, 4)
            rgba = np.dstack((white, white, white, alpha))
            
            # Save
            out_name = fname.replace(".png", "_rgba.png")
            out_path = os.path.join(output_dir, out_name)
            
            Image.fromarray(rgba, 'RGBA').save(out_path)

    print(f"Exported {len(slice_files)} transparent slices to {output_dir}")

if __name__ == "__main__":
    export_transparent_slices(
        r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI\best_slice_model.pth",
        r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI\data\slice_dataset",
        model_name="model_000003",
        output_dir=r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI\data\transparent_stack"
    )
