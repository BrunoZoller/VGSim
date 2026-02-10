import os
import torch
import numpy as np
import trimesh
from skimage import measure
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from train_slice_model import SliceSuperResNet, CONFIG

def reconstruct_model(model_path, data_dir, model_name="model_000000", output_path="reconstruction.stl"):
    device = CONFIG['device']
    
    # Load Model
    print(f"Loading model from {model_path}...")
    model = SliceSuperResNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # 3D Volume Container
    # Z-axis resolution = 256 (from input)
    # XY-axis resolution = 1024 (from output)
    volume = np.zeros((256, 1024, 1024), dtype=np.float32) # (z, y, x)
    
    # Iterate slices
    # Input files matching: model_name_ax2_*.png (Z-axis slices)
    # We only need one axis for reconstruction. Z-axis (axis 2) is convenient.
    image_dir = os.path.join(data_dir, "images")
    slice_files = sorted([f for f in os.listdir(image_dir) if f.startswith(f"{model_name}_ax2_")])
    
    if not slice_files:
        print(f"No Z-axis slices found for {model_name}")
        return

    print(f"Predicting {len(slice_files)} slices for {model_name}...")
    
    transform = transforms.ToTensor()
    
    with torch.no_grad():
        for i, fname in enumerate(tqdm(slice_files)):
            # Parse index from filename if needed, but sorted list implies order 000..255
            # filename format: model_000000_ax2_000.png
            
            img_path = os.path.join(image_dir, fname)
            voxel_pil = Image.open(img_path).convert("L")
            
            # Ensure input size
            if voxel_pil.size != (256, 256):
                voxel_pil = voxel_pil.resize((256, 256))
                
            input_tensor = transform(voxel_pil).unsqueeze(0).to(device)
            
            # Predict
            pred_tensor = model(input_tensor)
            pred_np = pred_tensor.squeeze().cpu().numpy() # 1024x1024
            
            # Store in volume
            volume[i, :, :] = pred_np

    print("Extracting vector contours as Path3D (Stacked Slices)...")
    
    # We will collect a list of line segments (N, 2, 3) or just paths
    # Trimesh Path3D expects entities (lines/arcs) and vertices.
    # For simplicity, we'll export a list of 3D polylines to a NPZ file
    # which the visualizer can read and plot as line strips.
    
    all_polylines = []
    
    # Iterate through volume Z-slices
    for z_idx in range(volume.shape[0]):
        # volume is (Z, X, Y) due to stack
        # Actually in main reconstruction loop:
        # volume[i, :, :] = pred_np. pred_np is 1024x1024.
        # My previous point cloud logic: z_coords = indices[:, 0] * 4.0
        # indices was (z, row, col). row=X, col=Y.
        
        slice_img = volume[z_idx, :, :] # (1024, 1024)
        
        # Find contours (lines) at 0.5 threshold
        contours = measure.find_contours(slice_img, 0.5)
        
        # contours is list of (N, 2) arrays.
        # Each row in contour is (row, col) coordinates.
        # row -> x, col -> y (based on our previous logic)
        
        z_val = z_idx * 4.0 # Scale Z
        
        for contour in contours:
            # contour is (row, col).
            rows = contour[:, 0]
            cols = contour[:, 1]
            
            # Map to physical 3D
            # x = row, y = col, z = constant
            
            # Scale to [-0.5, 0.5] unit cube
            x = (rows / 1024.0) - 0.5
            y = (cols / 1024.0) - 0.5
            z = (z_val / 1024.0) - 0.5
            
            polyline = np.column_stack((x, y, np.full_like(x, z)))
            all_polylines.append(polyline)

    if not all_polylines:
        print("No contours found!")
        return
        
    # Save as NPZ
    npz_path = output_path.replace(".stl", "_lines.npz")
    # Store as a list of arrays (object array or individual keys)
    # Using 'lines' key with object array is easiest for variable length
    print(f"Saving {len(all_polylines)} polylines to {npz_path}...")
    np.savez(npz_path, lines=np.array(all_polylines, dtype=object))

    # Optional: Marching Cubes (Keep or Remove?)
    # User specifically wants to avoid MC holes.
    # But let's keep it as .stl output is still useful reference.
    print("Extracting mesh via Marching Cubes (optional)...")
    try:
        verts, faces, normals, values = measure.marching_cubes(volume, level=0.5, spacing=(4.0, 1.0, 1.0))
        
        # Align XYZ: Z(0)*4, X(1), Y(2)
        new_verts = np.column_stack((verts[:, 1], verts[:, 2], verts[:, 0]))
        
        mesh = trimesh.Trimesh(vertices=new_verts, faces=faces, vertex_normals=normals)
        mesh.apply_scale(1.0 / 1024.0)
        mesh.apply_translation([-0.5, -0.5, -0.5]) 
        
        print(f"Saving Mesh to {output_path}...")
        mesh.export(output_path)
        print("Done.")
        
    except Exception as e:
        print(f"Marching cubes failed: {e}")

if __name__ == "__main__":
    reconstruct_model(
        r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI\best_slice_model.pth",
        r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI\data\slice_dataset",
        model_name="model_000003",
        output_path=r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI\reconstructed_model_000003.stl"
    )
