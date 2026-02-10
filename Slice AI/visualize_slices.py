import os
import glob
import random
import re
import trimesh
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

def get_mesh_preview(mesh_path, output_res=256):
    try:
        mesh = trimesh.load(mesh_path, force='mesh')
        
        # Simplified for plotting: slice faces if too many
        if len(mesh.faces) > 5000:
            pass # Simplification skipped

        fig = plt.figure(figsize=(2, 2))
        ax = fig.add_subplot(111, projection='3d')
        
        ax.plot_trisurf(
            mesh.vertices[:,0], mesh.vertices[:,1], mesh.vertices[:,2],
            triangles=mesh.faces,
            color='lightgray', alpha=0.9, linewidth=0.1, edgecolor='gray'
        )
        
        ax.axis('off')
        
        # Convert to image
        fig.canvas.draw()
        
        # Extract image from canvas - Handle backends
        try:
            data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        except AttributeError:
            try:
                data = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
                data = data.reshape(fig.canvas.get_width_height()[::-1] + (4,))
                data = data[..., :3]
                img = Image.fromarray(data)
                img = img.resize((output_res, output_res))
                plt.close(fig)
                return img
            except:
                 import io
                 buf = io.BytesIO()
                 plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
                 buf.seek(0)
                 img = Image.open(buf).convert('RGB')
                 img = img.resize((output_res, output_res))
                 plt.close(fig)
                 return img

        data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        plt.close(fig)
        
        img = Image.fromarray(data)
        img = img.resize((output_res, output_res))
        return img
    except Exception as e:
        print(f"Error rendering mesh {mesh_path}: {e}")
        return Image.new("RGB", (output_res, output_res), (200, 200, 200))

def visualize_3_column(data_dir, output_path, num_samples=3):
    image_dir = os.path.join(data_dir, "images")
    mask_dir = os.path.join(data_dir, "masks")
    
    # Needs valid mesh source. 
    # Hardcoded or relative? 
    # We are in: myApproachV2/Slice AI/
    # Data is in: myOwnApproach/data/training_pairs2.3
    # Let's use the same hardcoded source path as generator for now.
    training_data_dir = r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myOwnApproach\data\training_pairs2.3"
    
    all_images = glob.glob(os.path.join(image_dir, "*.png"))
    if not all_images:
        print("No images found!")
        return

    samples = random.sample(all_images, min(len(all_images), num_samples))
    
    # Create figure: N rows, 3 columns
    fig, axes = plt.subplots(len(samples), 3, figsize=(10, 3 * len(samples)))
    if len(samples) == 1:
        axes = [axes]
        
    for i, img_path in enumerate(samples):
        img_name = os.path.basename(img_path)
        match = re.match(r"(model_\d+)_ax(\d)_(\d+)\.png", img_name)
        
        if not match: continue
            
        model_name = match.group(1)
        axis = int(match.group(2))
        slice_idx = int(match.group(3))
        
        mesh_path = os.path.join(training_data_dir, model_name, "mesh.stl")
        
        # 1. 3D Mesh
        mesh_img = get_mesh_preview(mesh_path)
        # Handle axes indexing for Nx3 vs 1x3
        if len(samples) > 1:
            row_axes = axes[i]
        else:
            row_axes = axes[0]
            
        row_axes[0].imshow(mesh_img)
        row_axes[0].set_title(f"3D: {model_name}", fontsize=10)
        row_axes[0].axis('off')
        
        # 2. Mask
        mask_path = os.path.join(mask_dir, img_name)
        if os.path.exists(mask_path):
            mask_img = Image.open(mask_path).convert("L")
            row_axes[1].imshow(mask_img, cmap='gray')
            row_axes[1].set_title(f"Mask (Axis {axis}, Slice {slice_idx})", fontsize=10)
        else:
            row_axes[1].text(0.5, 0.5, "Missing Mask", ha='center')
        row_axes[1].axis('off')
            
        # 3. Voxel Slice
        voxel_img = Image.open(img_path).convert("L")
        row_axes[2].imshow(voxel_img, cmap='gray')
        row_axes[2].set_title(f"Voxel Slice", fontsize=10)
        row_axes[2].axis('off')
        
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved visualization to {output_path}")

if __name__ == "__main__":
    visualize_3_column(
        os.path.join(os.path.dirname(__file__), "data", "slice_dataset"),
        os.path.join(os.path.dirname(__file__), "data_sample_3col.png"),
        num_samples=3
    )
