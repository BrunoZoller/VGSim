import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def visualize_stack(stack_dir, output_path, step=1):
    image_files = sorted([f for f in os.listdir(stack_dir) if f.endswith("_rgba.png")])
    
    # Subsample to avoid clutter?
    # User wants "every slice" but matplotlib will die.
    # Let's try every 2nd slice or step=1 if count is low.
    # We have 39 slices for model_000003 (Wait, only 39? Ah, filtered dataset logic removed empty ones).
    # 39 is manageable.
    
    print(f"Loading {len(image_files)} images...")
    
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Spacing
    # Z-axis ranges 0..255.
    # Slices are filtered, so we need to know their original Z index to place them correctly.
    # Filename format: model_000003_ax2_111_rgba.png -> Z=111
    
    for fname in image_files:
        # Extract Z index
        # fname: model_000003_ax2_111_rgba.png
        # split by _ -> [model, 000003, ax2, 111, rgba.png]
        parts = fname.split('_')
        z_idx = int(parts[3])
        
        path = os.path.join(stack_dir, fname)
        img = Image.open(path)
        img_arr = np.array(img) / 255.0 # (1024, 1024, 4)
        
        # FIX: The lines were White (1,1,1) on White (default) background.
        # Change color to Black (0,0,0) or dark gray for visibility.
        # Alpha channel is at index 3. Preserve it.
        img_arr[..., 0:3] = 0.0 # Set R, G, B to 0 (Black)
        
        # Grid for plane
        # Image coords 0..1024 mapped to -0.5..0.5
        x = np.linspace(-0.5, 0.5, img_arr.shape[1])
        y = np.linspace(-0.5, 0.5, img_arr.shape[0])
        X, Y = np.meshgrid(x, y)
        
        # Z coordinate
        # 0..256 -> -0.5..0.5
        z_pos = (z_idx / 256.0) - 0.5
        Z = np.full_like(X, z_pos)
        
        # Plot surface with facecolors=img
        # Need stride > 1 for performance if 1024x1024 texture!
        # Matplotlib will crash with 1024x1024 texture on 39 planes.
        # Downsample texture for viz
        stride = 8 # 1024/8 = 128x128 texture
        
        ax.plot_surface(X, Y, Z, facecolors=img_arr, rstride=stride, cstride=stride, shade=False)
        
        # Also, swap X/Y to match previous fix if needed?
        # In reconstruction: x=row(1), y=col(2). 
        # Here meshgrid X is cols, Y is rows.
        # So X=cols(y), Y=rows(x). 
        # Matplotlib standard: X, Y, Z.
        # If I want to match valid reconstruction:
        # Reconstruct: x=indices[:,1] (Rows), y=indices[:,2] (Cols).
        # Image array: rows=indices[:,0] (X), cols=indices[:,1] (Y).
        # So Image Rows are X. Image Cols are Y.
        # Grid X (cols) is Y. Grid Y (rows) is X.
        # So plot_surface(Y, X, Z) to swap axes to match logic?
        # Let's try standard first (X, Y, Z) and see.
        

    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_zlim(-0.5, 0.5)
    ax.set_title("Stacked Transparent Slices")
    ax.axis('off')
    
    # View angle
    ax.view_init(elev=30, azim=45)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved stack visualization to {output_path}")

if __name__ == "__main__":
    visualize_stack(
        r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI\data\transparent_stack",
        r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI\stack_visualization.png"
    )
