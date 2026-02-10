"""
Visualize input voxel slices alongside ground truth mesh slices for each axis.
Shows why different axes produce different reconstructions.
"""
import os
import numpy as np
import trimesh
from PIL import Image
import matplotlib.pyplot as plt


def get_mesh_slice_mask(mesh, axis, position, resolution=256):
    """Get a binary mask of where the mesh intersects a plane."""
    # Create plane
    origin = [0, 0, 0]
    normal = [0, 0, 0]
    origin[axis] = position
    normal[axis] = 1.0
    
    try:
        # Get cross section
        section = mesh.section(plane_origin=origin, plane_normal=normal)
        if section is None:
            return np.zeros((resolution, resolution), dtype=np.uint8)
        
        # Get 2D projection
        path_2d, transform = section.to_planar()
        
        # Rasterize to image
        mask = np.zeros((resolution, resolution), dtype=np.uint8)
        
        # Get the path vertices and fill
        for entity in path_2d.entities:
            points = path_2d.vertices[entity.points]
            # Scale points to image coordinates
            # Mesh is centered at 0, ranges roughly -0.5 to 0.5
            img_points = ((points + 0.5) * resolution).astype(int)
            img_points = np.clip(img_points, 0, resolution - 1)
            
            # Draw lines
            from PIL import ImageDraw
            img = Image.new('L', (resolution, resolution), 0)
            draw = ImageDraw.Draw(img)
            pts = [(p[0], resolution - 1 - p[1]) for p in img_points]  # Flip Y
            if len(pts) >= 2:
                # Draw polygon if closed, otherwise lines
                draw.line(pts + [pts[0]], fill=255, width=2)
            mask = np.maximum(mask, np.array(img))
        
        return mask
    except Exception as e:
        return np.zeros((resolution, resolution), dtype=np.uint8)


def visualize_axis_slices(model_name, gt_dir, output_path, num_slices=8):
    """Create visualization showing voxel and mesh slices for each axis."""
    # Load data
    voxels = np.load(os.path.join(gt_dir, model_name, "voxels.npy"))
    mesh = trimesh.load(os.path.join(gt_dir, model_name, "mesh.stl"), force='mesh')
    
    # Center and normalize mesh for slicing
    mesh.vertices = mesh.vertices - mesh.bounds.mean(axis=0)
    scale = np.ptp(mesh.bounds, axis=0).max()
    mesh.vertices = mesh.vertices / scale
    
    print(f"Loaded {model_name}: voxels {voxels.shape}, mesh {len(mesh.faces)} faces")
    print(f"Mesh bounds: {mesh.bounds}")
    
    # Slice positions (evenly spaced through volume)
    slice_positions = np.linspace(32, 224, num_slices).astype(int)
    mesh_positions = np.linspace(-0.4, 0.4, num_slices)
    
    axis_names = ["X (Axis 0)", "Y (Axis 1)", "Z (Axis 2)"]
    
    # Create figure: 3 rows (one per axis), num_slices columns
    fig, axes = plt.subplots(3, num_slices, figsize=(num_slices * 2.5, 8))
    
    for axis_idx in range(3):
        total_content = 0
        for slice_idx, (voxel_pos, mesh_pos) in enumerate(zip(slice_positions, mesh_positions)):
            ax = axes[axis_idx, slice_idx]
            
            # Get voxel slice
            if axis_idx == 0:
                voxel_slice = voxels[voxel_pos, :, :]
            elif axis_idx == 1:
                voxel_slice = voxels[:, voxel_pos, :]
            else:
                voxel_slice = voxels[:, :, voxel_pos]
            
            # Count non-zero content
            content = (voxel_slice > 0.1).sum()
            total_content += content
            
            # Display voxel slice
            ax.imshow(voxel_slice, cmap='gray', vmin=0, vmax=1)
            
            # Add slice position as title
            ax.set_title(f"z={voxel_pos}\n({content:.0f} px)", fontsize=8)
            ax.axis('off')
        
        # Add axis label on the left
        axes[axis_idx, 0].set_ylabel(f"{axis_names[axis_idx]}\n(Total: {total_content:.0f} px)", 
                                      fontsize=10, rotation=0, ha='right', va='center')
    
    plt.suptitle(f"Voxel Slices Across All 3 Axes: {model_name}\n(More content = better reconstruction)", 
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()


if __name__ == "__main__":
    base_dir = r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI"
    gt_dir = r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myOwnApproach\data\training_pairs2.3"
    
    # Visualize model_000003
    output_path = os.path.join(base_dir, "axis_slices_model_000003.png")
    visualize_axis_slices("model_000003", gt_dir, output_path, num_slices=8)
    
    print("\nDone!")
