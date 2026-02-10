import os
import glob
import json
import numpy as np
import trimesh
import argparse
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from tqdm import tqdm
import matplotlib.pyplot as plt

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def normalize_to_byte(arr):
    """Normalize array to 0-255 uint8."""
    if arr.max() == arr.min():
        return np.zeros_like(arr, dtype=np.uint8)
    arr = (arr - arr.min()) / (arr.max() - arr.min())
    return (arr * 255).astype(np.uint8)

def process_model(model_path, output_dir, debug=False):
    model_name = os.path.basename(model_path)
    
    # Load files
    voxel_path = os.path.join(model_path, "voxels.npy")
    mesh_path = os.path.join(model_path, "mesh.stl")
    
    if not os.path.exists(voxel_path) or not os.path.exists(mesh_path):
        print(f"Skipping {model_name}: missing files")
        return

    voxels = np.load(voxel_path) # Shape (256, 256, 256) assumed
    mesh = trimesh.load(mesh_path, force='mesh')
    
    # Verify shape
    if voxels.shape != (256, 256, 256):
        print(f"Skipping {model_name}: voxels shape {voxels.shape} != (256, 256, 256)")
        return

    # Directories
    slice_img_dir = os.path.join(output_dir, "images")
    slice_mask_dir = os.path.join(output_dir, "masks")
    vis_dir = os.path.join(output_dir, "vis") if debug else None
    
    ensure_dir(slice_img_dir)
    ensure_dir(slice_mask_dir)
    if debug: ensure_dir(vis_dir)

    # Process all 3 axes
    # Axes: 0=X, 1=Y, 2=Z
    axes_configs = [
        {'axis': 0, 'normal': [1, 0, 0], 'name': 'x'},
        {'axis': 1, 'normal': [0, 1, 0], 'name': 'y'},
        {'axis': 2, 'normal': [0, 0, 1], 'name': 'z'}
    ]
    
    resolution = 256
    mask_resolution = 1024 # User Request: 4x resolution for masks
    pitch = 1.0 / resolution
    
    for config in axes_configs:
        axis = config['axis']
        normal = config['normal']
        axis_name = config['name']
        
        for i in range(resolution):
            # Coordinate of the plane
            coord = -0.5 + (i + 0.5) * pitch
            plane_origin = [0, 0, 0]
            plane_origin[axis] = coord
            
            # 1. Get Voxel Slice
            if axis == 0:
                v_slice = voxels[i, :, :]
            elif axis == 1:
                v_slice = voxels[:, i, :]
            else:
                v_slice = voxels[:, :, i]
            
            # Convert to image (0-255)
            v_img_arr = (v_slice * 255).astype(np.uint8)
            
            # Filter empty slices
            if np.max(v_img_arr) == 0:
                continue
            
            # 2. Get Mesh Mask
            if axis == 0: # Slice X. Voxel[y, z]. Image(z, y).
                col_axis, row_axis = 2, 1
            elif axis == 1: # Slice Y. Voxel[x, z]. Image(z, x).
                col_axis, row_axis = 2, 0
            elif axis == 2: # Slice Z. Voxel[x, y]. Image(y, x).
                col_axis, row_axis = 1, 0
            
            mask_img = Image.new('L', (mask_resolution, mask_resolution), 0)
            draw = ImageDraw.Draw(mask_img)

            # Get section
            try:
                section = mesh.section(plane_origin=plane_origin, plane_normal=normal)
            except:
                section = None
            
            if section:
                # Path3D doesn't support polygons_closed directly.
                # convert to planar (local 2D) then transform back to 3D.
                try:
                    slice_2d, to_3d = section.to_planar()
                    
                    # User Request 2: Outline only.
                    # Also handles open meshes (broken loops) which prevented masks before.
                    # We iterate entities (lines) directly.
                    for entity in slice_2d.entities:
                        # entity.points are indices into slice_2d.vertices
                        # We might have Line or DiscreteCurve
                        if not hasattr(entity, 'points'): continue
                        
                        # Get indices of vertices for this entity
                        # entity.points is (N, ) or (N, 2) ? usually discrete lines.
                        # For Line entity, points is valid.
                        
                        # Trimesh Path2D entities usually reference vertices.
                        # Let's get the 2D vertices path
                        discrete = entity.discrete(slice_2d.vertices)
                        # discrete is (M, 2) array of points in order
                        
                        # Transform back to 3D
                        discrete_3d = trimesh.transformations.transform_points(
                            np.column_stack((discrete, np.zeros(len(discrete)))), 
                            to_3d
                        )
                        
                        # Project to pixels
                        # Use mask_resolution (1024)
                        cols = (discrete_3d[:, col_axis] + 0.5) * mask_resolution
                        rows = (discrete_3d[:, row_axis] + 0.5) * mask_resolution
                        
                        # Draw lines
                        pts = list(zip(cols, rows))
                        draw.line(pts, fill=255, width=1) # 1px line at 1024 res is very thin. Maybe 2px? Let's stick to 1 for precision.

                except Exception as e:
                    # print(f"Error slicing: {e}")
                    pass

            
            # debug visualization
            if debug and i == 128:
                v_pil = Image.fromarray(v_img_arr)
                vis = Image.blend(v_pil.convert("RGB"), mask_img.convert("RGB"), 0.5)
                vis.save(os.path.join(vis_dir, f"{model_name}_axis{axis}_slice128.png"))
                
            # Save final pairs
            fname = f"{model_name}_ax{axis}_{i:03d}.png"
            Image.fromarray(v_img_arr).save(os.path.join(slice_img_dir, fname))
            mask_img.save(os.path.join(slice_mask_dir, fname))

def main():
    parser = argparse.ArgumentParser()
    # Updated paths for new location
    # Assumes valid absolute path for source
    parser.add_argument("--data_dir", default=r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myOwnApproach\data\training_pairs2.3")
    # Output relative to current script in Slice AI folder
    parser.add_argument("--output_dir", default=os.path.join(os.path.dirname(__file__), "data", "slice_dataset"))
    parser.add_argument("--limit", type=int, default=None, help="Limit number of models to process")
    parser.add_argument("--debug", action="store_true", help="Save visualization debugging images")
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    
    # List subdirectories
    model_dirs = sorted([d for d in glob.glob(os.path.join(args.data_dir, "model_*")) if os.path.isdir(d)])
    
    if args.limit:
        model_dirs = model_dirs[:args.limit]
        
    print(f"Processing {len(model_dirs)} models...")
    print(f"Output: {args.output_dir}")
    
    for m_dir in tqdm(model_dirs):
        process_model(m_dir, args.output_dir, debug=args.debug)

if __name__ == "__main__":
    main()
