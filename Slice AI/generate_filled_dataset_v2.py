"""
Generate slice dataset with FILLED masks - IMPROVED VERSION.
Uses flood-fill to properly fill contours even when polygons aren't closed.
"""
import os
import glob
import numpy as np
import trimesh
from pathlib import Path
from PIL import Image, ImageDraw
from tqdm import tqdm
from scipy import ndimage

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def flood_fill_outside(mask_arr):
    """
    Fill the mask by flood-filling outside from corners, then inverting.
    Uses cv2 for reliable flood fill.
    """
    import cv2
    
    # Ensure contour lines are closed by dilating slightly
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(mask_arr, kernel, iterations=2)
    
    # Create a mask slightly larger than the image for cv2.floodFill
    h, w = dilated.shape
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    
    # Flood fill from corner (0,0) to mark the outside
    # This fills everything reachable from outside the contour
    work_img = dilated.copy()
    cv2.floodFill(work_img, flood_mask, (0, 0), 128)
    
    # Now: 
    # - 128 = outside (reachable from corner)
    # - 255 = contour lines
    # - 0 = inside (enclosed by contour)
    
    # Everything that's not outside is inside (or contour)
    filled = (work_img != 128).astype(np.uint8) * 255
    
    return filled


def process_model(model_path, output_dir, debug=False):
    model_name = os.path.basename(model_path)
    
    # Load files
    voxel_path = os.path.join(model_path, "voxels.npy")
    mesh_path = os.path.join(model_path, "mesh.stl")
    
    if not os.path.exists(voxel_path) or not os.path.exists(mesh_path):
        print(f"Skipping {model_name}: missing files")
        return

    voxels = np.load(voxel_path)
    mesh = trimesh.load(mesh_path, force='mesh')
    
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
    axes_configs = [
        {'axis': 0, 'normal': [1, 0, 0], 'name': 'x'},
        {'axis': 1, 'normal': [0, 1, 0], 'name': 'y'},
        {'axis': 2, 'normal': [0, 0, 1], 'name': 'z'}
    ]
    
    resolution = 256
    mask_resolution = 1024
    pitch = 1.0 / resolution
    
    for config in axes_configs:
        axis = config['axis']
        normal = config['normal']
        
        for i in range(resolution):
            coord = -0.5 + (i + 0.5) * pitch
            plane_origin = [0, 0, 0]
            plane_origin[axis] = coord
            
            # Get Voxel Slice
            if axis == 0:
                v_slice = voxels[i, :, :]
            elif axis == 1:
                v_slice = voxels[:, i, :]
            else:
                v_slice = voxels[:, :, i]
            
            v_img_arr = (v_slice * 255).astype(np.uint8)
            
            if np.max(v_img_arr) == 0:
                continue
            
            # Axis mapping for projection
            if axis == 0:
                col_axis, row_axis = 2, 1
            elif axis == 1:
                col_axis, row_axis = 2, 0
            else:
                col_axis, row_axis = 1, 0
            
            # First draw contour LINES
            contour_img = Image.new('L', (mask_resolution, mask_resolution), 0)
            draw = ImageDraw.Draw(contour_img)

            # Get section
            try:
                section = mesh.section(plane_origin=plane_origin, plane_normal=normal)
            except:
                section = None
            
            has_content = False
            
            if section:
                try:
                    slice_2d, to_3d = section.to_planar()
                    
                    # Draw ALL entities as lines (closed or not)
                    for entity in slice_2d.entities:
                        if not hasattr(entity, 'points'): 
                            continue
                        discrete = entity.discrete(slice_2d.vertices)
                        if len(discrete) < 2:
                            continue
                        
                        discrete_3d = trimesh.transformations.transform_points(
                            np.column_stack((discrete, np.zeros(len(discrete)))), 
                            to_3d
                        )
                        
                        cols = (discrete_3d[:, col_axis] + 0.5) * mask_resolution
                        rows = (discrete_3d[:, row_axis] + 0.5) * mask_resolution
                        
                        # Draw as connected lines with thick stroke to ensure closure
                        pts = list(zip(cols.astype(int), rows.astype(int)))
                        if len(pts) >= 2:
                            # Draw thick lines to close small gaps
                            draw.line(pts, fill=255, width=3)
                            has_content = True
                            
                            # Close the contour by connecting last to first
                            if len(pts) > 2:
                                draw.line([pts[-1], pts[0]], fill=255, width=3)

                except Exception as e:
                    pass
            
            # Now flood-fill to get solid mask
            if has_content:
                contour_arr = np.array(contour_img)
                mask_arr = flood_fill_outside(contour_arr)
                mask_img = Image.fromarray(mask_arr)
            else:
                mask_img = contour_img  # Empty

            # Debug visualization
            if debug and i == 128:
                v_pil = Image.fromarray(v_img_arr).resize((mask_resolution, mask_resolution))
                vis = Image.blend(v_pil.convert("RGB"), mask_img.convert("RGB"), 0.5)
                vis.save(os.path.join(vis_dir, f"{model_name}_axis{axis}_slice128.png"))
                
            # Save pairs
            fname = f"{model_name}_ax{axis}_{i:03d}.png"
            Image.fromarray(v_img_arr).save(os.path.join(slice_img_dir, fname))
            mask_img.save(os.path.join(slice_mask_dir, fname))


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myOwnApproach\data\training_pairs2.3")
    parser.add_argument("--output_dir", default=os.path.join(os.path.dirname(__file__), "data", "slice_dataset_filled_v2"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    
    model_dirs = sorted([d for d in glob.glob(os.path.join(args.data_dir, "model_*")) if os.path.isdir(d)])
    
    if args.limit:
        model_dirs = model_dirs[:args.limit]
        
    print(f"Processing {len(model_dirs)} models...")
    print(f"Output: {args.output_dir}")
    
    for m_dir in tqdm(model_dirs):
        process_model(m_dir, args.output_dir, debug=args.debug)

if __name__ == "__main__":
    main()
