"""
Generate slice dataset with FILLED masks instead of contours.
This creates training data where the mesh cross-sections are solid filled regions.
"""
import os
import glob
import numpy as np
import trimesh
from pathlib import Path
from PIL import Image, ImageDraw
from tqdm import tqdm

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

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
            
            mask_img = Image.new('L', (mask_resolution, mask_resolution), 0)
            draw = ImageDraw.Draw(mask_img)

            # Get section
            try:
                section = mesh.section(plane_origin=plane_origin, plane_normal=normal)
            except:
                section = None
            
            if section:
                try:
                    slice_2d, to_3d = section.to_planar()
                    
                    # NEW: Draw FILLED polygons instead of lines
                    # Get closed polygons from the 2D path
                    if hasattr(slice_2d, 'polygons_closed') and slice_2d.polygons_closed:
                        for polygon in slice_2d.polygons_closed:
                            # polygon is a Shapely Polygon
                            exterior = np.array(polygon.exterior.coords)
                            
                            # Transform back to 3D
                            exterior_3d = trimesh.transformations.transform_points(
                                np.column_stack((exterior, np.zeros(len(exterior)))), 
                                to_3d
                            )
                            
                            # Project to pixels
                            cols = (exterior_3d[:, col_axis] + 0.5) * mask_resolution
                            rows = (exterior_3d[:, row_axis] + 0.5) * mask_resolution
                            
                            # Draw filled polygon
                            pts = list(zip(cols, rows))
                            if len(pts) >= 3:
                                draw.polygon(pts, fill=255, outline=255)
                            
                            # Handle holes (interior rings)
                            for interior in polygon.interiors:
                                hole_coords = np.array(interior.coords)
                                hole_3d = trimesh.transformations.transform_points(
                                    np.column_stack((hole_coords, np.zeros(len(hole_coords)))),
                                    to_3d
                                )
                                hole_cols = (hole_3d[:, col_axis] + 0.5) * mask_resolution
                                hole_rows = (hole_3d[:, row_axis] + 0.5) * mask_resolution
                                hole_pts = list(zip(hole_cols, hole_rows))
                                if len(hole_pts) >= 3:
                                    draw.polygon(hole_pts, fill=0, outline=0)
                    else:
                        # Fallback: try to get polygons from entities
                        for entity in slice_2d.entities:
                            if not hasattr(entity, 'points'): 
                                continue
                            discrete = entity.discrete(slice_2d.vertices)
                            if len(discrete) < 3:
                                continue
                            
                            discrete_3d = trimesh.transformations.transform_points(
                                np.column_stack((discrete, np.zeros(len(discrete)))), 
                                to_3d
                            )
                            
                            cols = (discrete_3d[:, col_axis] + 0.5) * mask_resolution
                            rows = (discrete_3d[:, row_axis] + 0.5) * mask_resolution
                            pts = list(zip(cols, rows))
                            
                            # Draw as filled polygon
                            if len(pts) >= 3:
                                draw.polygon(pts, fill=255, outline=255)

                except Exception as e:
                    pass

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
    parser.add_argument("--output_dir", default=os.path.join(os.path.dirname(__file__), "data", "slice_dataset_filled"))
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
