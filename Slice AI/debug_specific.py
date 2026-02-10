import trimesh
import numpy as np
import os

def debug_specific_slice(model_path, axis_idx, slice_idx):
    print(f"DEBUGGING: {model_path} | Axis {axis_idx} | Slice {slice_idx}")
    mesh = trimesh.load(os.path.join(model_path, "mesh.stl"), force='mesh')
    
    resolution = 256
    pitch = 1.0 / resolution
    coord = -0.5 + (slice_idx + 0.5) * pitch
    
    plane_origin = [0, 0, 0]
    plane_origin[axis_idx] = coord
    normal = [0, 0, 0]
    normal[axis_idx] = 1
    
    print(f"Slice Coordinate: {coord}")
    
    section = mesh.section(plane_origin=plane_origin, plane_normal=normal)
    
    if section is None:
        print("Section is None (no intersection)")
        return

    print(f"Section found.")
    print(f"  Entities (Lines): {len(section.entities)}")
    print(f"  Vertices: {len(section.vertices)}")
    
    if section.polygons_closed:
        print(f"  Closed Polygons: {len(section.polygons_closed)}")
    else:
        print("  NO CLOSED POLYGONS found (This causes empty mask in current pipeline)")

if __name__ == "__main__":
    path = r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myOwnApproach\data\training_pairs2.3\model_000017" # The failing model
    debug_specific_slice(path, 0, 169)
