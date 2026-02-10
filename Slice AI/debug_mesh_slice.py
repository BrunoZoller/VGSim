import trimesh
import numpy as np
import os

def debug_mesh(model_path):
    print(f"DEBUGGING: {model_path}")
    mesh = trimesh.load(os.path.join(model_path, "mesh.stl"), force='mesh')
    print(f"Mesh Bounds: {mesh.bounds}")
    print(f"Mesh Centroid: {mesh.centroid}")
    print(f"Mesh Extents: {mesh.extents}")
    print(f"Is Watertight: {mesh.is_watertight}")
    
    # Try slicing at origin (0,0,0)
    print("\n--- Slicing at Origin (0,0,0) ---")
    for axis, name in enumerate(['X', 'Y', 'Z']):
        normal = [0, 0, 0]
        normal[axis] = 1
        
        origin = [0, 0, 0]
        
        section = mesh.section(plane_origin=origin, plane_normal=normal)
        
        if section is None:
            print(f"Axis {name}: Section is None!")
        else:
            print(f"Axis {name}: Section found.")
            print(f"  Entities: {len(section.entities)}")
            print(f"  Vertices: {len(section.vertices)}")
            # Test planar conversion
            try:
                slice_2d, to_3d = section.to_planar()
                print(f"  Planar Bounds: {slice_2d.bounds}")
                # print(f"  Transform to_3d:\n{to_3d}")
                
                if slice_2d.polygons_closed:
                    print(f"  Closed Polygons: {len(slice_2d.polygons_closed)}")
                    for i, poly in enumerate(slice_2d.polygons_full):
                         bounds = poly.bounds
                         print(f"    Poly {i} 2D bounds: {bounds}")
                         
                         # Check 3D transform
                         ext_2d = np.array(poly.exterior.coords)
                         ext_3d = trimesh.transformations.transform_points(
                            np.column_stack((ext_2d, np.zeros(len(ext_2d)))), to_3d
                         )
                         print(f"    Poly {i} 3D sample point: {ext_3d[0]}")
                         print(f"    Poly {i} 3D bounds: {np.min(ext_3d, axis=0)} to {np.max(ext_3d, axis=0)}")
                else:
                    print("  No closed polygons found in 2D slice.")
                    
            except Exception as e:
                print(f"  to_planar failed: {e}")

if __name__ == "__main__":
    # Use the first model
    path = r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myOwnApproach\data\training_pairs2.3\model_000000"
    debug_mesh(path)
