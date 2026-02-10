"""
Contour Stitching Mesh Reconstruction

Takes contours extracted from AI-predicted slices and stitches them together
to form a complete mesh surface. This demonstrates whether a full mesh can
theoretically be reconstructed from slice predictions.
"""

import numpy as np
import trimesh
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm
import os


def resample_contour(contour, num_points=100):
    """Resample a contour to have a fixed number of evenly spaced points."""
    if len(contour) < 2:
        return contour
    
    # Calculate cumulative arc length
    diffs = np.diff(contour, axis=0)
    segment_lengths = np.linalg.norm(diffs, axis=1)
    cumulative_length = np.concatenate([[0], np.cumsum(segment_lengths)])
    total_length = cumulative_length[-1]
    
    if total_length < 1e-10:
        return contour[:1]  # Degenerate contour
    
    # Interpolate at evenly spaced points
    target_lengths = np.linspace(0, total_length, num_points)
    resampled = np.zeros((num_points, 3))
    
    for i, target in enumerate(target_lengths):
        # Find segment containing this length
        idx = np.searchsorted(cumulative_length, target) - 1
        idx = max(0, min(idx, len(contour) - 2))
        
        # Interpolate within segment
        segment_start = cumulative_length[idx]
        segment_end = cumulative_length[idx + 1]
        
        if segment_end - segment_start > 1e-10:
            t = (target - segment_start) / (segment_end - segment_start)
        else:
            t = 0
        
        resampled[i] = contour[idx] * (1 - t) + contour[idx + 1] * t
    
    return resampled


def find_closest_contour(contour, candidates):
    """Find the candidate contour closest to the given contour."""
    if not candidates:
        return None, float('inf')
    
    center = contour.mean(axis=0)
    min_dist = float('inf')
    closest_idx = 0
    
    for i, cand in enumerate(candidates):
        cand_center = cand.mean(axis=0)
        dist = np.linalg.norm(center[:2] - cand_center[:2])  # XY distance only
        if dist < min_dist:
            min_dist = dist
            closest_idx = i
    
    return closest_idx, min_dist


def align_contours(contour1, contour2):
    """Align contour2 to contour1 by finding the best starting point rotation."""
    if len(contour1) != len(contour2):
        return contour2
    
    n = len(contour1)
    best_offset = 0
    min_dist = float('inf')
    
    # Try different starting point offsets
    for offset in range(0, n, max(1, n // 8)):  # Sample 8 offsets for speed
        rolled = np.roll(contour2, offset, axis=0)
        dist = np.sum(np.linalg.norm(contour1 - rolled, axis=1))
        if dist < min_dist:
            min_dist = dist
            best_offset = offset
    
    return np.roll(contour2, best_offset, axis=0)


def stitch_two_contours(contour1, contour2, num_points=50):
    """
    Create triangles connecting two contours.
    Returns vertices and faces for the strip.
    """
    # Resample to same number of points
    c1 = resample_contour(contour1, num_points)
    c2 = resample_contour(contour2, num_points)
    
    # Align contour2 to contour1
    c2 = align_contours(c1, c2)
    
    # Combine vertices
    n = len(c1)
    vertices = np.vstack([c1, c2])  # c1 is indices 0..n-1, c2 is n..2n-1
    
    # Create triangles (triangle strip pattern)
    faces = []
    for i in range(n):
        i_next = (i + 1) % n
        
        # Two triangles per quad
        # Triangle 1: c1[i], c1[i+1], c2[i]
        faces.append([i, i_next, n + i])
        # Triangle 2: c1[i+1], c2[i+1], c2[i]
        faces.append([i_next, n + i_next, n + i])
    
    return vertices, np.array(faces)


def group_contours_by_z(lines):
    """Group contour polylines by their Z coordinate (slice level)."""
    z_groups = {}
    
    for line in lines:
        if len(line) < 2:
            continue
        z = round(line[0, 2], 6)  # Round to avoid floating point issues
        if z not in z_groups:
            z_groups[z] = []
        z_groups[z].append(line)
    
    return z_groups


def stitch_all_contours(npz_path, output_stl_path, resample_points=50, max_stitch_dist=0.1, min_contour_length=0.02):
    """
    Main function to stitch all contours into a mesh.
    
    Args:
        npz_path: Path to NPZ file with contour lines
        output_stl_path: Path to save output STL
        resample_points: Number of points per contour for stitching
        max_stitch_dist: Maximum XY distance to consider contours as matching
        min_contour_length: Minimum contour perimeter to include (filters noise)
    """
    print(f"Loading contours from {npz_path}...")
    data = np.load(npz_path, allow_pickle=True)
    lines = data['lines']
    
    print(f"Found {len(lines)} contour polylines")
    
    # Group by Z level
    z_groups = group_contours_by_z(lines)
    z_levels = sorted(z_groups.keys())
    
    print(f"Found {len(z_levels)} Z levels")
    
    # Filter small contours
    def contour_length(c):
        return np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1))
    
    filtered_count = 0
    for z in z_levels:
        original = z_groups[z]
        filtered = [c for c in original if contour_length(c) >= min_contour_length]
        filtered_count += len(original) - len(filtered)
        z_groups[z] = filtered
    
    print(f"Filtered out {filtered_count} small contours (length < {min_contour_length})")
    
    if len(z_levels) < 2:
        print("Need at least 2 Z levels to stitch!")
        return
    
    # Collect all mesh data
    all_vertices = []
    all_faces = []
    vertex_offset = 0
    
    # Stitch between adjacent Z levels
    for i in tqdm(range(len(z_levels) - 1), desc="Stitching slices"):
        z1, z2 = z_levels[i], z_levels[i + 1]
        contours1 = z_groups[z1]
        contours2 = z_groups[z2]
        
        # Match contours between levels using greedy closest-center matching
        used2 = set()
        
        for c1 in contours1:
            if len(c1) < 3:
                continue
            
            # Find closest unmatched contour in next level
            best_idx = None
            best_dist = float('inf')
            
            for j, c2 in enumerate(contours2):
                if j in used2 or len(c2) < 3:
                    continue
                
                center1 = c1.mean(axis=0)[:2]
                center2 = c2.mean(axis=0)[:2]
                dist = np.linalg.norm(center1 - center2)
                
                if dist < best_dist and dist < max_stitch_dist:
                    best_dist = dist
                    best_idx = j
            
            if best_idx is not None:
                used2.add(best_idx)
                c2 = contours2[best_idx]
                
                # Stitch these two contours
                vertices, faces = stitch_two_contours(c1, c2, resample_points)
                
                # Offset face indices
                all_vertices.append(vertices)
                all_faces.append(faces + vertex_offset)
                vertex_offset += len(vertices)
    
    if not all_vertices:
        print("No contours were stitched!")
        return
    
    # Combine all mesh data
    vertices = np.vstack(all_vertices)
    faces = np.vstack(all_faces)
    
    print(f"Created mesh with {len(vertices)} vertices and {len(faces)} faces")
    
    # Create trimesh and export
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    
    # Clean up mesh
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    
    print(f"After cleanup: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
    
    mesh.export(output_stl_path)
    print(f"Saved stitched mesh to {output_stl_path}")
    
    return mesh


def visualize_stitched_vs_original(original_path, stitched_path, output_image_path):
    """Create side-by-side comparison of original mesh and stitched reconstruction."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    
    orig = trimesh.load(original_path, force='mesh')
    stitched = trimesh.load(stitched_path, force='mesh')
    
    fig = plt.figure(figsize=(14, 6))
    
    # Original mesh
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.plot_trisurf(
        orig.vertices[:, 0], orig.vertices[:, 1], orig.vertices[:, 2],
        triangles=orig.faces, color='lightblue', alpha=0.8, edgecolor='none'
    )
    ax1.set_title(f"Ground Truth\n({len(orig.faces)} faces)")
    ax1.axis('off')
    
    # Stitched mesh - solid view
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.plot_trisurf(
        stitched.vertices[:, 0], stitched.vertices[:, 1], stitched.vertices[:, 2],
        triangles=stitched.faces, color='lightgreen', alpha=0.8, edgecolor='none'
    )
    ax2.set_title(f"Stitched Reconstruction\n({len(stitched.faces)} faces)")
    ax2.axis('off')
    
    # Stitched mesh - wireframe view
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.plot_trisurf(
        stitched.vertices[:, 0], stitched.vertices[:, 1], stitched.vertices[:, 2],
        triangles=stitched.faces, color='lightgreen', alpha=0.3, edgecolor='darkgreen', linewidth=0.1
    )
    ax3.set_title("Stitched (Wireframe)")
    ax3.axis('off')
    
    # Match view angles
    for ax in [ax1, ax2, ax3]:
        ax.view_init(elev=20, azim=45)
    
    plt.tight_layout()
    plt.savefig(output_image_path, dpi=150)
    print(f"Saved comparison to {output_image_path}")
    plt.close()


if __name__ == "__main__":
    base_dir = r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI"
    data_dir = r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myOwnApproach\data\training_pairs2.3"
    
    # Input/output paths
    npz_path = os.path.join(base_dir, "reconstructed_model_000003_lines.npz")
    stitched_path = os.path.join(base_dir, "stitched_model_000003.stl")
    original_path = os.path.join(data_dir, "model_000003", "mesh.stl")
    comparison_path = os.path.join(base_dir, "stitched_comparison_000003.png")
    
    # Run stitching
    mesh = stitch_all_contours(
        npz_path, 
        stitched_path,
        resample_points=50,
        max_stitch_dist=0.15  # Allow slightly larger matching distance
    )
    
    if mesh is not None:
        # Generate comparison visualization
        visualize_stitched_vs_original(original_path, stitched_path, comparison_path)
