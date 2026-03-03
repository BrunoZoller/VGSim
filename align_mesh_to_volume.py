"""
Align Mesh_all.stl with P00774_StepCylinder.raw

Recovers the voxel-to-world coordinate transform by aligning an isosurface
extracted from the raw CT volume (in voxel indices) with the STL mesh exported
from Volume Graphics (in physical mm coordinates).

The .vgi metadata file that contained the voxel-to-world mapping is lost, so
this script reconstructs it via:
  1. Load & downsample the RAW volume
  2. Determine axis order via slice visualization
  3. Apply median filter + marching cubes at isovalue 9117
  4. Align via Procrustes (handles scale + rotation + translation)
  5. Refine via rigid ICP
  6. Output the 4x4 affine transform (voxel index -> mm)

Key insight: The isosurface from 4x-downsampled data won't perfectly match the
full-res STL, so we use Procrustes for global scale+rotation and ICP for
local refinement, accepting that shape differences from downsampling will
contribute some alignment error.
"""

import json
import itertools
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import trimesh
import trimesh.registration

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "VG Data" / "Datapoints" / "stepCylinder"
RAW_PATH = DATA_DIR / "P00774_StepCylinder.raw"
STL_PATH = DATA_DIR / "Mesh_all.stl"
OUTPUT_DIR = DATA_DIR

# Volume parameters (from file-size analysis: 2,241,375,960 uint16 voxels)
DIMS_CANDIDATES = (1256, 1317, 1355)
DTYPE = np.uint16
DOWNSAMPLE = 4
ISOVALUE = 9117  # outer surface isovalue from Isovalues.odt
MEDIAN_KERNEL = 3

# Alignment parameters
N_POINTS = 50_000


def load_raw_volume(path, shape):
    """Load RAW volume as memory-mapped array."""
    print(f"  Loading RAW volume: {path.name} as {shape}")
    return np.memmap(path, dtype=DTYPE, mode='r', shape=shape)


def downsample_volume(vol, factor):
    """Downsample volume by block-averaging with the given factor."""
    s = vol.shape
    trimmed = (s[0] // factor * factor,
               s[1] // factor * factor,
               s[2] // factor * factor)
    print(f"  Downsampling {s} -> trimming to {trimmed} -> /{factor}")

    out_shape = (trimmed[0] // factor, trimmed[1] // factor, trimmed[2] // factor)
    result = np.zeros(out_shape, dtype=np.float32)

    for i in range(out_shape[0]):
        block = vol[i * factor:(i + 1) * factor,
                    :trimmed[1],
                    :trimmed[2]].astype(np.float32)
        block_2d = block.mean(axis=0)
        block_2d = block_2d.reshape(out_shape[1], factor, out_shape[2], factor)
        result[i] = block_2d.mean(axis=(1, 3))

    print(f"  Downsampled shape: {result.shape}, "
          f"range: [{result.min():.0f}, {result.max():.0f}]")
    return result


# ---------------------------------------------------------------------------
# Stage 1: Determine axis order
# ---------------------------------------------------------------------------
def visualize_axis_permutations(raw_path, output_path):
    """Try all permutations and save slice visualizations for manual review."""
    perms = list(itertools.permutations(DIMS_CANDIDATES))
    fig, axes = plt.subplots(len(perms), 3, figsize=(15, len(perms) * 4))
    fig.suptitle("Axis Order Check: middle slices for each permutation", fontsize=14)

    for row, perm in enumerate(perms):
        print(f"  Permutation {row}: shape={perm}")
        vol = load_raw_volume(raw_path, perm)

        for col in range(3):
            mid = perm[col] // 2
            if col == 0:
                sl = np.array(vol[mid, ::DOWNSAMPLE, ::DOWNSAMPLE])
            elif col == 1:
                sl = np.array(vol[::DOWNSAMPLE, mid, ::DOWNSAMPLE])
            else:
                sl = np.array(vol[::DOWNSAMPLE, ::DOWNSAMPLE, mid])

            axes[row, col].imshow(sl.T, cmap='gray', aspect='equal', origin='lower')
            axes[row, col].set_title(f"perm={perm}\naxis {col} mid={mid}")
            axes[row, col].axis('off')
        del vol

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=120)
    plt.close()
    print(f"  Saved: {output_path}")


def determine_axis_order():
    """
    Heuristic: The step cylinder is taller than wide.
    STL extents: ~7.0 x 7.0 x 8.3 mm -> tallest axis = 8.3.
    Volume dims: 1256, 1317, 1355 -> largest (1355) -> height (Z).
    VG convention: (Z, Y, X) in C order.
    """
    shape = (1355, 1317, 1256)
    print(f"  Using shape={shape} (Z=1355, Y=1317, X=1256)")
    return shape


# ---------------------------------------------------------------------------
# Stage 2: Median filter + isosurface extraction
# ---------------------------------------------------------------------------
def extract_isosurface(vol_ds, isovalue):
    """Apply median filter and extract isosurface via marching cubes."""
    print(f"  Applying median filter (kernel={MEDIAN_KERNEL})...")
    vol_filtered = median_filter(vol_ds, size=MEDIAN_KERNEL)

    print(f"  Running marching cubes at isovalue={isovalue}...")
    verts, faces, normals, _ = marching_cubes(vol_filtered, level=isovalue)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)
    print(f"  Extracted: {len(mesh.vertices):,} verts, {len(mesh.faces):,} faces")
    return mesh


# ---------------------------------------------------------------------------
# Stage 3: Load STL
# ---------------------------------------------------------------------------
def load_stl(path):
    """Load STL mesh."""
    print(f"  Loading: {path.name}...")
    mesh = trimesh.load(str(path), force='mesh')
    print(f"  {len(mesh.vertices):,} verts, {len(mesh.faces):,} faces")
    print(f"  Bounds: {mesh.bounds}")
    print(f"  Extents: {mesh.extents}")
    return mesh


# ---------------------------------------------------------------------------
# Stage 4 & 5: Alignment via Procrustes + ICP
# ---------------------------------------------------------------------------
def align_meshes(voxel_mesh, stl_mesh, n_points=N_POINTS):
    """
    Two-stage alignment:
    1. Extent-matched scaling: Sort both mesh extents, compute per-axis scale
       ratios, pick the axis permutation+signs that minimize nearest-neighbor
       distance. Use mean of per-axis ratios as uniform scale (isotropic voxels).
    2. ICP (with scale) for fine-tuning rotation, translation, and residual scale.

    Returns (full_transform, global_scale, icp_cost, dists, best_info).
    """
    voxel_center = voxel_mesh.centroid.copy()
    stl_center = stl_mesh.centroid.copy()
    voxel_extents = voxel_mesh.extents.copy()
    stl_extents = stl_mesh.extents.copy()

    print(f"  Voxel centroid: {voxel_center}")
    print(f"  STL centroid:   {stl_center}")
    print(f"  Voxel extents:  {voxel_extents}")
    print(f"  STL extents:    {stl_extents}")

    # For isotropic voxels, the best permutation matches sorted extents.
    # Compute scale from sorted-extent ratios for each permutation.
    print(f"\n  Sampling {n_points:,} points for distance evaluation...")
    stl_pts = stl_mesh.sample(n_points)
    stl_tree = cKDTree(stl_pts)

    best_cost = float('inf')
    best_transform = None
    best_info = {}

    for perm in itertools.permutations(range(3)):
        # Per-axis scale ratio for this permutation
        perm_extents = voxel_extents[list(perm)]
        ratios = stl_extents / perm_extents
        scale = np.mean(ratios)
        cv = np.std(ratios) / np.mean(ratios)

        # Skip permutations with very non-isotropic ratios (>15% CV)
        if cv > 0.15:
            continue

        for signs in itertools.product([-1, 1], repeat=3):
            # Build permutation+flip+scale matrix
            P = np.zeros((3, 3))
            for i, (j, s) in enumerate(zip(perm, signs)):
                P[i, j] = s * scale

            # Transform voxel center and apply
            t = stl_center - P @ voxel_center

            # Transform a subset of voxel mesh vertices for cost eval
            # (faster than sampling from mesh each time)
            voxel_pts_sub = voxel_mesh.vertices[::max(1, len(voxel_mesh.vertices) // n_points)]
            transformed = voxel_pts_sub @ P.T + t

            # Forward distance (transformed voxel -> nearest STL point)
            dists_fwd, _ = stl_tree.query(transformed)
            cost = dists_fwd.mean()

            if cost < best_cost:
                best_cost = cost
                T = np.eye(4)
                T[:3, :3] = P
                T[:3, 3] = t
                best_transform = T
                best_info = {
                    'perm': perm, 'signs': signs, 'cost': cost,
                    'scale': scale, 'cv': cv, 'ratios': ratios.tolist()
                }

    perm = best_info['perm']
    signs = best_info['signs']
    global_scale = best_info['scale']
    print(f"\n  Best permutation: {perm}, signs: {signs}")
    print(f"  Per-axis ratios:  {best_info['ratios']}")
    print(f"  CV: {best_info['cv']:.6f}, Scale: {global_scale:.6f}")
    print(f"  Pre-ICP distance: {best_cost:.6f} mm")

    voxel_aligned = voxel_mesh.copy()
    voxel_aligned.apply_transform(best_transform)

    print(f"  After initial alignment:")
    print(f"    Voxel extents: {voxel_aligned.extents}")
    print(f"    STL extents:   {stl_mesh.extents}")

    # Stage 5: ICP refinement (with scale for fine-tuning)
    print(f"\n  Running ICP with scale ({n_points:,} pts)...")
    source_pts = voxel_aligned.sample(n_points)
    target_pts = stl_mesh.sample(n_points)

    icp_transform, transformed_pts, icp_cost = trimesh.registration.icp(
        source_pts, target_pts,
        max_iterations=100,
        threshold=1e-6,
        scale=True
    )

    # Quality assessment
    tree = cKDTree(target_pts)
    dists, _ = tree.query(transformed_pts)
    icp_scale = np.cbrt(np.linalg.det(icp_transform[:3, :3]))
    print(f"  ICP cost:              {icp_cost:.6f}")
    print(f"  ICP scale correction:  {icp_scale:.6f}")
    print(f"  Mean pt distance:      {dists.mean():.4f} mm ({dists.mean()*1000:.1f} um)")
    print(f"  Median pt distance:    {np.median(dists):.4f} mm")
    print(f"  95th pct distance:     {np.percentile(dists, 95):.4f} mm")

    # Compose full alignment: ICP @ initial
    full_alignment = icp_transform @ best_transform
    return full_alignment, global_scale, icp_cost, dists, best_info


# ---------------------------------------------------------------------------
# Stage 6: Compose final transform
# ---------------------------------------------------------------------------
def compose_full_transform(alignment_transform, downsample_factor):
    """
    Compose the full voxel-index-to-mm transform.
    full-res voxel index -> downsampled index -> alignment -> mm
    """
    D = np.eye(4)
    D[0, 0] = D[1, 1] = D[2, 2] = 1.0 / downsample_factor
    return alignment_transform @ D


# ---------------------------------------------------------------------------
# Stage 7: Visualization
# ---------------------------------------------------------------------------
def visualize_alignment(vol_ds, voxel_mesh, output_path):
    """
    Show volume slices with the voxel mesh cross-section overlay.
    Both are in downsampled voxel coordinates.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("Volume Slices + Isosurface Cross-Sections (voxel coords)", fontsize=14)

    axis_labels = ['Axis 0 (Z)', 'Axis 1 (Y)', 'Axis 2 (X)']

    for col in range(3):
        mid = vol_ds.shape[col] // 2
        other = [i for i in range(3) if i != col]

        # Extract slice
        slices = [slice(None)] * 3
        slices[col] = mid
        sl = vol_ds[tuple(slices)]

        # Top: volume slice
        axes[0, col].imshow(sl.T, cmap='gray', aspect='equal', origin='lower')
        axes[0, col].set_title(f"Volume - {axis_labels[col]} (slice {mid})")

        # Bottom: volume + mesh section
        axes[1, col].imshow(sl.T, cmap='gray', aspect='equal', origin='lower')
        try:
            origin = np.zeros(3)
            normal = np.zeros(3)
            origin[col] = float(mid)
            normal[col] = 1.0

            section = voxel_mesh.section(plane_origin=origin, plane_normal=normal)
            if section is not None:
                for entity in section.entities:
                    pts = section.vertices[entity.points]
                    axes[1, col].plot(pts[:, other[1]], pts[:, other[0]],
                                      'r-', linewidth=0.8, alpha=0.9)
        except Exception as e:
            print(f"    Warning: section axis {col}: {e}")

        axes[1, col].set_title(f"+ Isosurface - {axis_labels[col]}")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")


def visualize_mesh_comparison(voxel_mm, stl_mesh, output_path):
    """3-panel comparison: voxel mesh, STL, overlay - all in mm coordinates."""
    fig = plt.figure(figsize=(20, 6))

    pts_v = voxel_mm.sample(20000)
    pts_s = stl_mesh.sample(20000)

    titles = ["Voxel Isosurface (aligned)", "STL Mesh (original)", "Overlay"]
    data = [(pts_v, 'blue', None), (pts_s, 'red', None),
            (pts_v, 'blue', pts_s)]

    all_pts = np.vstack([pts_v, pts_s])
    center = all_pts.mean(axis=0)
    half = (all_pts.max(axis=0) - all_pts.min(axis=0)).max() / 2 * 1.1

    for idx, (pts, color, extra) in enumerate(data):
        ax = fig.add_subplot(1, 3, idx + 1, projection='3d')
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=0.1, alpha=0.2, c=color)
        if extra is not None:
            ax.scatter(extra[:, 0], extra[:, 1], extra[:, 2],
                       s=0.1, alpha=0.2, c='red')
        ax.set_title(titles[idx])
        ax.set_xlabel('X (mm)'); ax.set_ylabel('Y (mm)'); ax.set_zlabel('Z (mm)')
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_zlim(center[2] - half, center[2] + half)

    plt.suptitle("Mesh Comparison (mm coordinates)", fontsize=14)
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")


def visualize_distance_histogram(dists, output_path):
    """Histogram of alignment distances."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(dists, bins=100, edgecolor='black', alpha=0.7)
    ax.axvline(np.mean(dists), color='r', linestyle='--',
               label=f'Mean: {np.mean(dists):.4f} mm')
    ax.axvline(np.median(dists), color='g', linestyle='--',
               label=f'Median: {np.median(dists):.4f} mm')
    ax.set_xlabel('Distance (mm)')
    ax.set_ylabel('Count')
    ax.set_title('ICP Alignment: Point-to-Surface Distances')
    ax.legend()
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")


# ---------------------------------------------------------------------------
# Stage 8: Save results
# ---------------------------------------------------------------------------
def save_results(transform, voxel_spacing, volume_shape, axis_order,
                 icp_cost, mean_dist, alignment_info, output_path):
    """Save alignment results as JSON."""
    results = {
        "description": "Voxel index to physical mm coordinate transform",
        "volume_file": "P00774_StepCylinder.raw",
        "mesh_file": "Mesh_all.stl",
        "volume_dtype": "uint16",
        "volume_shape": list(volume_shape),
        "axis_order": axis_order,
        "downsample_factor": DOWNSAMPLE,
        "isovalue": ISOVALUE,
        "median_filter_kernel": MEDIAN_KERNEL,
        "voxel_spacing_mm": [float(x) for x in voxel_spacing],
        "affine_transform_4x4": [[float(x) for x in row] for row in transform],
        "icp_cost": float(icp_cost),
        "mean_alignment_error_mm": float(mean_dist),
        "axis_permutation": list(int(x) for x in alignment_info['perm']),
        "axis_signs": list(int(x) for x in alignment_info['signs']),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  Saved: {output_path}")
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("Align Mesh_all.stl with P00774_StepCylinder.raw")
    print("=" * 70)

    # Stage 1: Axis order
    print("\n[1/8] Axis Order Check")
    axis_check_path = OUTPUT_DIR / "axis_check.png"
    visualize_axis_permutations(RAW_PATH, axis_check_path)
    volume_shape = determine_axis_order()

    # Stage 2: Downsample + filter + isosurface
    print("\n[2/8] Downsample + Median Filter + Isosurface")
    vol = load_raw_volume(RAW_PATH, volume_shape)
    vol_ds = downsample_volume(vol, DOWNSAMPLE)
    del vol

    voxel_mesh = extract_isosurface(vol_ds, ISOVALUE)
    print(f"  Bounds:  {voxel_mesh.bounds}")
    print(f"  Extents: {voxel_mesh.extents}")

    # Stage 3: Load STL
    print("\n[3/8] Load STL")
    stl_mesh = load_stl(STL_PATH)

    # Stage 4+5: Procrustes + ICP alignment
    print("\n[4/8] Procrustes Alignment")
    print("[5/8] ICP Refinement")
    alignment_transform, global_scale, icp_cost, dists, align_info = \
        align_meshes(voxel_mesh, stl_mesh)

    # Apply alignment to full voxel mesh for visualization
    voxel_final = voxel_mesh.copy()
    voxel_final.apply_transform(alignment_transform)

    print(f"\n  Final alignment:")
    print(f"    Voxel bounds:  {voxel_final.bounds}")
    print(f"    STL bounds:    {stl_mesh.bounds}")
    print(f"    Voxel extents: {voxel_final.extents}")
    print(f"    STL extents:   {stl_mesh.extents}")

    # Stage 6: Full transform (full-res voxel -> mm)
    print("\n[6/8] Compose Full Transform")
    full_transform = compose_full_transform(alignment_transform, DOWNSAMPLE)
    print(f"  Transform (voxel index -> mm):\n{full_transform}")

    scale_per_axis = np.linalg.norm(full_transform[:3, :3], axis=0)
    voxel_spacing = scale_per_axis
    print(f"\n  Voxel spacing: {voxel_spacing} mm/voxel")
    print(f"  Voxel spacing: {voxel_spacing * 1000} um/voxel")

    # Stage 7: Visualize
    print("\n[7/8] Visualization")
    visualize_alignment(vol_ds, voxel_mesh,
                        OUTPUT_DIR / "alignment_result.png")
    visualize_mesh_comparison(voxel_final, stl_mesh,
                              OUTPUT_DIR / "mesh_comparison.png")
    visualize_distance_histogram(dists,
                                 OUTPUT_DIR / "distance_histogram.png")

    # Stage 8: Save
    print("\n[8/8] Save Results")
    axis_order_str = f"shape=({volume_shape[0]},{volume_shape[1]},{volume_shape[2]}) = (Z,Y,X)"
    save_results(
        full_transform, voxel_spacing, volume_shape, axis_order_str,
        icp_cost, float(dists.mean()), align_info,
        OUTPUT_DIR / "alignment_transform.json"
    )

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Volume:              {volume_shape} (Z,Y,X)")
    print(f"Downsample:          {DOWNSAMPLE}x")
    print(f"Isovalue:            {ISOVALUE}")
    print(f"Axis perm:           {align_info['perm']}, signs: {align_info['signs']}")
    print(f"Global scale:        {global_scale:.6f} mm/ds-voxel")
    print(f"Voxel spacing:       {voxel_spacing * 1000} um/voxel")
    print(f"ICP cost:            {icp_cost:.6f}")
    print(f"Mean error:          {dists.mean():.4f} mm ({dists.mean()*1000:.1f} um)")
    print(f"Median error:        {np.median(dists):.4f} mm")
    print(f"95th pct error:      {np.percentile(dists, 95):.4f} mm")
    print(f"\nOutput files:")
    for f in ['axis_check.png', 'alignment_result.png', 'mesh_comparison.png',
              'distance_histogram.png', 'alignment_transform.json']:
        print(f"  {OUTPUT_DIR / f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
