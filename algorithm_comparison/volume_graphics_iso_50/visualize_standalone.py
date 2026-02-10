"""
Standalone Visualization for Volume Graphics ISO-50 (VG ISO)

Visualizes ONLY the result of the VG ISO-50 algorithm for a single model.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import trimesh

# Import local implementation
try:
    from volume_graphics_iso_50 import voxels_to_mesh_vg
except ImportError:
    # If running from different directory, ensure path is correct
    import sys
    sys.path.append(str(Path(__file__).parent))
    from volume_graphics_iso_50 import voxels_to_mesh_vg

# Configuration
# Path to data: VolumeGraphicSimulation/myOwnApproach/data/training_pairs2.3
# Current file: VolumeGraphicSimulation/myApproachV2/algorithm_comparison/volume_graphics_iso_50/visualize_standalone.py
DATA_DIR = Path(__file__).resolve().parent.parent.parent.parent / "myOwnApproach" / "data" / "training_pairs2.3"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def load_voxels(model_dir: Path) -> np.ndarray:
    """Load voxel data from model directory."""
    voxel_path = model_dir / "voxels.npy"
    if not voxel_path.exists():
        raise FileNotFoundError(f"Voxel file not found: {voxel_path}")
        
    voxels = np.load(voxel_path)
    
    # Handle different voxel formats (B, C, D, H, W) -> (D, H, W)
    if len(voxels.shape) == 4:
        voxels = voxels[0]
    elif len(voxels.shape) == 5:
        voxels = voxels[0, 0]
    
    return voxels


def render_mesh(mesh: trimesh.Trimesh, title: str, output_path: Path = None):
    """Render mesh to matplotlib figure."""
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    if mesh is not None and len(mesh.vertices) > 0:
        # Render actual mesh
        ax.add_collection3d(Poly3DCollection(
            mesh.triangles,
            facecolors='plum',
            edgecolors='purple',
            linewidths=0.1,
            alpha=0.8
        ))
        
        # Auto-scale
        bounds = mesh.bounds
        center = (bounds[0] + bounds[1]) / 2
        scale = np.max(bounds[1] - bounds[0]) * 0.6
        ax.set_xlim(center[0] - scale, center[0] + scale)
        ax.set_ylim(center[1] - scale, center[1] + scale)
        ax.set_zlim(center[2] - scale, center[2] + scale)
        
        info = f"{len(mesh.vertices)} vertices, {len(mesh.faces)} faces"
    else:
        info = "Empty Mesh"
        
    ax.set_title(f"{title}\n({info})", fontsize=14)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to {output_path}")
    else:
        plt.show()
    
    plt.close(fig)


def main():
    print("VG ISO-50 Standalone Visualization")
    print(f"Data Dir: {DATA_DIR}")
    
    target_model = "model_000000"
    model_dir = DATA_DIR / target_model
    
    if not model_dir.exists():
        # Fallback to search
        print(f"Model {target_model} not found directly, searching...")
        candidates = sorted(DATA_DIR.glob("model_*"))
        if not candidates:
            print("No models found!")
            return
        model_dir = candidates[0]
        print(f"Using first available model: {model_dir.name}")
    
    print(f"Processing {model_dir.name}...")
    voxels = load_voxels(model_dir)
    print(f"Loaded voxels: {voxels.shape}")
    print(f"  Range: [{voxels.min():.4f}, {voxels.max():.4f}]")
    print(f"  Mean: {voxels.mean():.4f}")
    unique_vals = np.unique(voxels)
    if len(unique_vals) < 20:
        print(f"  Unique values (first 20): {unique_vals}")
    else:
        print(f"  Unique values count: {len(unique_vals)}")
    
    print("Running Algorithm...")
    try:
        # Run VG ISO algorithm
        mesh = voxels_to_mesh_vg(voxels)
        print("Mesh generation successful.")
        
        # Visualize
        output_file = OUTPUT_DIR / f"vg_result_{model_dir.name}.png"
        render_mesh(mesh, f"Volume Graphics ISO-50: {model_dir.name}", output_file)
        
    except Exception as e:
        print(f"Error executing algorithm: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
