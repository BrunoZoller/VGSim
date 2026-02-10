"""
Algorithm Comparison Visualization Script

Visualizes and compares mesh reconstruction results for the first 5 validation models:
1. Ground Truth STL
2. AI-Trained Prediction (placeholder)
3. Marching Cubes
4. Basic ISO-50
5. Volume Graphics ISO-50 (placeholder)

Usage:
    python visualize_comparison.py
"""

import sys
from pathlib import Path

# Add parent paths for imports
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir / "marching_cubes"))
sys.path.insert(0, str(script_dir / "iso_50_basic"))
sys.path.insert(0, str(script_dir / "volume_graphics_iso_50"))
sys.path.insert(0, str(script_dir / "ai_prediction"))

import numpy as np
import trimesh
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from marching_cubes import voxels_to_mesh_marching_cubes
from iso_50_basic import voxels_to_mesh_iso50
from ai_prediction import voxels_to_mesh_ai_cached
from volume_graphics_iso_50 import voxels_to_mesh_vg

# Configuration
DATA_DIR = Path(__file__).parent.parent.parent / "myOwnApproach" / "data" / "training_pairs2.3"
OUTPUT_DIR = script_dir / "outputs"


def get_first_n_models(n: int = 5) -> list:
    """Get specific model directory for focused visualization."""
    # Restrict to model_000000 as requested
    target_model = "model_000000"
    model_dirs = sorted(DATA_DIR.glob(target_model))
    if not model_dirs:
         # Fallback if specific model not found
         model_dirs = sorted(DATA_DIR.glob("model_*"))[:n]
    return model_dirs[:1]


def load_voxels(model_dir: Path) -> np.ndarray:
    """Load voxel data from model directory."""
    voxel_path = model_dir / "voxels.npy"
    voxels = np.load(voxel_path)
    
    # Handle different voxel formats
    if len(voxels.shape) == 4:
        voxels = voxels[0]
    elif len(voxels.shape) == 5:
        voxels = voxels[0, 0]
    
    return voxels


def load_ground_truth(model_dir: Path) -> trimesh.Trimesh:
    """Load ground truth STL from model directory."""
    stl_path = model_dir / "mesh.stl"
    mesh = trimesh.load(stl_path)
    return mesh


def create_placeholder_mesh() -> trimesh.Trimesh:
    """Create a placeholder mesh (simple cube with text indicator)."""
    # Create a simple box as placeholder
    box = trimesh.creation.box(extents=[0.5, 0.5, 0.5])
    return box


def render_mesh_to_axis(ax, mesh: trimesh.Trimesh, title: str, 
                        facecolor: str = 'coral', edgecolor: str = 'darkred',
                        is_placeholder: bool = False):
    """Render a mesh to a matplotlib 3D axis."""
    ax.set_title(title, fontsize=9)
    
    if is_placeholder:
        # Show placeholder text
        ax.text(0, 0, 0, "PLACEHOLDER", ha='center', va='center', 
                fontsize=12, color='red', weight='bold')
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
    elif mesh is not None and hasattr(mesh, 'triangles') and len(mesh.triangles) > 0:
        # Render actual mesh
        ax.add_collection3d(Poly3DCollection(
            mesh.triangles,
            facecolors=facecolor,
            edgecolors=edgecolor,
            linewidths=0.1,
            alpha=0.8
        ))
        
        # Auto-scale based on mesh bounds
        bounds = mesh.bounds
        center = (bounds[0] + bounds[1]) / 2
        scale = np.max(bounds[1] - bounds[0]) * 0.6
        ax.set_xlim(center[0] - scale, center[0] + scale)
        ax.set_ylim(center[1] - scale, center[1] + scale)
        ax.set_zlim(center[2] - scale, center[2] + scale)
    else:
        ax.text(0, 0, 0, "No mesh", ha='center', va='center', fontsize=10)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
    
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlabel('X', fontsize=7)
    ax.set_ylabel('Y', fontsize=7)
    ax.set_zlabel('Z', fontsize=7)
    ax.tick_params(labelsize=6)


def visualize_model(model_dir: Path, output_path: Path = None):
    """
    Visualize all algorithm results for a single model.
    
    Creates a figure with 5 columns:
    1. Ground Truth
    2. AI Prediction (placeholder)
    3. Marching Cubes
    4. ISO-50 Basic
    5. Volume Graphics (placeholder)
    """
    model_name = model_dir.name
    print(f"Processing {model_name}...")
    
    # Load data
    voxels = load_voxels(model_dir)
    ground_truth = load_ground_truth(model_dir)
    
    # Generate meshes from algorithms
    mc_mesh = voxels_to_mesh_marching_cubes(voxels)  # Auto-detect threshold
    iso50_mesh = voxels_to_mesh_iso50(voxels, sigma=0.5)  # Auto-detect threshold
    
    # Create figure with 5 subplots (high resolution)
    fig = plt.figure(figsize=(25, 6))
    fig.suptitle(f"Algorithm Comparison: {model_name}", fontsize=14, fontweight='bold')
    
    # Column 1: Ground Truth
    ax1 = fig.add_subplot(151, projection='3d')
    render_mesh_to_axis(ax1, ground_truth, "Ground Truth (STL)", 
                        facecolor='lightgreen', edgecolor='darkgreen')
    
    # Column 2: AI Prediction (Voxel2Mesh model)
    ax2 = fig.add_subplot(152, projection='3d')
    try:
        ai_mesh = voxels_to_mesh_ai_cached(voxels)
        render_mesh_to_axis(ax2, ai_mesh, f"AI Prediction\n({len(ai_mesh.vertices)} verts)", 
                            facecolor='gold', edgecolor='darkorange')
    except Exception as e:
        print(f"  Warning: AI prediction failed: {e}")
        render_mesh_to_axis(ax2, None, "AI Prediction\n(Error)", 
                            is_placeholder=True)
    
    # Column 3: Marching Cubes
    ax3 = fig.add_subplot(153, projection='3d')
    render_mesh_to_axis(ax3, mc_mesh, f"Marching Cubes\n({len(mc_mesh.vertices)} verts)",
                        facecolor='coral', edgecolor='darkred')
    
    # Column 4: ISO-50 Basic
    ax4 = fig.add_subplot(154, projection='3d')
    render_mesh_to_axis(ax4, iso50_mesh, f"ISO-50 Basic\n({len(iso50_mesh.vertices)} verts)",
                        facecolor='lightskyblue', edgecolor='navy')
    
    # Column 5: Volume Graphics (Advanced ISO-50)
    ax5 = fig.add_subplot(155, projection='3d')
    try:
        vg_mesh = voxels_to_mesh_vg(voxels)
        render_mesh_to_axis(ax5, vg_mesh, f"Volume Graphics\n(Adv. ISO-50)\n({len(vg_mesh.vertices)} verts)", 
                            facecolor='plum', edgecolor='purple')
    except Exception as e:
        print(f"  Warning: Volume Graphics failed: {e}")
        render_mesh_to_axis(ax5, None, "Volume Graphics\n(Error)", 
                            is_placeholder=True)
    
    plt.tight_layout()
    
    # Save or show
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  Saved to {output_path}")
    else:
        plt.show()
    
    plt.close(fig)


def main():
    """Main function to visualize first 5 models."""
    print("=" * 60)
    print("Algorithm Comparison Visualization")
    print("=" * 60)
    print(f"\nData directory: {DATA_DIR}")
    print(f"Output directory: {OUTPUT_DIR}\n")
    
    # Verify data directory exists
    if not DATA_DIR.exists():
        print(f"ERROR: Data directory not found: {DATA_DIR}")
        return
    
    # Get first 5 models
    models = get_first_n_models(5)
    
    if not models:
        print("ERROR: No models found in validation directory")
        return
    
    print(f"Found {len(models)} models to process:")
    for m in models:
        print(f"  - {m.name}")
    print()
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Process each model
    for model_dir in models:
        output_path = OUTPUT_DIR / f"comparison_{model_dir.name}.png"
        visualize_model(model_dir, output_path)
    
    print("\n" + "=" * 60)
    print("Done! Comparison images saved to:")
    print(f"  {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
