"""
Simple 3D visualization of all contour lines from slice predictions.
Shows the raw contour output to verify shape recognition.
"""
import numpy as np
import trimesh
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

def visualize_contour_lines_3d(npz_path, original_path, output_path):
    """Plot all contour lines in 3D alongside the original mesh."""
    
    # Load contours
    data = np.load(npz_path, allow_pickle=True)
    lines = data['lines']
    print(f"Loaded {len(lines)} contour lines")
    
    # Load original mesh
    orig = trimesh.load(original_path, force='mesh')
    
    # Create figure with two subplots
    fig = plt.figure(figsize=(14, 7))
    
    # Original mesh
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot_trisurf(
        orig.vertices[:, 0], orig.vertices[:, 1], orig.vertices[:, 2],
        triangles=orig.faces, color='lightblue', alpha=0.8, edgecolor='none'
    )
    ax1.set_title(f"Ground Truth ({len(orig.faces)} faces)")
    ax1.axis('off')
    
    # Contour lines
    ax2 = fig.add_subplot(122, projection='3d')
    
    # Plot all lines
    for line in lines:
        if len(line) >= 2:
            ax2.plot(line[:, 0], line[:, 1], line[:, 2], 
                     color='green', linewidth=0.5, alpha=0.7)
    
    # Set axis limits based on all points
    all_points = np.vstack([l for l in lines if len(l) >= 2])
    ax2.set_xlim(all_points[:, 0].min(), all_points[:, 0].max())
    ax2.set_ylim(all_points[:, 1].min(), all_points[:, 1].max())
    ax2.set_zlim(all_points[:, 2].min(), all_points[:, 2].max())
    
    ax2.set_title(f"AI Predicted Contours ({len(lines)} lines)")
    ax2.axis('off')
    
    # Match view angles
    for ax in [ax1, ax2]:
        ax.view_init(elev=20, azim=45)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Saved to {output_path}")
    plt.close()


def visualize_with_pyvista(npz_path, original_path, output_path):
    """Use PyVista for better 3D rendering if available."""
    try:
        import pyvista as pv
        pv.OFF_SCREEN = True
    except ImportError:
        print("PyVista not available, using matplotlib")
        visualize_contour_lines_3d(npz_path, original_path, output_path)
        return
    
    # Load contours
    data = np.load(npz_path, allow_pickle=True)
    lines = data['lines']
    
    # Load original mesh
    orig = trimesh.load(original_path, force='mesh')
    orig_pv = pv.wrap(orig)
    
    # Create plotter with two views
    plotter = pv.Plotter(shape=(1, 2), off_screen=True, window_size=(1400, 700))
    
    # Original mesh
    plotter.subplot(0, 0)
    plotter.add_mesh(orig_pv, color='lightblue', opacity=0.9)
    plotter.add_title("Ground Truth")
    
    # Contour lines
    plotter.subplot(0, 1)
    for line in lines:
        if len(line) >= 2:
            poly = pv.lines_from_points(line)
            plotter.add_mesh(poly, color='green', line_width=1, opacity=0.8)
    plotter.add_title("AI Predicted Contours")
    
    # Link cameras for synchronized rotation
    plotter.link_views()
    
    # Take screenshot
    plotter.screenshot(output_path)
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    base_dir = r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI"
    data_dir = r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myOwnApproach\data\training_pairs2.3"
    
    npz_path = os.path.join(base_dir, "reconstructed_model_000003_lines.npz")
    original_path = os.path.join(data_dir, "model_000003", "mesh.stl")
    output_path = os.path.join(base_dir, "contour_lines_comparison.png")
    
    # Try pyvista first, fall back to matplotlib
    visualize_with_pyvista(npz_path, original_path, output_path)
