import trimesh
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection

def render_comparison(original_path, recon_path, output_path):
    orig = trimesh.load(original_path, force='mesh')
    
    # Check if reconstruction is Mesh, PointCloud or Lines
    is_pcd = False
    is_lines = False
    lines = []
    
    if recon_path.endswith('.ply'):
        recon = trimesh.load(recon_path, force='point_cloud')
        is_pcd = True
    elif recon_path.endswith('.npz'):
        # Load Vector Lines
        data = np.load(recon_path, allow_pickle=True)
        lines = data['lines'] # List of (N, 3) arrays
        recon = None # No trimesh object
        is_lines = True
    else:
        recon = trimesh.load(recon_path, force='mesh')
        is_pcd = False
    
    # Render with Matplotlib (simple)
    fig = plt.figure(figsize=(10, 5))
    
    # Original
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.plot_trisurf(orig.vertices[:,0], orig.vertices[:,1], orig.vertices[:,2], triangles=orig.faces,
                     color='lightblue', alpha=0.8, edgecolor='none')
    ax1.set_title(f"Original (Faces: {len(orig.faces)})")
    ax1.axis('off')
    
    # Reconstruction
    ax2 = fig.add_subplot(122, projection='3d')
    
    if is_lines:
        print(f"Plotting {len(lines)} lines...")
        # Use simple plot loop to avoid matplotlib internal errors with Collection3d
        for line in lines:
            # line is (N, 3)
            ax2.plot(line[:,0], line[:,1], line[:,2], color='lightgreen', linewidth=0.5, alpha=0.8)
        
        # Manually set limits
        all_pts = np.vstack(lines)
        ax2.set_xlim(all_pts[:,0].min(), all_pts[:,0].max())
        ax2.set_ylim(all_pts[:,1].min(), all_pts[:,1].max())
        ax2.set_zlim(all_pts[:,2].min(), all_pts[:,2].max())
        
        ax2.set_title(f"Reconstruction (Lines: {len(lines)})")
        
    elif is_pcd:
        points = recon.vertices
        # Subsample for Matplotlib speed
        if len(points) > 5000:
            indices = np.random.choice(len(points), 5000, replace=False)
            points = points[indices]
            
        ax2.scatter(points[:,0], points[:,1], points[:,2], s=4, c='lightgreen', alpha=0.5)
        ax2.set_title(f"Reconstruction (Points: {len(recon.vertices)})")
    
    elif recon is not None and len(recon.vertices) > 0:
        ax2.plot_trisurf(recon.vertices[:,0], recon.vertices[:,1], recon.vertices[:,2], triangles=recon.faces,
                         color='lightgreen', alpha=0.8, edgecolor='none')
        ax2.set_title(f"Reconstruction (Faces: {len(recon.faces)})")
    else:
        ax2.set_title("Reconstruction Empty")
        
    # Match limits
    # Matplotlib auto-scaling can be weird.
    
    ax2.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved comparison to {output_path}")

if __name__ == "__main__":
    render_comparison(
        r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myOwnApproach\data\training_pairs2.3\model_000003\mesh.stl",
        r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI\reconstructed_model_000003_lines.npz",
        r"c:\Users\firep\Documents\New World\VolumeGraphicSimulation\myApproachV2\Slice AI\reconstruction_comparison_000003_lines.png"
    )
