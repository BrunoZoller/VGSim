"""
SliceAI Pipeline - Voxel to Mesh Reconstruction

This is a standalone pipeline that converts 256³ voxel grids to 3D meshes
using a trained neural network to predict filled slices along each axis,
then combines them using simple averaging.

Usage:
    python reconstruct.py --input path/to/voxels.npy --output output_mesh.stl
"""
import os
import argparse
import torch
import torch.nn as nn
import numpy as np
import trimesh
from skimage import measure
from torchvision import transforms
from PIL import Image


# ============================================================================
# Model Architecture (exact copy from train_slice_model.py)
# ============================================================================

class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)


class SliceSuperResNet(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Encoder (256 -> 128 -> 64 -> 32 -> 16)
        self.enc1 = ConvBlock(1, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(64, 128)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = ConvBlock(128, 256)
        self.pool4 = nn.MaxPool2d(2)
        
        # Bottleneck (16x16)
        self.bottleneck = ConvBlock(256, 512)
        
        # Decoder (Back to 256x256)
        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec4 = ConvBlock(512, 256)  # 256 + 256
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = ConvBlock(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = ConvBlock(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = ConvBlock(64, 32)
        
        # Super-Resolution Head (256 -> 512 -> 1024)
        self.sr_up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)  # -> 512
        self.sr_conv1 = ConvBlock(16, 16)
        self.sr_up2 = nn.ConvTranspose2d(16, 8, 2, stride=2)  # -> 1024
        self.sr_conv2 = nn.Sequential(
            nn.Conv2d(8, 8, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 1),  # Final output
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        e3 = self.enc3(p2)
        p3 = self.pool3(e3)
        e4 = self.enc4(p3)
        p4 = self.pool4(e4)
        
        # Bottleneck
        b = self.bottleneck(p4)
        
        # Decoder (U-Net style connections)
        d4 = self.up4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        # Super-Res Head
        s1 = self.sr_up1(d1)  # 512x512
        s1 = self.sr_conv1(s1)
        s2 = self.sr_up2(s1)  # 1024x1024
        out = self.sr_conv2(s2)
        
        return out


# ============================================================================
# Reconstruction Pipeline
# ============================================================================

def predict_filled_slices(model, voxels, axis, device):
    """Predict filled slices for a given axis."""
    transform = transforms.ToTensor()
    volume = np.zeros((256, 256, 256), dtype=np.float32)
    
    with torch.no_grad():
        for i in range(256):
            if axis == 0:
                voxel_slice = voxels[i, :, :]
            elif axis == 1:
                voxel_slice = voxels[:, i, :]
            else:
                voxel_slice = voxels[:, :, i]
            
            if voxel_slice.max() < 0.01:
                continue
            
            voxel_img = (voxel_slice * 255).astype(np.uint8)
            voxel_pil = Image.fromarray(voxel_img)
            input_tensor = transform(voxel_pil).unsqueeze(0).to(device)
            
            pred_tensor = model(input_tensor)
            pred_np = pred_tensor.squeeze().cpu().numpy()
            
            # Downsample prediction to 256x256
            pred_pil = Image.fromarray((pred_np * 255).astype(np.uint8))
            pred_256 = pred_pil.resize((256, 256), Image.BILINEAR)
            pred_arr = np.array(pred_256) / 255.0
            
            if axis == 0:
                volume[i, :, :] = pred_arr
            elif axis == 1:
                volume[:, i, :] = pred_arr
            else:
                volume[:, :, i] = pred_arr
    
    return volume


def reconstruct_mesh(voxels, model, device, threshold=0.5):
    """
    Full reconstruction pipeline:
    1. Predict filled slices from all 3 axes
    2. Average the volumes
    3. Extract mesh using marching cubes
    """
    print("Predicting axis 0 (X)...")
    vol_x = predict_filled_slices(model, voxels, 0, device)
    
    print("Predicting axis 1 (Y)...")
    vol_y = predict_filled_slices(model, voxels, 1, device)
    
    print("Predicting axis 2 (Z)...")
    vol_z = predict_filled_slices(model, voxels, 2, device)
    
    print("Combining volumes (simple average)...")
    combined = (vol_x + vol_y + vol_z) / 3.0
    
    print("Extracting mesh...")
    verts, faces, _, _ = measure.marching_cubes(combined, level=threshold)
    
    # Normalize to [-0.5, 0.5] range
    verts = verts / 256 - 0.5
    
    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    print(f"Mesh created: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
    
    return mesh


def visualize_mesh(mesh, title="Reconstructed Mesh", save_path=None):
    """Visualize mesh using matplotlib."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    ax.plot_trisurf(
        mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.vertices[:, 2],
        triangles=mesh.faces, color='orchid', alpha=0.9, 
        edgecolor='none', shade=True
    )
    
    ax.set_title(f"{title}\n({len(mesh.faces)} faces)")
    ax.axis('off')
    ax.view_init(elev=20, azim=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="SliceAI: Voxel to Mesh Reconstruction")
    parser.add_argument("--input", "-i", required=True, help="Path to input voxels.npy file")
    parser.add_argument("--output", "-o", required=True, help="Path to output mesh file (.stl, .ply, .obj)")
    parser.add_argument("--model", "-m", default=None, help="Path to model weights (default: model.pth in script directory)")
    parser.add_argument("--threshold", "-t", type=float, default=0.5, help="Marching cubes threshold (default: 0.5)")
    parser.add_argument("--device", "-d", default=None, help="Device to use (cuda/cpu, default: auto)")
    parser.add_argument("--visualize", "-v", action="store_true", help="Show 3D visualization of the result")
    parser.add_argument("--save-vis", default=None, help="Save visualization to image file")
    args = parser.parse_args()
    
    # Device
    if args.device:
        device = args.device
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Model path
    if args.model:
        model_path = args.model
    else:
        model_path = os.path.join(os.path.dirname(__file__), "model.pth")
    
    if not os.path.exists(model_path):
        print(f"Error: Model file not found: {model_path}")
        return
    
    # Load model
    print(f"Loading model from {model_path}...")
    model = SliceSuperResNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Load voxels
    print(f"Loading voxels from {args.input}...")
    voxels = np.load(args.input)
    
    if voxels.shape != (256, 256, 256):
        print(f"Error: Expected voxel shape (256, 256, 256), got {voxels.shape}")
        return
    
    # Reconstruct
    mesh = reconstruct_mesh(voxels, model, device, args.threshold)
    
    # Save
    print(f"Saving mesh to {args.output}...")
    mesh.export(args.output)
    print("Done!")
    
    # Visualize if requested
    if args.visualize or args.save_vis:
        input_name = os.path.splitext(os.path.basename(args.input))[0]
        visualize_mesh(mesh, title=f"SliceAI Reconstruction: {input_name}", save_path=args.save_vis)


if __name__ == "__main__":
    main()
