"""
Train slice model on FILLED masks V2 - from scratch.
Uses the new properly-filled dataset with BCE loss.
"""
import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm

# Import model from original training script
from train_slice_model import SliceSuperResNet

# Configuration
CONFIG = {
    "data_dir": os.path.join(os.path.dirname(__file__), "data", "slice_dataset_filled_v2"),
    "batch_size": 8,
    "epochs": 5,
    "lr": 1e-4,
    "input_res": 256,
    "output_res": 1024,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "num_workers": 4
}


class SliceDataset(Dataset):
    """Dataset for slice training pairs."""
    def __init__(self, image_dir, mask_dir, input_res=256, output_res=1024):
        self.image_paths = sorted(glob.glob(os.path.join(image_dir, "*.png")))
        self.mask_dir = mask_dir
        self.input_res = input_res
        self.output_res = output_res
        
        self.input_transform = transforms.Compose([
            transforms.Resize((input_res, input_res)),
            transforms.ToTensor()
        ])
        self.output_transform = transforms.Compose([
            transforms.Resize((output_res, output_res)),
            transforms.ToTensor()
        ])
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = os.path.join(self.mask_dir, os.path.basename(img_path))
        
        voxel_img = Image.open(img_path).convert('L')
        mask_img = Image.open(mask_path).convert('L')
        
        voxel = self.input_transform(voxel_img)
        mask = self.output_transform(mask_img)
        
        return voxel, mask


def train():
    print(f"Training filled slice model v2 from scratch")
    print(f"Device: {CONFIG['device']}")
    print(f"Data: {CONFIG['data_dir']}")
    
    # Dataset
    image_dir = os.path.join(CONFIG['data_dir'], "images")
    mask_dir = os.path.join(CONFIG['data_dir'], "masks")
    
    dataset = SliceDataset(image_dir, mask_dir, CONFIG['input_res'], CONFIG['output_res'])
    print(f"Dataset size: {len(dataset)}")
    
    # Split train/val
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], 
                              shuffle=True, num_workers=CONFIG['num_workers'])
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], 
                            shuffle=False, num_workers=CONFIG['num_workers'])
    
    # Model - train from scratch
    model = SliceSuperResNet().to(CONFIG['device'])
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['lr'])
    
    best_val_loss = float('inf')
    save_path = os.path.join(os.path.dirname(__file__), "best_filled_slice_model_v2.pth")
    
    for epoch in range(CONFIG['epochs']):
        # Training
        model.train()
        train_loss = 0.0
        for voxels, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']} Train"):
            voxels = voxels.to(CONFIG['device'])
            masks = masks.to(CONFIG['device'])
            
            optimizer.zero_grad()
            outputs = model(voxels)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for voxels, masks in val_loader:
                voxels = voxels.to(CONFIG['device'])
                masks = masks.to(CONFIG['device'])
                outputs = model(voxels)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        print(f"Epoch {epoch+1}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved best model (val_loss: {val_loss:.4f})")
    
    print(f"\nTraining complete! Best val loss: {best_val_loss:.4f}")
    print(f"Model saved to: {save_path}")


if __name__ == "__main__":
    train()
