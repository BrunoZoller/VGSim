import os
import glob
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm

# --- Configuration ---
CONFIG = {
    "data_dir": os.path.join(os.path.dirname(__file__), "data", "slice_dataset"),
    "batch_size": 8, # Adjust based on VRAM
    "epochs": 5,     # Small run for verification
    "lr": 1e-4,
    "input_res": 256,
    "output_res": 1024,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "num_workers": 4
}

# --- Dataset ---
class SliceDataset(Dataset):
    def __init__(self, data_dir, split='train', split_ratio=0.9):
        self.image_dir = os.path.join(data_dir, "images")
        self.mask_dir = os.path.join(data_dir, "masks")
        
        all_files = sorted(glob.glob(os.path.join(self.image_dir, "*.png")))
        
        # Shuffle and split
        random.seed(42)
        random.shuffle(all_files)
        
        split_idx = int(len(all_files) * split_ratio)
        if split == 'train':
            self.files = all_files[:split_idx]
        else:
            self.files = all_files[split_idx:]
            
        print(f"Dataset ({split}): {len(self.files)} samples")

        self.input_transform = transforms.Compose([
            transforms.ToTensor(), # 0-1
        ])
        self.target_transform = transforms.Compose([
            transforms.ToTensor(), # 0-1
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = self.files[idx]
        fname = os.path.basename(img_path)
        mask_path = os.path.join(self.mask_dir, fname)
        
        # Load Voxel Slice (Input)
        voxel = Image.open(img_path).convert("L")
        # Ensure 256x256 (should be already, but safety first)
        if voxel.size != (CONFIG['input_res'], CONFIG['input_res']):
            voxel = voxel.resize((CONFIG['input_res'], CONFIG['input_res']))
            
        # Load Mask (Target)
        try:
            mask = Image.open(mask_path).convert("L")
            # Should be 1024x1024
        except:
             # Fallback for missing masks (should rely on filter)
             mask = Image.new("L", (CONFIG['output_res'], CONFIG['output_res']))

        return self.input_transform(voxel), self.target_transform(mask)

# --- Model: U-Net + SuperRes Head ---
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
        self.dec4 = ConvBlock(512, 256) # 256 + 256
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = ConvBlock(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = ConvBlock(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = ConvBlock(64, 32)
        
        # Super-Resolution Head (256 -> 512 -> 1024)
        self.sr_up1 = nn.ConvTranspose2d(32, 16, 2, stride=2) # -> 512
        self.sr_conv1 = ConvBlock(16, 16)
        self.sr_up2 = nn.ConvTranspose2d(16, 8, 2, stride=2) # -> 1024
        self.sr_conv2 = nn.Sequential(
            nn.Conv2d(8, 8, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 1), # Final output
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
        
        # Output here is 256x256, channels=32
        
        # Super-Res Head
        s1 = self.sr_up1(d1) # 512x512
        s1 = self.sr_conv1(s1)
        s2 = self.sr_up2(s1) # 1024x1024
        out = self.sr_conv2(s2)
        
        return out

# --- Training Loop ---
def train():
    print(f"Running on {CONFIG['device']}")
    
    train_dataset = SliceDataset(CONFIG['data_dir'], split='train')
    val_dataset = SliceDataset(CONFIG['data_dir'], split='val')
    
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=CONFIG['num_workers'])
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=CONFIG['num_workers'])
    
    model = SliceSuperResNet().to(CONFIG['device'])
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['lr'])
    
    best_loss = float('inf')
    
    for epoch in range(CONFIG['epochs']):
        model.train()
        train_loss = 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']}")
        
        for voxels, masks in loop:
            voxels = voxels.to(CONFIG['device'])
            masks = masks.to(CONFIG['device'])
            
            optimizer.zero_grad()
            outputs = model(voxels)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())
            
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for voxels, masks in val_loader:
                voxels = voxels.to(CONFIG['device'])
                masks = masks.to(CONFIG['device'])
                outputs = model(voxels)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        print(f"Epoch {epoch+1} - Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            save_path = os.path.join(os.path.dirname(__file__), "best_slice_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Saved best model to {save_path}")

if __name__ == "__main__":
    train()
