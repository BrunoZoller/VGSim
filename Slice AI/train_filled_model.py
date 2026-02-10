"""
Train slice model on FILLED masks with improved training.
Uses Dice + BCE loss, data augmentation, and more epochs.
"""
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

# Import model from original training script
from train_slice_model import SliceSuperResNet

# Configuration - improved settings
CONFIG = {
    "data_dir": os.path.join(os.path.dirname(__file__), "data", "slice_dataset_filled"),
    "batch_size": 8,
    "epochs": 10,  # Fine-tuning needs fewer epochs
    "lr": 5e-5,    # Lower learning rate
    "input_res": 256,
    "output_res": 1024,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "num_workers": 4
}


class DiceBCELoss(nn.Module):
    """Combined Dice and BCE loss for better segmentation."""
    def __init__(self, dice_weight=0.5):
        super().__init__()
        self.bce = nn.BCELoss()
        self.dice_weight = dice_weight
        
    def dice_loss(self, pred, target, smooth=1.0):
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        intersection = (pred_flat * target_flat).sum()
        return 1 - (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    
    def forward(self, pred, target):
        bce = self.bce(pred, target)
        dice = self.dice_loss(pred, target)
        return (1 - self.dice_weight) * bce + self.dice_weight * dice


class SliceDataset(Dataset):
    def __init__(self, data_dir, split='train', split_ratio=0.9, augment=True):
        self.image_dir = os.path.join(data_dir, "images")
        self.mask_dir = os.path.join(data_dir, "masks")
        self.augment = augment and (split == 'train')
        
        all_files = sorted(glob.glob(os.path.join(self.image_dir, "*.png")))
        
        # Shuffle and split
        random.seed(42)
        random.shuffle(all_files)
        
        split_idx = int(len(all_files) * split_ratio)
        if split == 'train':
            self.files = all_files[:split_idx]
        else:
            self.files = all_files[split_idx:]
            self.augment = False
            
        print(f"Dataset ({split}): {len(self.files)} samples, augment={self.augment}")

        self.input_transform = transforms.Compose([
            transforms.ToTensor(),
        ])
        self.target_transform = transforms.Compose([
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = self.files[idx]
        fname = os.path.basename(img_path)
        mask_path = os.path.join(self.mask_dir, fname)
        
        voxel = Image.open(img_path).convert("L")
        if voxel.size != (CONFIG['input_res'], CONFIG['input_res']):
            voxel = voxel.resize((CONFIG['input_res'], CONFIG['input_res']))
            
        try:
            mask = Image.open(mask_path).convert("L")
        except:
            mask = Image.new("L", (CONFIG['output_res'], CONFIG['output_res']))
        
        # Data augmentation
        if self.augment:
            if random.random() > 0.5:
                voxel = voxel.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() > 0.5:
                voxel = voxel.transpose(Image.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
            if random.random() > 0.5:
                angle = random.choice([90, 180, 270])
                voxel = voxel.rotate(angle)
                mask = mask.rotate(angle)

        return self.input_transform(voxel), self.target_transform(mask)


def train():
    print(f"Running on {CONFIG['device']}")
    print(f"Using dataset: {CONFIG['data_dir']}")
    print(f"Training for {CONFIG['epochs']} epochs with lr={CONFIG['lr']}")
    
    train_dataset = SliceDataset(CONFIG['data_dir'], split='train', augment=True)
    val_dataset = SliceDataset(CONFIG['data_dir'], split='val', augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=CONFIG['num_workers'])
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=CONFIG['num_workers'])
    
    model = SliceSuperResNet().to(CONFIG['device'])
    
    # Fine-tune from previous model
    pretrained_path = os.path.join(os.path.dirname(__file__), "best_filled_slice_model.pth")
    if os.path.exists(pretrained_path):
        print(f"Loading pretrained weights from {pretrained_path}")
        model.load_state_dict(torch.load(pretrained_path, map_location=CONFIG['device']))
    else:
        print("No pretrained model found, training from scratch")
    
    criterion = DiceBCELoss(dice_weight=0.5)
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=1e-4)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['epochs'])
    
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
        scheduler.step()
        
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
        current_lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch+1} - Train: {avg_train_loss:.4f}, Val: {avg_val_loss:.4f}, LR: {current_lr:.6f}")
        
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            save_path = os.path.join(os.path.dirname(__file__), "best_filled_slice_model_v2.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Saved best model to {save_path}")


if __name__ == "__main__":
    train()
