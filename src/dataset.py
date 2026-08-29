import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

CLASSES = ["Normal", "Pneumonia"]

class MedicalImageDataset(Dataset):
    """Custom Dataset for Medical Image Classification (Chest X-Ray / Skin Lesion)"""
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.samples = []
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(CLASSES)}
        self.idx_to_class = {i: cls_name for i, cls_name in enumerate(CLASSES)}
        
        self._load_samples()

    def _load_samples(self):
        if not os.path.exists(self.data_dir):
            return
        for cls_name in CLASSES:
            cls_dir = os.path.join(self.data_dir, cls_name)
            if os.path.exists(cls_dir):
                for img_name in os.listdir(cls_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.dcm')):
                        img_path = os.path.join(cls_dir, img_name)
                        self.samples.append((img_path, self.class_to_idx[cls_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, label, img_path

def get_dataloaders(train_dir, val_dir, test_dir, train_transform, eval_transform, batch_size=16, num_workers=0):
    train_dataset = MedicalImageDataset(train_dir, transform=train_transform)
    val_dataset = MedicalImageDataset(val_dir, transform=eval_transform)
    test_dataset = MedicalImageDataset(test_dir, transform=eval_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader, test_loader, train_dataset.class_to_idx
