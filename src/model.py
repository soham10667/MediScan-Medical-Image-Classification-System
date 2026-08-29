import torch
import torch.nn as nn
from torchvision import models

class MediScanResNet50(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.4, freeze_backbone=True):
        super(MediScanResNet50, self).__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.resnet = models.resnet50(weights=weights)
        
        if freeze_backbone:
            for param in self.resnet.parameters():
                param.requires_grad = False
            # Unfreeze layer4 so Grad-CAM can compute backward gradients
            for param in self.resnet.layer4.parameters():
                param.requires_grad = True
                
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate / 2),
            nn.Linear(256, num_classes)
        )
        
    def unfreeze_later_layers(self):
        for param in self.resnet.layer4.parameters():
            param.requires_grad = True
        for param in self.resnet.fc.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.resnet(x)


class MediScanEfficientNet(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.3):
        super(MediScanEfficientNet, self).__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.effnet = models.efficientnet_b0(weights=weights)
        
        in_features = self.effnet.classifier[1].in_features
        self.effnet.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )
        
    def forward(self, x):
        return self.effnet(x)

def get_model(architecture="resnet50", num_classes=2, pretrained=True, dropout_rate=0.4):
    if architecture.lower() == "resnet50":
        return MediScanResNet50(num_classes=num_classes, pretrained=pretrained, dropout_rate=dropout_rate)
    elif architecture.lower() in ["efficientnet", "efficientnet_b0"]:
        return MediScanEfficientNet(num_classes=num_classes, pretrained=pretrained, dropout_rate=dropout_rate)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
