# =============================================================================
#  model.py — Model Definitions
#  Contains:
#    1. BaselineCNN  — custom CNN trained from scratch (Assignment baseline)
#    2. ResNet18FER  — pretrained ResNet18 with 3-stage fine-tuning support
# =============================================================================

import torch
import torch.nn as nn
from torchvision import models


# =============================================================================
#  1. BASELINE CNN
#  Simple custom CNN architecture — matches the baseline experiment exactly
# =============================================================================

class BaselineCNN(nn.Module):
    """
    Custom CNN built from scratch for FER2013+.
    Input:  (B, 1, 48, 48) grayscale images
    Output: (B, num_classes) logits
    """

    def __init__(self, num_classes=7, dropout=0.5):
        super(BaselineCNN, self).__init__()

        # ── Convolutional Blocks ──────────────────────────────────────────────
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),          # 48→24
            nn.Dropout2d(0.25),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),          # 24→12
            nn.Dropout2d(0.25),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),          # 12→6
            nn.Dropout2d(0.25),
        )

        # ── Classifier ────────────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# =============================================================================
#  2. RESNET18 FOR FER
#  Pretrained ResNet18 adapted for FER2013+
#  Supports 3-stage progressive unfreezing
# =============================================================================

class ResNet18FER(nn.Module):
    """
    Pretrained ResNet18 fine-tuned for FER2013+.
    Input:  (B, 3, 224, 224) — grayscale replicated to 3 channels
    Output: (B, num_classes) logits

    3-Stage Training Strategy:
        Stage 1 (epochs  1– 8): head only        — backbone fully frozen
        Stage 2 (epochs  9–20): layer4 + head    — rest frozen
        Stage 3 (epochs 21+  ): full fine-tune   — nothing frozen
    """

    def __init__(self, num_classes=7, dropout=0.5, pretrained=True):
        super(ResNet18FER, self).__init__()

        # Load pretrained ResNet18
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)

        # ── Extract backbone sections for easy stage control ──────────────────
        self.conv1   = backbone.conv1
        self.bn1     = backbone.bn1
        self.relu    = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1  = backbone.layer1
        self.layer2  = backbone.layer2
        self.layer3  = backbone.layer3
        self.layer4  = backbone.layer4
        self.avgpool = backbone.avgpool

        # ── Replace classifier head for FER ───────────────────────────────────
        in_features = backbone.fc.in_features   # 512 for ResNet18
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes)
        )

        # Start fully frozen (Stage 1)
        self.set_stage(1)

    # ── Forward Pass ──────────────────────────────────────────────────────────
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

    # ── Stage Control ─────────────────────────────────────────────────────────
    def set_stage(self, stage: int):
        """
        Freeze/unfreeze layers according to training stage.
        Stage 1: freeze everything except fc head
        Stage 2: unfreeze layer4 + fc head
        Stage 3: unfreeze entire network
        """
        # Freeze all backbone layers first
        backbone_parts = [self.conv1, self.bn1, self.layer1,
                          self.layer2, self.layer3, self.layer4]
        for part in backbone_parts:
            for param in part.parameters():
                param.requires_grad = False

        if stage == 1:
            # Only head trains
            print("Stage 1: Training head only — backbone frozen")

        elif stage == 2:
            # Unfreeze layer4
            for param in self.layer4.parameters():
                param.requires_grad = True
            print("Stage 2: Training layer4 + head — rest frozen")

        elif stage == 3:
            # Unfreeze everything
            for part in backbone_parts:
                for param in part.parameters():
                    param.requires_grad = True
            print("Stage 3: Full fine-tuning — all layers unfrozen")

        # Head always trains
        for param in self.fc.parameters():
            param.requires_grad = True

    def get_optimizer_params(self, stage: int, cfg: dict):
        """
        Return parameter groups with differential learning rates per stage.
        Prevents pretrained weights from being overwritten too quickly.
        """
        if stage == 1:
            return [{'params': self.fc.parameters(),
                     'lr': cfg['stage1_lr_head']}]

        elif stage == 2:
            return [
                {'params': self.layer4.parameters(),
                 'lr': cfg['stage2_lr_layer4']},
                {'params': self.fc.parameters(),
                 'lr': cfg['stage2_lr_head']},
            ]

        elif stage == 3:
            backbone_params = []
            for part in [self.conv1, self.bn1, self.layer1,
                         self.layer2, self.layer3, self.layer4]:
                backbone_params += list(part.parameters())
            return [
                {'params': backbone_params,
                 'lr': cfg['stage3_lr_backbone']},
                {'params': self.fc.parameters(),
                 'lr': cfg['stage3_lr_head']},
            ]


# =============================================================================
#  FACTORY FUNCTION — build model from config
# =============================================================================

def build_model(cfg: dict) -> nn.Module:
    """
    Instantiate model from config.yaml settings.
    Usage:
        model = build_model(cfg['model'])
    """
    name        = cfg.get('name', 'resnet18')
    num_classes = cfg.get('num_classes', 7)
    dropout     = cfg.get('dropout', 0.5)
    pretrained  = cfg.get('pretrained', True)

    if name == 'resnet18':
        model = ResNet18FER(num_classes=num_classes,
                            dropout=dropout,
                            pretrained=pretrained)
    elif name == 'baseline_cnn':
        model = BaselineCNN(num_classes=num_classes,
                            dropout=dropout)
    else:
        raise ValueError(f"Unknown model name: {name}. "
                         f"Choose 'resnet18' or 'baseline_cnn'.")

    total_params = sum(p.numel() for p in model.parameters())
    trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model     : {name}")
    print(f"Total params    : {total_params:,}")
    print(f"Trainable params: {trainable:,}")

    return model
