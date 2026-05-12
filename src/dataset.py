# =============================================================================
#  dataset.py — Dataset and DataLoader Utilities
#  Handles:
#    • FER2013+ ImageFolder loading (train / test)
#    • Transform pipelines for baseline CNN and ResNet18
#    • Sample CSV inference dataset
# =============================================================================

import os
import csv
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms


# =============================================================================
#  CLASS MAPPING
# =============================================================================

EMOTION_CLASSES = ['angry','contempt','disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
CLASS_TO_IDX    = {c: i for i, c in enumerate(EMOTION_CLASSES)}
IDX_TO_CLASS    = {i: c for i, c in enumerate(EMOTION_CLASSES)}


# =============================================================================
#  TRANSFORM PIPELINES
# =============================================================================

def get_transforms(model_name: str, augment: bool = True, cfg: dict = None):
    """
    Returns appropriate transform pipeline based on model type.

    ResNet18  → 224×224, grayscale replicated to 3ch, ImageNet normalization
    Baseline  → 48×48,   true grayscale (1ch),        simple normalization
    """
    if model_name == 'resnet18':
        mean = cfg['normalization']['mean'] if cfg else [0.485, 0.456, 0.406]
        std  = cfg['normalization']['std']  if cfg else [0.229, 0.224, 0.225]
        rot  = cfg['augmentation']['random_rotation'] if cfg else 15

        if augment:
            return transforms.Compose([
                transforms.Grayscale(num_output_channels=3),  # 1ch → 3ch copy
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(rot),
                transforms.ColorJitter(brightness=0.3, contrast=0.3),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
        else:
            return transforms.Compose([
                transforms.Grayscale(num_output_channels=3),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])

    elif model_name == 'baseline_cnn':
        if augment:
            return transforms.Compose([
                transforms.Grayscale(),                        # ensure 1ch
                transforms.Resize((48, 48)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ])
        else:
            return transforms.Compose([
                transforms.Grayscale(),
                transforms.Resize((48, 48)),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ])

    else:
        raise ValueError(f"Unknown model_name: {model_name}")


# =============================================================================
#  IMAGEFOLDER DATASETS (train / test)
# =============================================================================

def get_dataloaders(cfg: dict):
    """
    Build train and test DataLoaders from FER2013+ ImageFolder structure.

    Expected directory layout:
        data/fer2013/train/angry/...
        data/fer2013/train/happy/...
        ...
        data/fer2013/test/angry/...
        ...
    """
    model_name = cfg['model']['name']
    batch_size = cfg['training']['batch_size']
    num_workers = cfg['data']['num_workers']
    pin_memory  = cfg['data']['pin_memory']

    train_transform = get_transforms(model_name, augment=True,  cfg=cfg)
    test_transform  = get_transforms(model_name, augment=False, cfg=cfg)

    train_dataset = datasets.ImageFolder(
        root=cfg['data']['train_dir'],
        transform=train_transform
    )
    test_dataset = datasets.ImageFolder(
        root=cfg['data']['test_dir'],
        transform=test_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    print(f"Train samples : {len(train_dataset):,}")
    print(f"Test  samples : {len(test_dataset):,}")
    print(f"Classes       : {train_dataset.classes}")

    return train_loader, test_loader


# =============================================================================
#  SAMPLE CSV INFERENCE DATASET
#  For the sample_data.csv — used in inference.py and notebook demo
# =============================================================================

class FERSampleDataset(Dataset):
    """
    Lightweight dataset that reads image paths (and optional labels)
    from a CSV file for inference demo.

    CSV format:
        image_path,true_label
        data/samples/img1.jpg,happy
        data/samples/img2.jpg,sad
        ...
    """

    def __init__(self, csv_path: str, model_name: str = 'resnet18', cfg: dict = None):
        self.samples   = []
        self.transform = get_transforms(model_name, augment=False, cfg=cfg)

        with open(csv_path, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.samples.append({
                    'image_path': row['image_path'],
                    'true_label': row.get('true_label', 'unknown'),
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        image = Image.open(item['image_path']).convert('L')  # load as grayscale
        if self.transform:
            image = self.transform(image)
        return image, item['true_label'], item['image_path']
