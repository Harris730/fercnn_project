# =============================================================================
#  utils.py — Training Utilities
#  Contains:
#    • train_epoch       — single epoch training loop
#    • evaluate          — validation / test evaluation
#    • EarlyStopping     — patience-based early stopping
#    • save_checkpoint   — save best model weights
#    • load_checkpoint   — load saved weights for inference
#    • plot_curves       — training curve visualization
#    • compute_metrics   — full evaluation metrics
#    • save_metrics      — save results to JSON
# =============================================================================

import os
import json
import csv
import time

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
    cohen_kappa_score,
)

EMOTION_CLASSES = ['angry', 'contempt', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']


# =============================================================================
#  TRAINING
# =============================================================================

def train_epoch(model, loader, criterion, optimizer, device, scaler=None):
    """
    Run one full training epoch.
    Returns average training loss.
    """
    model.train()
    total_loss = 0.0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        if scaler is not None:
            # Mixed precision training
            with torch.amp.autocast(device_type='cuda'):
                outputs = model(images)
                loss    = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


# =============================================================================
#  EVALUATION
# =============================================================================

def evaluate(model, loader, criterion, device):
    """
    Evaluate model on a dataloader.
    Returns (val_accuracy, val_loss).
    """
    model.eval()
    total_loss    = 0.0
    correct_top1  = 0
    total         = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss    = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct_top1 += predicted.eq(labels).sum().item()
            total        += labels.size(0)

    val_loss = total_loss / total
    val_acc  = correct_top1 / total
    return val_acc, val_loss


# =============================================================================
#  EARLY STOPPING
# =============================================================================

class EarlyStopping:
    """
    Stops training when validation accuracy does not improve
    for `patience` consecutive epochs.
    """

    def __init__(self, patience: int = 12, min_delta: float = 1e-4):
        self.patience         = patience
        self.min_delta        = min_delta
        self.best_acc         = 0.0
        self.no_improve_count = 0
        self.should_stop      = False

    def step(self, val_acc: float) -> bool:
        """
        Call after each epoch.
        Returns True if training should stop.
        """
        if val_acc > self.best_acc + self.min_delta:
            self.best_acc         = val_acc
            self.no_improve_count = 0
        else:
            self.no_improve_count += 1
            if self.no_improve_count >= self.patience:
                self.should_stop = True

        return self.should_stop


# =============================================================================
#  CHECKPOINT SAVING / LOADING
# =============================================================================

def save_checkpoint(model, optimizer, epoch, val_acc, path: str):
    """Save model checkpoint with metadata."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'epoch':                epoch,
        'model_state_dict':     model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_acc':              val_acc,
    }, path)
    print(f"  ✅ Checkpoint saved → {path}  (val_acc={val_acc:.4f})")


def load_checkpoint(model, path: str, device):
    """Load model weights from checkpoint for inference."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Loaded checkpoint from {path}")
    print(f"   Epoch    : {checkpoint.get('epoch', 'N/A')}")
    print(f"   Val Acc  : {checkpoint.get('val_acc', 'N/A'):.4f}")
    return model


# =============================================================================
#  TRAINING LOG (CSV)
# =============================================================================

class TrainingLogger:
    """Logs per-epoch metrics to a CSV file."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'stage', 'train_loss',
                             'val_loss', 'val_acc', 'lr'])

    def log(self, epoch, stage, train_loss, val_loss, val_acc, lr):
        with open(self.path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, stage,
                             f"{train_loss:.4f}",
                             f"{val_loss:.4f}",
                             f"{val_acc:.4f}",
                             f"{lr:.6f}"])


# =============================================================================
#  TRAINING CURVES PLOT
# =============================================================================

def plot_curves(train_losses, val_losses, val_accs,
                stage_boundaries=None, save_path=None):
    """
    Plot training curves — train loss, val loss, val accuracy.
    Optionally mark stage boundaries for ResNet18.
    """
    epochs = list(range(1, len(train_losses) + 1))

    fig, ax1 = plt.subplots(figsize=(14, 6))
    fig.suptitle("ResNet18 Fine-tuning — FER2013+", fontsize=14)

    # Stage shading
    if stage_boundaries:
        s1_end, s2_end = stage_boundaries
        ax1.axvspan(1,          s1_end,        alpha=0.06, color="#888888")
        ax1.axvspan(s1_end + 1, s2_end,        alpha=0.06, color="#44aa44")
        ax1.axvspan(s2_end + 1, epochs[-1],    alpha=0.06, color="#4a90d9")
        ax1.axvline(x=s1_end + 0.5, color="gray", linestyle=":", linewidth=1.2)
        ax1.axvline(x=s2_end + 0.5, color="gray", linestyle=":", linewidth=1.2)
        ax1.text(s1_end / 2,      max(train_losses) * 1.02,
                 "Stage 1\nHead only",    fontsize=7.5, ha="center", color="#555")
        ax1.text((s1_end + s2_end) / 2,  max(train_losses) * 1.02,
                 "Stage 2\nlayer4+head", fontsize=7.5, ha="center", color="#336633")
        ax1.text((s2_end + epochs[-1]) / 2, max(train_losses) * 1.02,
                 "Stage 3\nFull fine-tune", fontsize=7.5, ha="center", color="#2a60a9")

    # Loss curves
    ax1.plot(epochs, train_losses, color="#e05252", marker="o",
             markersize=2.5, linewidth=1.8, label="Train Loss")
    ax1.plot(epochs, val_losses,   color="#f5a623", marker="o",
             markersize=2.5, linewidth=1.8, label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(axis="y", color="lightgray", linestyle="--", linewidth=0.6)

    # Accuracy (right axis)
    ax2 = ax1.twinx()
    ax2.plot(epochs, val_accs, color="#4a90d9", marker="o",
             markersize=2.5, linewidth=1.8)
    ax2.set_ylabel("Validation Accuracy", color="#4a90d9")
    ax2.tick_params(axis="y", labelcolor="#4a90d9")
    ax2.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

    # Best epoch marker
    best_idx = val_accs.index(max(val_accs))
    best_ep  = best_idx + 1
    ax1.axvline(x=best_ep, color="gray", linestyle="--", linewidth=1)

    handles = [
        mpatches.Patch(color="#e05252", label="Train Loss"),
        mpatches.Patch(color="#f5a623", label="Val Loss"),
        mpatches.Patch(color="#4a90d9", label="Val Accuracy"),
    ]
    ax1.legend(handles=handles, loc="upper right", fontsize=8)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Curve saved → {save_path}")

    plt.show()


# =============================================================================
#  FULL EVALUATION METRICS
# =============================================================================

def compute_metrics(model, loader, device, class_names=None):
    """
    Full evaluation on test set.
    Returns dict with all metrics.
    """
    if class_names is None:
        class_names = EMOTION_CLASSES

    model.eval()
    all_preds  = []
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs   = torch.softmax(outputs, dim=1)
            preds   = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Top-1 accuracy
    top1_acc = (all_preds == all_labels).mean()

    # Top-2 accuracy
    all_probs  = np.array(all_probs)
    top2_preds = np.argsort(all_probs, axis=1)[:, -2:]
    top2_acc   = np.mean([all_labels[i] in top2_preds[i]
                          for i in range(len(all_labels))])

    # MCC and Kappa
    mcc   = matthews_corrcoef(all_labels, all_preds)
    kappa = cohen_kappa_score(all_labels, all_preds)

    # Classification report
    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        output_dict=True
    )

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    metrics = {
        'top1_accuracy':  round(float(top1_acc), 4),
        'top2_accuracy':  round(float(top2_acc), 4),
        'mcc':            round(float(mcc), 4),
        'cohen_kappa':    round(float(kappa), 4),
        'classification_report': report,
        'confusion_matrix': cm.tolist(),
    }

    # Print summary
    print(f"\n{'='*50}")
    print(f"  Top-1 Accuracy : {top1_acc:.4f} ({top1_acc*100:.2f}%)")
    print(f"  Top-2 Accuracy : {top2_acc:.4f} ({top2_acc*100:.2f}%)")
    print(f"  MCC            : {mcc:.4f}")
    print(f"  Cohen Kappa    : {kappa:.4f}")
    print(f"{'='*50}")

    return metrics


# =============================================================================
#  SAVE METRICS TO JSON
# =============================================================================

def save_metrics(metrics: dict, path: str):
    """Save metrics dictionary to JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics saved → {path}")
