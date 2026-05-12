#!/usr/bin/env python3
# =============================================================================
#  train.py — Main Training Script
#  Supports:
#    • ResNet18 with 3-stage progressive unfreezing
#    • Baseline CNN single-stage training
#  Usage:
#    python train.py                        # uses config.yaml defaults
#    python train.py --model resnet18
#    python train.py --model baseline_cnn
# =============================================================================

import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim

# Add src/ to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from model   import build_model
from dataset import get_dataloaders
from utils   import (train_epoch, evaluate, EarlyStopping,
                     save_checkpoint, TrainingLogger, plot_curves,
                     compute_metrics, save_metrics)


# =============================================================================
#  ARGUMENT PARSER
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="FER2013+ Training Script")
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--model',  type=str, default=None,
                        choices=['resnet18', 'baseline_cnn'],
                        help='Override model in config')
    return parser.parse_args()


# =============================================================================
#  LOAD CONFIG
# =============================================================================

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# =============================================================================
#  RESNET18 — 3-STAGE TRAINING
# =============================================================================

def train_resnet18(model, train_loader, test_loader, cfg, device):
    """
    3-Stage progressive unfreezing for ResNet18:
      Stage 1 (epochs  1– 8): head only
      Stage 2 (epochs  9–20): layer4 + head
      Stage 3 (epochs 21+  ): full fine-tune
    """
    train_cfg = cfg['training']
    S1_END    = train_cfg['stage1_end']   # 8
    S2_END    = train_cfg['stage2_end']   # 20

    criterion     = nn.CrossEntropyLoss()
    early_stop    = EarlyStopping(patience=train_cfg['patience'],
                                  min_delta=train_cfg['min_delta'])
    logger        = TrainingLogger(cfg['results']['log_csv'])

    train_losses, val_losses, val_accs = [], [], []
    best_val_acc = 0.0
    epoch        = 0
    stage        = 1

    # Stage 1 optimizer + scheduler
    model.set_stage(1)
    optimizer = optim.Adam(model.get_optimizer_params(1, train_cfg))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=S1_END, eta_min=1e-5)

    print("\n" + "="*60)
    print("  ResNet18 Fine-Tuning — FER2013+")
    print("="*60)

    while True:
        ep_num = epoch + 1

        # ── Stage transitions ─────────────────────────────────────────────────
        if ep_num == S1_END + 1:
            print("\n" + "─"*60)
            print(f"  → Transitioning to Stage 2 at epoch {ep_num}")
            model.set_stage(2)
            optimizer = optim.Adam(model.get_optimizer_params(2, train_cfg))
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=(S2_END - S1_END), eta_min=1e-5)

        elif ep_num == S2_END + 1:
            print("\n" + "─"*60)
            print(f"  → Transitioning to Stage 3 at epoch {ep_num}")
            model.set_stage(3)
            optimizer = optim.Adam(model.get_optimizer_params(3, train_cfg))
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=50, eta_min=1e-6)

        # ── Determine current stage ───────────────────────────────────────────
        if ep_num <= S1_END:
            stage = 1
        elif ep_num <= S2_END:
            stage = 2
        else:
            stage = 3

        # ── Train + Evaluate ─────────────────────────────────────────────────
        train_loss          = train_epoch(model, train_loader, criterion,
                                          optimizer, device)
        val_acc, val_loss   = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        current_lr = optimizer.param_groups[-1]['lr']
        logger.log(ep_num, stage, train_loss, val_loss, val_acc, current_lr)

        print(f"  Epoch {ep_num:3d} [Stage {stage}] | "
              f"TrainLoss={train_loss:.4f}  "
              f"ValLoss={val_loss:.4f}  "
              f"ValAcc={val_acc:.4f}  "
              f"LR={current_lr:.6f}")

        # ── Save best checkpoint ─────────────────────────────────────────────
        if val_acc > best_val_acc + train_cfg['min_delta']:
            best_val_acc = val_acc
            save_checkpoint(model, optimizer, ep_num, val_acc,
                            cfg['checkpoints']['best_model'])

        # ── Early stopping ───────────────────────────────────────────────────
        if early_stop.step(val_acc):
            print(f"\n  Early stopping triggered at epoch {ep_num}")
            break

        epoch += 1

    print(f"\n  Best Val Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    return train_losses, val_losses, val_accs


# =============================================================================
#  BASELINE CNN — SINGLE STAGE TRAINING
# =============================================================================

def train_baseline(model, train_loader, test_loader, cfg, device):
    """
    Standard single-stage training for Baseline CNN.
    """
    train_cfg = cfg['training']
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=5, factor=0.5)
    early_stop = EarlyStopping(patience=train_cfg['patience'],
                               min_delta=train_cfg['min_delta'])
    logger     = TrainingLogger(cfg['results']['log_csv'])

    train_losses, val_losses, val_accs = [], [], []
    best_val_acc = 0.0
    epoch        = 0

    print("\n" + "="*60)
    print("  Baseline CNN Training — FER2013+")
    print("="*60)

    while True:
        ep_num = epoch + 1

        train_loss        = train_epoch(model, train_loader, criterion,
                                        optimizer, device)
        val_acc, val_loss = evaluate(model, test_loader, criterion, device)
        scheduler.step(val_loss)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        current_lr = optimizer.param_groups[0]['lr']
        logger.log(ep_num, 1, train_loss, val_loss, val_acc, current_lr)

        print(f"  Epoch {ep_num:3d} | "
              f"TrainLoss={train_loss:.4f}  "
              f"ValLoss={val_loss:.4f}  "
              f"ValAcc={val_acc:.4f}")

        if val_acc > best_val_acc + train_cfg['min_delta']:
            best_val_acc = val_acc
            save_checkpoint(model, optimizer, ep_num, val_acc,
                            cfg['checkpoints']['best_model'])

        if early_stop.step(val_acc):
            print(f"\n  Early stopping triggered at epoch {ep_num}")
            break

        epoch += 1

    print(f"\n  Best Val Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    return train_losses, val_losses, val_accs


# =============================================================================
#  MAIN
# =============================================================================

def main():
    args   = parse_args()
    cfg    = load_config(args.config)

    # CLI override
    if args.model:
        cfg['model']['name'] = args.model

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # ── Build model ───────────────────────────────────────────────────────────
    model = build_model(cfg['model']).to(device)

    # ── Data loaders ─────────────────────────────────────────────────────────
    train_loader, test_loader = get_dataloaders(cfg)

    # ── Train ─────────────────────────────────────────────────────────────────
    model_name = cfg['model']['name']
    if model_name == 'resnet18':
        train_losses, val_losses, val_accs = train_resnet18(
            model, train_loader, test_loader, cfg, device)
        stage_boundaries = (cfg['training']['stage1_end'],
                            cfg['training']['stage2_end'])
    else:
        train_losses, val_losses, val_accs = train_baseline(
            model, train_loader, test_loader, cfg, device)
        stage_boundaries = None

    # ── Plot training curves ──────────────────────────────────────────────────
    plot_curves(train_losses, val_losses, val_accs,
                stage_boundaries=stage_boundaries,
                save_path=os.path.join(cfg['results']['save_dir'],
                                       'training_curves.png'))

    # ── Final evaluation ──────────────────────────────────────────────────────
    print("\nRunning final evaluation on test set...")
    metrics = compute_metrics(model, test_loader, device,
                              class_names=cfg['classes'])
    save_metrics(metrics, cfg['results']['improved_metrics'])
    print("\nTraining complete!")


if __name__ == '__main__':
    main()
