#!/usr/bin/env python3
# =============================================================================
#  inference.py — Single Image / CSV Batch Inference
#  Usage:
#    python inference.py --image path/to/face.jpg
#    python inference.py --csv   data/sample_data.csv
# =============================================================================

import os
import sys
import csv
import json
import argparse

import torch
import torch.nn.functional as F
import yaml
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from model   import build_model
from dataset import get_transforms
from utils   import load_checkpoint

EMOTION_CLASSES = ['angry','contempt','disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']




# =============================================================================
#  ARGUMENT PARSER
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="FER2013+ Inference")
    parser.add_argument('--config',     type=str, default='config.yaml')
    parser.add_argument('--image',      type=str, default=None,help='Path to a single face image')
    parser.add_argument('--csv',        type=str, default=None, help='Path to sample_data.csv for batch inference')
    parser.add_argument('--checkpoint', type=str, default=None,help='Override checkpoint path from config')
    return parser.parse_args()


# =============================================================================
#  SINGLE IMAGE INFERENCE
# =============================================================================

def predict_single(image_path: str, model, transform, device, cfg: dict):
    """
    Predict emotion for a single image.
    Returns dict with predicted class and all confidence scores.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Load and preprocess
    image = Image.open(image_path).convert('L')   # grayscale
    tensor = transform(image).unsqueeze(0).to(device)  # add batch dim

    # Inference
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1).squeeze().cpu().numpy()

    # Build result
    pred_idx   = probs.argmax()
    pred_class = EMOTION_CLASSES[pred_idx]
    confidence = float(probs[pred_idx])

    scores = {EMOTION_CLASSES[i]: round(float(probs[i]), 4)
              for i in range(len(EMOTION_CLASSES))}

    return {
        'image_path':       image_path,
        'predicted_emotion': pred_class,
        'confidence':        round(confidence, 4),
        'all_scores':        scores,
    }


# =============================================================================
#  PRINT RESULT (NICELY FORMATTED)
# =============================================================================

def print_result(result: dict):
    pred    = result['predicted_emotion']
    conf    = result['confidence']
    emoji   = EMOTION_EMOJI.get(pred, '')
    scores  = result['all_scores']

    print(f"\n{'='*45}")
    print(f"  Image     : {os.path.basename(result['image_path'])}")
    print(f"  Prediction: {emoji}  {pred.upper()}  ({conf*100:.1f}% confidence)")
    print(f"\n  All Scores:")
    for emotion, score in sorted(scores.items(), key=lambda x: -x[1]):
        bar    = '█' * int(score * 30)
        emoji_ = EMOTION_EMOJI.get(emotion, '')
        print(f"    {emoji_} {emotion:<10} {score*100:5.1f}%  {bar}")
    print(f"{'='*45}")


# =============================================================================
#  BATCH CSV INFERENCE
# =============================================================================

def predict_csv(csv_path: str, model, transform, device, cfg: dict):
    """
    Run inference on all images listed in a CSV file.
    CSV format: image_path,true_label
    Saves predictions to results/predictions.csv
    """
    results   = []
    correct   = 0
    total     = 0

    with open(csv_path, newline='') as f:
        reader = list(csv.DictReader(f))

    print(f"\nRunning batch inference on {len(reader)} samples...\n")

    for row in reader:
        image_path = row['image_path']
        true_label = row.get('true_label', 'unknown')

        try:
            result = predict_single(image_path, model, transform, device, cfg)
            result['true_label'] = true_label

            is_correct = (result['predicted_emotion'] == true_label)
            result['correct'] = is_correct

            if true_label != 'unknown':
                total += 1
                if is_correct:
                    correct += 1

            results.append(result)
            status = '✅' if is_correct else '❌'
            print(f"  {status} {os.path.basename(image_path):<25} "
                  f"True: {true_label:<10} "
                  f"Pred: {result['predicted_emotion']:<10} "
                  f"({result['confidence']*100:.1f}%)")

        except FileNotFoundError as e:
            print(f"  ⚠️  Skipped: {e}")

    # Summary
    if total > 0:
        acc = correct / total
        print(f"\n  Accuracy: {correct}/{total} = {acc*100:.1f}%")

    # Save to CSV
    out_path = cfg['inference']['output_csv']
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(out_path, 'w', newline='') as f:
        fieldnames = ['image_path', 'true_label', 'predicted_emotion',
                      'confidence', 'correct'] + EMOTION_CLASSES
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = {
                'image_path':        r['image_path'],
                'true_label':        r.get('true_label', ''),
                'predicted_emotion': r['predicted_emotion'],
                'confidence':        r['confidence'],
                'correct':           r.get('correct', ''),
            }
            row.update(r['all_scores'])
            writer.writerow(row)

    print(f"\n  Predictions saved → {out_path}")
    return results


# =============================================================================
#  MAIN
# =============================================================================

def main():
    args = parse_args()

    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Build model
    model = build_model(cfg['model']).to(device)

    # Load checkpoint
    ckpt_path = args.checkpoint or cfg['checkpoints']['best_model']
    load_checkpoint(model, ckpt_path, device)

    # Transform
    transform = get_transforms(cfg['model']['name'], augment=False, cfg=cfg)

    # ── Single image ──────────────────────────────────────────────────────────
    if args.image:
        result = predict_single(args.image, model, transform, device, cfg)
        print_result(result)

        if cfg['inference']['save_output']:
            out = cfg['inference']['output_csv']
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, 'w', newline='') as f:
                writer = csv.DictWriter(
                    f, fieldnames=['image_path', 'predicted_emotion',
                                   'confidence'] + EMOTION_CLASSES)
                writer.writeheader()
                row = {'image_path': result['image_path'],
                       'predicted_emotion': result['predicted_emotion'],
                       'confidence': result['confidence']}
                row.update(result['all_scores'])
                writer.writerow(row)
            print(f"\n  Result saved → {out}")

    # ── Batch CSV ─────────────────────────────────────────────────────────────
    elif args.csv:
        predict_csv(args.csv, model, transform, device, cfg)

    else:
        print("Please provide --image or --csv argument.")
        print("Examples:")
        print("  python inference.py --image path/to/face.jpg")
        print("  python inference.py --csv data/sample_data.csv")


if __name__ == '__main__':
    main()
