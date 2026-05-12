# Facial Emotion Recognition with ResNet18 Fine-tuning

A deep learning project for recognizing 8 facial emotions using **ResNet18 transfer learning** with 3-stage progressive unfreezing on the **FER2013+** dataset.

---

## 📁 Project Structure

```
project-root/
│── README.md
│── requirements.txt
│── train.py                  ← Main training script
│── inference.py              ← Single image / batch inference
│── config.yaml               ← All hyperparameters & paths
│
├── data/
│   └── sample_data.csv       ← 10 sample image paths for demo
│
├── notebooks/
│   └── 01_inference_demo.ipynb  ← Full demo with visualizations
│
├── src/
│   ├── model.py              ← BaselineCNN + ResNet18FER architectures
│   ├── dataset.py            ← DataLoaders + transforms
│   └── utils.py              ← Training loop, metrics, logging
│
├── results/
│   ├── baseline_metrics.json ← Baseline CNN evaluation results
│   ├── improved_metrics.json ← ResNet18 results + ablation summary
│   └── training_log.csv      ← Per-epoch training history
│
└── checkpoints/
    └── best_resnet18.pth     ← Best model weights (saved during training)
```

---

## 🎯 Task

**Facial Expression Recognition** — classify grayscale face images into 7 emotions:

| Emotion |
|---------|
| Angry |
| Contempt |
| Disgust |
| Fear |
| Happy |
| Sad |
| Surprise | 
| Neutral |

---

## 📊 Dataset — FER2013+

| Split | Images |
|-------|--------|
| Train | 28,709 |
| Test  | 3,589  |
| Total | 32,298 |

- Image size: **48×48** grayscale
- Resized to **224×224** for ResNet18
- Grayscale **replicated to 3 channels** for ResNet18 compatibility
- Labels crowd-sourced from 10 annotators per image

---

## 🧪 Ablation Study Results

| Experiment | Change | Val Accuracy |
|------------|--------|-------------|
| Baseline CNN | Standard cross-entropy | 81.22% |
| Change 1 | CBAM Attention Module | 81.19% |
| Change 2 | Modified Loss Function | 73.00% ❌ |
| Change 3 | Cosine Annealing + Warmup | 81.35% |
| Change 4 | Label Smoothing | 82.04% ✅ |
| **ResNet18** | Transfer Learning (3-stage) | **82.70%** 🏆 |

---

## 🏗️ Model Architecture

### Baseline CNN
- Custom CNN trained from scratch
- Input: 48×48 grayscale
- 3 Conv blocks (32→64→128 filters) + BatchNorm + MaxPool + Dropout
- 2 FC layers → 7 class output

### ResNet18 (Best Model)
- Pretrained on ImageNet (1.2M images)
- Input: 224×224 (grayscale replicated to 3ch)
- Final FC replaced: 1000 → 7 classes
- **3-Stage Progressive Unfreezing:**

| Stage | Epochs | Trained Layers | Val Acc |
|-------|--------|----------------|---------|
| 1 | 1–8   | Head only | ~49% |
| 2 | 9–20  | layer4 + head | ~78% |
| 3 | 21–70 | Full network | **82.7%** |

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset
Download FER2013+ and organize as:
```
data/fer2013/train/{angry,disgust,fear,happy,sad,surprise,neutral}/
data/fer2013/test/{angry,disgust,fear,happy,sad,surprise,neutral}/
```

### 3. Train
```bash
# Train ResNet18 (recommended)
python train.py --model resnet18

# Train Baseline CNN
python train.py --model baseline_cnn
```

### 4. Inference
```bash
# Single image
python inference.py --image path/to/face.jpg

# Batch from CSV
python inference.py --csv data/sample_data.csv
```

### 5. Demo Notebook
```bash
jupyter notebook notebooks/01_inference_demo.ipynb
```

---

## ⚙️ Configuration

All settings are in `config.yaml`:

```yaml
model:
  name: resnet18        # or baseline_cnn
  num_classes: 8
  pretrained: true

training:
  batch_size: 64
  patience: 12
  stage1_end: 8         # ResNet18 stage boundaries
  stage2_end: 20
```

---

## 📈 Key Findings

- **Transfer Learning** (ResNet18) outperformed all custom CNN variants
- **Label Smoothing** was the best single change (+0.8% over baseline)
- **Modified Loss Function** (Change 2) hurt performance (−8.2%) — focal loss was too aggressive for FER
- **Disgust class** improved most with ResNet18 due to higher resolution (224×224) capturing subtle facial features
- **3-Stage unfreezing** was critical — training all layers at once would cause catastrophic forgetting

---

## 📋 Requirements

- Python 3.9+
- PyTorch 2.0+
- CUDA GPU (recommended)

---

## 👥 Authors

Harris Imran , Saqib Hussain , Shahab Ahmed — FER2013+ Facial Expression Recognition Project
