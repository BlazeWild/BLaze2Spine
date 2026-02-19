# Blaze2Spine

**Real-Time 3D Motion Prediction from MediaPipe BlazePose to TotalCapture Skeleton**

Transform BlazePose keypoints into smooth, accurate 3D skeletal motion using temporal transformers.

---

## 🎯 Overview

Blaze2Spine is a PyTorch-based motion prediction system that converts MediaPipe BlazePose landmarks into full 3D skeletal motion with 22 joints (TotalCapture format). Unlike traditional position-based approaches that suffer from spine jitter, this system predicts **pose rotations** using a temporal transformer, resulting in significantly smoother and more natural motion.

**Core Approach:**
- **Position-Based (MediaPipe)** → **Rotation-Based (Temporal Transformer)** - Eliminates spine jitter inherent in position-only methods
- **Temporal Context** - Uses 64-frame windows to learn motion dynamics and reduce jitter
- **Canonical Alignment** - Removes global rotation for pose-space prediction
- **Two Variants:**
  - `*_posonly_angle.py` - **Canonical pose-only** (no root trajectory, purely local rotations)
  - Standard modules - **Full motion with root trajectory** (global position + local rotations)

**Key Features:**
- ✅ **Rotation-Based Prediction** - Smoother, more stable than position-only methods
- ✅ **Temporal Transformer** - Learns motion priors to reduce jitter
- ✅ **Mixed Precision Training** - FP16 support for faster training
- ✅ **Preprocessed Dataset** - Ready-to-use canonical features (see `data/dataset_structure.md`)
- ✅ **Comprehensive Testing** - Full test suite for models, data loaders, and loss functions

---

## 📊 Dataset

**TotalCapture with BlazePose Preprocessing**

The entire **TotalCapture dataset** was processed through **MediaPipe BlazePose** to extract:
- **Real-world landmarks** (3D world coordinates)
- **Screen coordinates** (2D normalized image coordinates)
- **Visibility flags** (per-joint visibility scores)
- **Anchor flags** (presence/absence indicators)

The extracted BlazePose data is then **preprocessed and ready to use**, with canonical alignment and feature extraction already applied.

**Download from Hugging Face:**

```bash
# Install huggingface-hub
pip install huggingface-hub

# Download the preprocessed dataset
huggingface-cli download Blazewild/Totalcap-blazepose --repo-type dataset --local-dir blaze2spine/dataset/Totalcapture_blazepose_preprocessed/Dataset
```

**Required folders:**
- `blazepose_final/` - Input: Canonical BlazePose features (position, velocity, bone vectors, visibility)
- `gt_final/` - Output: Ground truth TotalCapture rotations (6D representation)

**Data Format:**

All data is preprocessed with canonical alignment (centered on hip midpoint, rotated to canonical frame). See `blaze2spine/data/dataset_structure.md` for detailed information on:
- Feature representation (14 channels per joint)
- Canonical transformation details
- File naming conventions
- Train/val/test splits

**Statistics:**
- **Input:** 27 BlazePose joints × 14 features (pose, velocity, bone vectors, visibility)
- **Output:** 22 TotalCapture joints × 6D rotations
- **Subjects:** S1-S5 from TotalCapture dataset
- **Activities:** Acting, freestyle, ROM, walking

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/BlazeWild/BLaze2Spine.git
cd BLaze2Spine

# Install dependencies
pip install -e .

# Or install manually
pip install torch torchvision torchaudio mediapipe==0.10.14 numpy tqdm
```

### Dataset Setup

**Download from Hugging Face:**

The preprocessed dataset is hosted on Hugging Face at:
https://huggingface.co/datasets/Blazewild/Totalcap-blazepose/tree/main

```bash
# Install huggingface-hub
pip install huggingface-hub

# Download only the required folders (blazepose_final and gt_final)
huggingface-cli download Blazewild/Totalcap-blazepose blazepose_final --repo-type dataset --local-dir blaze2spine/dataset/Totalcapture_blazepose_preprocessed/Dataset
huggingface-cli download Blazewild/Totalcap-blazepose gt_final --repo-type dataset --local-dir blaze2spine/dataset/Totalcapture_blazepose_preprocessed/Dataset
```

**Expected structure:**

```
blaze2spine/dataset/Totalcapture_blazepose_preprocessed/Dataset/
├── blazepose_final/     # Input: Canonical BlazePose features (27 joints × 14 features)
│   ├── S1/
│   ├── S2/
│   ├── S3/
│   ├── S4/
│   └── S5/
├── gt_final/           # Output: TotalCapture rotations (22 joints × 6D)
│   ├── S1/
│   ├── S2/
│   ├── S3/
│   ├── S4/
│   └── S5/
└── dataset_map.json    # Train/val/test split mapping (auto-generated)
```

**Dataset Documentation:**

See `blaze2spine/data/dataset_structure.md` for complete details on preprocessing, feature representation, and data format.

### Pretrained Model

A pretrained canonical model checkpoint is available:

```bash
# Download the pretrained model
huggingface-cli download Blazewild/Totalcap-blazepose canonical_temporal_model.pth --repo-type dataset --local-dir checkpoints
```

This checkpoint is trained on canonical pose-only prediction (no root trajectory) and can be used for inference or fine-tuning.

### Training

**Choose your variant:**

1. **Canonical Pose-Only** (recommended for learning rotations):
```bash
python -m tools.train_posonly_angle
```

2. **Full Motion with Root Trajectory**:
```bash
python -m tools.train
```

**Note:** Files with `posonly_angle` suffix predict canonical pose rotations only (no global trajectory). Standard files include root position prediction.

### Evaluation

```bash
# Evaluate best model
python -m test.evaluate --checkpoint ./checkpoints/best_model.pth

# Evaluate on specific split
python -m test.evaluate --checkpoint ./checkpoints/best_model.pth --split test
```

---

## 🏗️ Architecture

### Model: MotionTransformer

```
Input: [Batch, Seq, 25, 18]  # 25 joints × 18 features
  ↓
Flatten & Project: [B, S, 256]
  ↓
Positional Encoding
  ↓
Transformer Encoder (4 layers)
  - Causal Self-Attention
  - Feed-Forward Network
  ↓
Split-Head Decoder:
  - Root Head: [B, S, 2, 6]   # Position + Rotation deltas
  - Body Head: [B, S, 20, 6]  # 20 joint local rotations
  ↓
Output: [B, S, 22, 6]  # Combined 3D skeletal motion
```

**Parameters:** ~2.5M trainable parameters

### Loss Function

```python
L_total = λ_rot × L_rotation + λ_smooth × L_smoothness

# L_rotation: MSE between predicted and GT 6D rotations
# L_smoothness: MSE of velocity differences (penalizes jitter)
```

**L4 GPU Configuration:**
- `λ_rot = 1.0` - Keep geometry grounded
- `λ_smooth = 5.0` - **High weight for smooth motion**

---

## ⚙️ Configuration

### Hyperparameters (L4 GPU Optimized)

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `batch_size` | 512 | Maximize L4 throughput |
| `num_workers` | 8 | Parallel data loading |
| `window_size` | 64 | Larger temporal context |
| `d_model` | 256 | Transformer hidden size |
| `num_layers` | 4 | Transformer depth |
| `n_head` | 4 | Multi-head attention |
| `lr` | 1e-4 | Learning rate |
| `epochs` | 100 | Training epochs |
| `use_amp` | True | Mixed precision (FP16) |

Edit `tools/train.py` to modify these settings.

---

## 📁 Project Structure

```
Blaze2Spine/
├── blaze2spine/
│   ├── __init__.py              # Package exports
│   ├── data/
│   │   ├── data_loader.py       # PoseSequenceDataset
│   │   └── generate_json.py     # Dataset map generator
│   ├── modules/
│   │   └── models.py            # MotionTransformer
│   ├── modeling/
│   │   ├── loss.py              # MotionCorrectionLoss
│   │   ├── eval_motion.py       # MPJPE/MARE metrics
│   │   └── optimization.py      # Optimizer configs
│   ├── utils/
│   │   ├── checkpoint.py        # Save/load checkpoints
│   │   ├── train_utils.py       # Timer, CudaPreFetcher
│   │   ├── logging.py           # Setup logging
│   │   └── visualization.py     # Render pose videos
│   └── dataset/
│       └── Totalcapture_blazepose_preprocessed/
│           └── Dataset/         # Training data
├── tools/
│   └── train.py                 # Main training script
├── test/
│   ├── test_model.py            # Model architecture tests
│   ├── test_loss.py             # Loss function tests
│   ├── test_dataloader.py       # Data loader tests
│   ├── evaluate.py              # Evaluation script
│   └── run_all.py               # Run all tests
├── pyproject.toml               # Project metadata
└── README.md                    # This file
```

---

## 🧪 Testing

```bash
# Test model architecture
python -m test.test_model

# Test loss functions
python -m test.test_loss

# Test data loader
python -m test.test_dataloader

# Run all tests
python -m test.run_all
```

---

## 📈 Metrics

The model is evaluated using:
- **MPJPE** (Mean Per Joint Position Error) - 3D position accuracy in mm
- **MARE** (Mean Absolute Rotation Error) - Rotation accuracy in radians

---

## 🔧 Troubleshooting

### CUDA Out of Memory

Reduce batch size in `tools/train.py`:
```python
"batch_size": 256,  # Reduce from 512
```

### Import Errors

Make sure to activate your virtual environment:
```bash
source venv/bin/activate  # Linux/Mac
# or
conda activate your_env
```

### Dataset Not Found

Verify dataset path and regenerate mapping:
```bash
ls -la blaze2spine/dataset/Totalcapture_blazepose_preprocessed/Dataset/
python blaze2spine/data/generate_json.py
```

---

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@software{blaze2spine2026,
  author = {BlazeWild},
  title = {Blaze2Spine: Real-Time 3D Motion Prediction from Pose Landmarks},
  year = {2026},
  url = {https://github.com/BlazeWild/BLaze2Spine}
}
```

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🙏 Acknowledgments

- **TotalCapture Dataset** - For providing high-quality motion capture data
- **MediaPipe BlazePose** - For real-time pose estimation
- **PyTorch Team** - For the deep learning framework

---

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact the maintainer.

**Known Issues:**
- ⚠️ Hip rotation and trajectory prediction currently has some accuracy issues. We're actively working on improvements. Feel free to reach out if you have insights or suggestions!

**Repository:** https://github.com/BlazeWild/BLaze2Spine

---

**Built with ❤️ for smooth, natural motion prediction**
