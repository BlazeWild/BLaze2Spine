"""
Test Model Evaluation Script
============================
Evaluates a specific checkpoint on the test dataset split.
Calculates MPJPE, Rotation Error, and Total Loss.

Usage:
    python -m test.test_model
"""

import os
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from collections import defaultdict

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Import Modules
from blaze2spine.modules.models_posonly_angle import MotionTransformer
from blaze2spine.modules.data_loader_posonly_angle import PoseSequenceDataset
from blaze2spine.modeling.loss_posonly_angle import MotionLoss
from blaze2spine.utils.train_utils import set_random_seed

# --- CONFIGURATION ---
CONFIG = {
    # Data & Checkpoint
    "data_root": os.path.join(PROJECT_ROOT, "blaze2spine/dataset/Totalcapture_blazepose_preprocessed/Dataset"),
    "checkpoint_path": os.path.join(PROJECT_ROOT, "checkpoints/checkpoint_epoch150.pth"),
    
    # Model Hyperparameters (Must match training)
    "num_joints_in": 27,
    "input_feats": 14,
    "num_joints_out": 20,
    "d_model": 512,
    "num_layers": 4,
    "n_head": 8,
    "d_ff": 1024,
    "dropout": 0.0, # No dropout during testing
    "max_len": 512,
    
    # Evaluation
    "batch_size": 1, # Use batch size 1 for accurate per-sequence evaluation if needed, or higher for speed
    "num_workers": 4,
    "window_size": 64,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    
    # Loss Weights (for consistent loss reporting)
    "lambda_rot": 1.0,
    "lambda_pos": 10.0,
    "lambda_vel": 1.0,
    "lambda_smooth": 0.1,
    "lambda_contact": 0.5,
}

def collate_flatten(batch):
    """Stack windows from multiple files into one big batch."""
    return {
        "source": torch.cat([b["source"] for b in batch], dim=0),
        "target": torch.cat([b["target"] for b in batch], dim=0)
    }

def evaluate(model, loader, criterion, device):
    """Evaluate model on test set."""
    model.eval()
    
    stats = defaultdict(float)
    mpjpe_sum = 0.0
    total_frames = 0
    count = 0
    
    print(f"Evaluating on {len(loader)} batches...")
    
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, desc="Testing")):
            # Load Data
            src = batch["source"].to(device, non_blocking=True)
            tgt_rot = batch["target"].to(device, non_blocking=True)
            
            if i == 0:
                print(f"\n[DEBUG] Batch 0 Source Shape: {src.shape}")
                print(f"[DEBUG] Batch 0 Target Shape: {tgt_rot.shape}")

            # Forward Pass
            preds = model(src)
            
            # Compute Losses (Rot, Pos, Vel, etc.)
            loss, loss_logs = criterion(preds, tgt_rot)
            
            # Accumulate Loss Stats
            stats["loss"] += loss.item()
            for k, v in loss_logs.items():
                stats[k] += v
            
            # Compute MPJPE (Millimeters)
            # 1. Convert Pred Rotation to Position (using FK)
            pred_pos = criterion._run_canonical_fk(preds)
            
            # 2. Convert GT Rotation to Position
            # Slice GT to body joints (20) if needed
            gt_body_rot = tgt_rot[:, :, 2:, :] 
            tgt_pos = criterion._run_canonical_fk(gt_body_rot)
            
            # 3. Euclidean Distance
            diff = pred_pos - tgt_pos
            dist = torch.norm(diff, dim=-1) # (B, S, 20)
            
            # Accumulate MPJPE
            # Sum over all frames and batches, then divide by total count later
            mpjpe_sum += dist.sum().item()
            total_frames += dist.numel() / 20 # (B * S)
            count += 1

    # Calculate Averages
    N = len(loader)
    avg_stats = {k: v / N for k, v in stats.items()}
    
    # Calculate global mean MPJPE
    # total_frames * 20 is total number of joint positions evaluated
    if total_frames > 0:
        avg_mpjpe_mm = (mpjpe_sum / (total_frames * 20)) * 1000.0
    else:
        avg_mpjpe_mm = 0.0
    
    return avg_stats, avg_mpjpe_mm

def main():
    # Setup
    set_random_seed(42)
    device = CONFIG["device"]
    print(f"🚀 Starting Evaluation on {device}")
    print(f"📂 Data Root: {CONFIG['data_root']}")
    print(f"💾 Checkpoint: {CONFIG['checkpoint_path']}")
    
    # Check Checkpoint
    if not os.path.exists(CONFIG['checkpoint_path']):
        print(f"❌ Checkpoint not found at {CONFIG['checkpoint_path']}")
        return

    # Data Loader
    test_dataset = PoseSequenceDataset(
        CONFIG["data_root"],
        CONFIG["window_size"],
        split="test",
        max_windows=None # Validate on full sequence
    )
    
    if len(test_dataset) == 0:
        print("❌ Test dataset is empty! Check dataset_map.json for 'split_test': true")
        return

    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=True,
        collate_fn=collate_flatten
    )
    
    # Model
    model = MotionTransformer(
        num_joints=CONFIG["num_joints_in"],
        input_feats=CONFIG["input_feats"],
        output_joints=CONFIG["num_joints_out"],
        d_model=CONFIG["d_model"],
        num_layers=CONFIG["num_layers"],
        n_head=CONFIG["n_head"],
        d_ff=CONFIG["d_ff"],
        dropout=CONFIG["dropout"]
    ).to(device)
    
    # Load Checkpoint
    print("🔄 Loading checkpoint...")
    checkpoint = torch.load(CONFIG['checkpoint_path'], map_location=device)
    # Check if 'model_state_dict' exists, else assume full dict
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    print("✅ Model loaded.")
    
    # Loss stats helper
    criterion = MotionLoss(
        lambda_rot=CONFIG["lambda_rot"],
        lambda_pos=CONFIG["lambda_pos"],
        lambda_vel=CONFIG["lambda_vel"],
        lambda_smooth=CONFIG["lambda_smooth"],
        lambda_contact=CONFIG["lambda_contact"]
    ).to(device)
    
    # Evaluate
    avg_stats, avg_mpjpe = evaluate(model, test_loader, criterion, device)
    
    # Print Results
    print("\n" + "="*40)
    print("       TEST RESULTS       ")
    print("="*40)
    print(f"MPJPE (mm) : {avg_mpjpe:.4f}")
    print(f"Total Loss : {avg_stats['loss']:.5f}")
    print("-" * 20)
    print(f"Rot Error  : {avg_stats.get('l_rot', 0):.5f}")
    print(f"Pos Error  : {avg_stats.get('l_mpjpe', 0):.5f}") # This is valid if loss returns it
    print(f"Vel Error  : {avg_stats.get('l_vel', 0):.5f}")
    print("="*40)

if __name__ == "__main__":
    main()
