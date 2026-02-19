"""
Side-by-Side Video: Ground Truth (No Hip Rot) vs Inference (FK Positions)
Saves an MP4 at 60 FPS with a fixed camera angle.
"""
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for video saving
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation, FFMpegWriter
from pathlib import Path

# --- ENVIRONMENT SETUP ---
current_dir = os.path.dirname(os.path.abspath(__file__))
blaze2spine_root = os.path.dirname(os.path.dirname(current_dir))
if blaze2spine_root not in sys.path:
    sys.path.insert(0, blaze2spine_root)

from blaze2spine.modules.models_posonly_angle import MotionTransformer
from blaze2spine.modules.pose_processing_posonly_angle import process_blazepose_frames
from blaze2spine.utils.skeleton_config import get_totalcapture_skeleton

INPUT_FILE = "/home/blaze/Documents/Windows_Backup/Ashok/_AI/_COMPUTER_VISION/____RESEARCH/___MOTION_T_LIGHTNING/Blaze2Spine/blaze2spine/dataset/Totalcapture_blazepose_preprocessed/Dataset/blazepose_final/S4/rom3/cam1/blazepose_S4_rom3_cam1_seg0_s1_o0.npy"
CHECKPOINT_FILE = "/home/blaze/Documents/Windows_Backup/Ashok/_AI/_COMPUTER_VISION/____RESEARCH/___MOTION_T_LIGHTNING/Blaze2Spine/checkpoints/canonical_temporal_model.pth"

WINDOW_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FPS = 60
MAX_FRAMES = 600

OUTPUT_VIDEO = os.path.join(current_dir, "gt_vs_inference.mp4")

CAM_ELEV = 20
CAM_AZIM = -60

BLAZEPOSE_BONES = [
    (0, 1), (0, 2),  # Face
    (3, 4), (3, 15), (4, 16), (15, 16),  # Torso
    (3, 5), (5, 7), (7, 9), (7, 11), (7, 13),  # Left arm
    (4, 6), (6, 8), (8, 10), (8, 12), (8, 14),  # Right arm
    (15, 17), (17, 19), (19, 21), (19, 23), (21, 23),  # Left leg
    (16, 18), (18, 20), (20, 22), (20, 24), (22, 24),  # Right leg
]

I_L_HIP = 15
I_R_HIP = 16

def align_to_canonical_frame(coords):
    mid_hip = (coords[:, I_L_HIP:I_L_HIP+1, :] + coords[:, I_R_HIP:I_R_HIP+1, :]) / 2.0
    pos_centered = coords - mid_hip

    l_hip = pos_centered[:, I_L_HIP]
    r_hip = pos_centered[:, I_R_HIP]
    x_axis = r_hip - l_hip
    x_len = np.linalg.norm(x_axis, axis=1, keepdims=True) + 1e-8
    x_axis = x_axis / x_len

    global_y = np.zeros_like(x_axis)
    global_y[:, 1] = 1.0

    z_axis = np.cross(x_axis, global_y)
    z_len = np.linalg.norm(z_axis, axis=1, keepdims=True) + 1e-8
    z_axis = z_axis / z_len

    y_axis = np.cross(z_axis, x_axis)

    rot_mat = np.stack([x_axis, y_axis, -z_axis], axis=2)
    pos_aligned = np.einsum('fjk,fkp->fjp', pos_centered, rot_mat)
    return pos_aligned

class CanonicalFK(torch.nn.Module):
    def __init__(self):
        super().__init__()
        skel = get_totalcapture_skeleton()
        self.register_buffer('parents', torch.tensor(skel['parents'], dtype=torch.long))
        self.register_buffer('offsets', skel['offsets'].float())

    def cont6d_to_mat(self, d6):
        a1, a2 = d6[..., :3], d6[..., 3:]
        b1 = F.normalize(a1, dim=-1)
        b2 = a2 - (b1 * torch.sum(b1 * a2, dim=-1, keepdim=True))
        b2 = F.normalize(b2, dim=-1)
        b3 = torch.cross(b1, b2, dim=-1)
        return torch.stack((b1, b2, b3), dim=-1)

    def forward(self, pred_rot_6d):
        B, J, C = pred_rot_6d.shape
        device = pred_rot_6d.device
        body_mats = self.cont6d_to_mat(pred_rot_6d)
        eye = torch.eye(3, device=device).view(1, 3, 3).expand(B, 3, 3)
        zeros = torch.zeros((B, 3), device=device)
        global_rots = [None] * 22
        global_pos = [None] * 22
        global_rots[0] = eye
        global_pos[0] = zeros
        off1 = self.offsets[1].view(1, 3, 1)
        global_rots[1] = eye
        global_pos[1] = global_pos[0] + torch.matmul(global_rots[0], off1).squeeze(-1)
        for i in range(2, 22):
            p = self.parents[i].item()
            local_rot = body_mats[:, i-2]
            global_rots[i] = torch.matmul(global_rots[p], local_rot)
            off = self.offsets[i].view(1, 3, 1)
            rot_off = torch.matmul(global_rots[p], off).squeeze(-1)
            global_pos[i] = global_pos[p] + rot_off
        full_pos = torch.stack(global_pos, dim=1)
        return full_pos[:, 2:22, :]

def get_plotting_parents():
    original_parents = get_totalcapture_skeleton()['parents']
    plot_parents = []
    for i in range(2, 22):
        p_idx = original_parents[i]
        if p_idx < 2:
            plot_parents.append(-1)
        else:
            plot_parents.append(p_idx - 2)
    return plot_parents

PLOTTING_PARENTS = get_plotting_parents()

def load_gt_data():
    print(f"Loading GT: {INPUT_FILE}")
    data = np.nan_to_num(np.load(INPUT_FILE).astype(np.float32))
    raw_coords = data[:, :, 0:3]
    return align_to_canonical_frame(raw_coords)

def run_inference():
    print(f"--- Inference on {DEVICE} ---")

    model = MotionTransformer(
        num_joints=27, input_feats=14, output_joints=20,
        d_model=512, num_layers=4, n_head=8, d_ff=1024,
        dropout=0.1, max_len=512
    ).to(DEVICE)

    checkpoint = torch.load(CHECKPOINT_FILE, map_location=DEVICE)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state_dict)
    model.eval()

    raw_data = np.nan_to_num(np.load(INPUT_FILE).astype(np.float32))
    features, _ = process_blazepose_frames(raw_data, WINDOW_SIZE)
    input_tensor = torch.from_numpy(features).to(DEVICE)

    fk_engine = CanonicalFK().to(DEVICE)
    predictions_pos = []

    with torch.no_grad():
        for i in range(0, len(input_tensor), 64):
            batch = input_tensor[i:i + 64]
            pred_rot = model(batch)
            last_frame_rot = pred_rot[:, -1, :, :]
            last_frame_pos = fk_engine(last_frame_rot)
            predictions_pos.append(last_frame_pos.cpu().numpy())

    full_pred = np.concatenate(predictions_pos, axis=0)
    print(f"Inference shape: {full_pred.shape}")
    return full_pred

def main():
    gt_data = load_gt_data()
    inf_data = run_inference()

    num_frames = min(len(gt_data), len(inf_data), MAX_FRAMES)
    print(f"Rendering {num_frames} frames at {FPS} FPS (720p)...")

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    ax_left = fig.add_subplot(121, projection='3d')
    ax_right = fig.add_subplot(122, projection='3d')

    def setup_ax(ax, title):
        ax.set_xlabel('X')
        ax.set_ylabel('Z')
        ax.set_zlabel('Y')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.view_init(elev=CAM_ELEV, azim=CAM_AZIM)
        ax.invert_zaxis()

    # --- Left: BlazePose (Canonical, no hip rot) ---
    gt_margin = 0.2
    gt_all = gt_data[:num_frames].reshape(-1, 3)
    ax_left.set_xlim(gt_all[:, 0].min() - gt_margin, gt_all[:, 0].max() + gt_margin)
    ax_left.set_ylim(gt_all[:, 2].min() - gt_margin, gt_all[:, 2].max() + gt_margin)  # data Z → mpl Y
    ax_left.set_zlim(gt_all[:, 1].min() - gt_margin, gt_all[:, 1].max() + gt_margin)  # data Y → mpl Z
    setup_ax(ax_left, "BlazePose (Canonical)")

    gt_scat = ax_left.scatter([], [], [], c='red', s=50)
    gt_lines = []
    for _ in BLAZEPOSE_BONES:
        line, = ax_left.plot([], [], [], 'b-', lw=2)
        gt_lines.append(line)

    ax_right.set_xlim(-1.0, 1.0)
    ax_right.set_ylim(-1.0, 1.0)
    ax_right.set_zlim(-1.0, 1.0)
    setup_ax(ax_right, "Temporal Hip Only (TC)")

    inf_scat = ax_right.scatter([], [], [], c='red', s=20)
    inf_lines = []
    for _ in PLOTTING_PARENTS:
        line, = ax_right.plot([], [], [], 'b-', lw=2)
        inf_lines.append(line)

    fig.suptitle("BlazePose vs Temporal Hip Only (TC)", fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    def update(frame):
        coords = gt_data[frame]
        xs, ys, zs = coords[:, 0], coords[:, 2], coords[:, 1]
        gt_scat._offsets3d = (xs, ys, zs)
        for i, (p1, p2) in enumerate(BLAZEPOSE_BONES):
            if p1 < len(coords) and p2 < len(coords):
                gt_lines[i].set_data_3d(
                    [coords[p1, 0], coords[p2, 0]],
                    [coords[p1, 2], coords[p2, 2]],
                    [coords[p1, 1], coords[p2, 1]],
                )

        pose = inf_data[frame]
        ix, iy, iz = pose[:, 0], pose[:, 2], pose[:, 1]
        inf_scat._offsets3d = (ix, iy, iz)
        for i, p_idx in enumerate(PLOTTING_PARENTS):
            if p_idx == -1:
                inf_lines[i].set_data([0, ix[i]], [0, iy[i]])
                inf_lines[i].set_3d_properties([0, iz[i]])
            else:
                inf_lines[i].set_data([ix[p_idx], ix[i]], [iy[p_idx], iy[i]])
                inf_lines[i].set_3d_properties([iz[p_idx], iz[i]])

        return []

    anim = FuncAnimation(fig, update, frames=num_frames, interval=1000 / FPS, blit=False)

    print(f"Saving video to: {OUTPUT_VIDEO}")
    writer = FFMpegWriter(fps=FPS, metadata={'title': 'GT vs Inference'}, bitrate=5000)
    anim.save(OUTPUT_VIDEO, writer=writer)
    print(f"✅ Video saved: {OUTPUT_VIDEO}")
    plt.close(fig)

if __name__ == "__main__":
    main()
