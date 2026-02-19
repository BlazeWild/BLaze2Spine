#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from skeleton_config import JOINT_NAMES, PARENTS, OFFSETS_METERS


def compute_joint_positions(offsets, parents):
    n_joints = len(parents)
    positions = np.zeros((n_joints, 3))
    
    if hasattr(offsets, 'numpy'):
        offsets = offsets.numpy()
    else:
        offsets = np.array(offsets)
    
    for i in range(n_joints):
        if parents[i] == -1:
            positions[i] = offsets[i]
        else:
            positions[i] = positions[parents[i]] + offsets[i]
    
    return positions


def plot_skeleton_3d(positions, parents, joint_names):
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2], 
               c='red', s=50, marker='o', label='Joints')
    
    for i, parent_idx in enumerate(parents):
        if parent_idx != -1:
            xs = [positions[parent_idx, 0], positions[i, 0]]
            ys = [positions[parent_idx, 1], positions[i, 1]]
            zs = [positions[parent_idx, 2], positions[i, 2]]
            ax.plot(xs, ys, zs, 'b-', linewidth=2, alpha=0.7)
    
    for i, name in enumerate(joint_names):
        ax.text(positions[i, 0], positions[i, 1], positions[i, 2], 
                f'  {i}:{name}', fontsize=8)
    
    ax.set_xlabel('X (Right +)', fontsize=12)
    ax.set_ylabel('Y (Down +)', fontsize=12)
    ax.set_zlabel('Z (Forward +)', fontsize=12)
    ax.set_title('TotalCapture Skeleton Structure (22 Joints)', fontsize=14, fontweight='bold')
    
    all_coords = positions.flatten()
    max_range = np.abs(all_coords).max()
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([-max_range, max_range])
    
    # Alternative: set equal aspect ratio
    ax.set_box_aspect([1, 1, 1])
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    # Legend
    ax.legend()
    
    plt.tight_layout()
    return fig, ax


def main():
    print("Computing joint positions from offsets...")
    positions = compute_joint_positions(OFFSETS_METERS, PARENTS)
    
    print(f"Number of joints: {len(JOINT_NAMES)}")
    print(f"Position range: X=[{positions[:, 0].min():.3f}, {positions[:, 0].max():.3f}], "
          f"Y=[{positions[:, 1].min():.3f}, {positions[:, 1].max():.3f}], "
          f"Z=[{positions[:, 2].min():.3f}, {positions[:, 2].max():.3f}]")
    
    print("\nJoint Positions:")
    for i, (name, pos) in enumerate(zip(JOINT_NAMES, positions)):
        print(f"{i:2d}. {name:20s}: [{pos[0]:7.4f}, {pos[1]:7.4f}, {pos[2]:7.4f}]")
    
    print("\nPlotting skeleton...")
    fig, ax = plot_skeleton_3d(positions, PARENTS, JOINT_NAMES)
    
    plt.show()
    print("Done!")


if __name__ == "__main__":
    main()
