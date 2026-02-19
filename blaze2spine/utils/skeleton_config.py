# -*- coding: utf-8 -*-
"""
TotalCapture Skeleton Configuration (Re-oriented)
=================================================
22-joint skeleton for TotalCapture dataset.

Coordinate System (User Specified):
- X+: Right
- Y+: Down
- Z+: Forward (-Z towards camera)
"""

import torch

# 22 joint names (Unchanged)
JOINT_NAMES = [
    "Hips_pos",
    "Hips_rot",
    "Spine",
    "Spine1",
    "Spine2",
    "Spine3",
    "Neck",
    "Head",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "RightUpLeg",
    "RightLeg",
    "RightFoot",
    "LeftUpLeg",
    "LeftLeg",
    "LeftFoot",
]

PARENTS = [
    -1, 0, 1, 2, 3, 4, 5, 6, 5, 8, 9, 10, 5, 12, 13, 14, 1, 16, 17, 1, 19, 20
]

OFFSETS_METERS = torch.tensor([
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [0.0, -0.0693, 0.0462],
    [0.0, -0.0909, 0.0160],
    [0.0, -0.0920, 0.0080],
    [0.0, -0.0923, 0.0],
    [0.0, -0.2424, -0.0346],
    [0.0, -0.1250, -0.0220],
    [-0.0292, -0.1576, -0.0486],
    [-0.1449, 0.0, 0.0],
    [-0.2889, 0.0, 0.0],
    [-0.2196, 0.0, 0.0],
    [0.0292, -0.1576, -0.0486],
    [0.1449, 0.0, 0.0],
    [0.2889, 0.0, 0.0],
    [0.2196, 0.0, 0.0],
    [-0.0866, 0.0253, 0.0],
    [0.0, 0.3789, 0.0],
    [0.0, 0.3754, 0.0],
    [0.0866, 0.0253, 0.0],
    [0.0, 0.3789, 0.0],
    [0.0, 0.3754, 0.0],
], dtype=torch.float32)


# # x,y,z changed to -x,-z,-y
# OFFSETS_METERS = torch.tensor([
#     [ 0.0,      0.0,      0.0     ],  # 0: Hips_pos
#     [ 0.0,      0.0,      0.0     ],  # 1: Hips_rot
#     [ 0.0,     -0.0462,   0.0693  ],  # 2: Spine
#     [ 0.0,     -0.0160,   0.0909  ],  # 3: Spine1
#     [ 0.0,     -0.0080,   0.0920  ],  # 4: Spine2
#     [ 0.0,      0.0,      0.0923  ],  # 5: Spine3
#     [ 0.0,      0.0346,   0.2424  ],  # 6: Neck
#     [ 0.0,      0.0220,   0.1250  ],  # 7: Head
#     [-0.0292,   0.0486,   0.1576  ],  # 8: RightShoulder
#     [-0.1449,   0.0,      0.0     ],  # 9: RightArm
#     [-0.2889,   0.0,      0.0     ],  # 10: RightForeArm
#     [-0.2196,   0.0,      0.0     ],  # 11: RightHand
#     [ 0.0292,   0.0486,   0.1576  ],  # 12: LeftShoulder
#     [ 0.1449,   0.0,      0.0     ],  # 13: LeftArm
#     [ 0.2889,   0.0,      0.0     ],  # 14: LeftForeArm
#     [ 0.2196,   0.0,      0.0     ],  # 15: LeftHand
#     [-0.0866,   0.0,     -0.0253  ],  # 16: RightUpLeg
#     [ 0.0,      0.0,     -0.3789  ],  # 17: RightLeg
#     [ 0.0,      0.0,     -0.3754  ],  # 18: RightFoot
#     [ 0.0866,   0.0,     -0.0253  ],  # 19: LeftUpLeg
#     [ 0.0,      0.0,     -0.3789  ],  # 20: LeftLeg
#     [ 0.0,      0.0,     -0.3754  ],  # 21: LeftFoot
# ], dtype=torch.float32)


def get_totalcapture_skeleton():
    return {
        'parents': PARENTS,
        'offsets': OFFSETS_METERS,
        'joint_names': JOINT_NAMES
    }