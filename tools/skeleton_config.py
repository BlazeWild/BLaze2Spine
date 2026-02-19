import torch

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




def get_totalcapture_skeleton():
    return {
        'parents': PARENTS,
        'offsets': OFFSETS_METERS,
        'joint_names': JOINT_NAMES
    }