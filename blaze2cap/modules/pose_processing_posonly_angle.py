import numpy as np

NUM_JOINTS = 27

PARENTS = np.array([
    25, 0, 0, 25, 25, 3, 4, 5, 6,
    7, 8, 7, 8, 7, 8,
    26, 26, 15, 16, 17, 18, 19, 20,
    19, 20,
    26, 26
])

CHILDREN = np.array([
    0, 0, 0, 5, 6, 7, 8, 11, 12,
    9, 10, 11, 12, 13, 14,
    17, 18, 19, 20, 23, 24, 23, 24,
    23, 24,
    0, 25
])

for i in [1, 2, 9, 10, 11, 12, 13, 14, 21, 22, 23, 24]:
    CHILDREN[i] = i

I_L_HIP = 15
I_R_HIP = 16
I_MIDHIP = 26
I_NOSE = 0
I_L_SH = 3
I_R_SH = 4

def add_virtual_joints(raw_data):
    """
    Input: (F, 25, 7) -> Output: (F, 27, 7)
    """
    l_hip, r_hip = raw_data[:, I_L_HIP], raw_data[:, I_R_HIP]
    l_sh, r_sh = raw_data[:, I_L_SH], raw_data[:, I_R_SH]

    neck = np.zeros((raw_data.shape[0], 7), dtype=np.float32)
    mid_hip = np.zeros((raw_data.shape[0], 7), dtype=np.float32)

    mid_hip[:, 0:3] = (l_hip[:, 0:3] + r_hip[:, 0:3]) / 2.0
    neck[:, 0:3]    = (l_sh[:, 0:3]  + r_sh[:, 0:3])  / 2.0
    mid_hip[:, 5] = np.minimum(l_hip[:, 5], r_hip[:, 5])
    mid_hip[:, 6] = raw_data[:, 0, 6]
    neck[:, 5] = np.minimum(l_sh[:, 5], r_sh[:, 5])
    neck[:, 6] = raw_data[:, 0, 6]

    return np.concatenate([raw_data, neck[:, np.newaxis], mid_hip[:, np.newaxis]], axis=1)

def align_to_canonical_frame(pos_data):
    l_hip = pos_data[:, I_L_HIP]
    r_hip = pos_data[:, I_R_HIP]
    x_axis = r_hip - l_hip
    x_len = np.linalg.norm(x_axis, axis=1, keepdims=True) + 1e-8
    x_axis = x_axis / x_len
    
    global_y = np.zeros_like(x_axis)
    global_y[:, 1] = 1.0 
    
    z_axis = np.cross(x_axis, global_y)
    z_len = np.linalg.norm(z_axis, axis=1, keepdims=True) + 1e-8
    z_axis = z_axis / z_len
    
    y_axis = np.cross(z_axis, x_axis)
    
    rot_mat = np.stack([x_axis, y_axis, z_axis], axis=2)
    pos_aligned = np.einsum('bjk,bkp->bjp', pos_data, rot_mat)
    
    return pos_aligned

def process_blazepose_frames(raw_data, window_size):
    data_27 = add_virtual_joints(raw_data)
    pos = data_27[:, :, 0:3]
    vis = data_27[:, :, 5:6]
    anchor = data_27[:, :, 6:7]
    
    # 3. Center at MidHip
    root_pos = pos[:, I_MIDHIP:I_MIDHIP+1, :]
    pos_centered = pos - root_pos
    
    # 4. Canonical Alignment
    pos_canonical = align_to_canonical_frame(pos_centered)
    
    # 5. Features
    # A. Velocity
    velocity = np.zeros_like(pos_canonical)
    velocity[1:] = pos_canonical[1:] - pos_canonical[:-1]
    is_start = (anchor[:, 0, 0] == 0)
    velocity[is_start] = 0.0
    
    # B. Structure Vectors
    parent_vecs = pos_canonical - pos_canonical[:, PARENTS]
    child_vecs = pos_canonical[:, CHILDREN] - pos_canonical
    
    # 6. Stack (14 dims)
    # 3(pos) + 3(vel) + 3(parent) + 3(child) + 1(vis) + 1(anc)
    features = np.concatenate([
        pos_canonical, 
        velocity, 
        parent_vecs, 
        child_vecs, 
        vis, 
        anchor
    ], axis=2)
    
    # 7. Windowing
    F = features.shape[0]
    N = window_size
    padding = np.repeat(features[0:1], N-1, axis=0)
    padded = np.concatenate([padding, features], axis=0)
    
    s0, s1, s2 = padded.strides
    X_windows = np.lib.stride_tricks.as_strided(
        padded, shape=(F, N, 27, 14), strides=(s0, s0, s1, s2)
    )
    
    M_masks = np.zeros((F, N), dtype=bool)
    
    return X_windows.copy(), M_masks