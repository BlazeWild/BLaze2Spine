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

I_NOSE, I_L_SH, I_R_SH = 0, 3, 4
I_L_HIP, I_R_HIP, I_MIDHIP = 15, 16, 26

def add_virtual_joints(raw_data):
    l_hip, r_hip = raw_data[:, I_L_HIP], raw_data[:, I_R_HIP]
    l_sh, r_sh = raw_data[:, I_L_SH], raw_data[:, I_R_SH]

    neck = np.zeros((raw_data.shape[0], 7), dtype=np.float32)
    mid_hip = np.zeros((raw_data.shape[0], 7), dtype=np.float32)

    mid_hip[:, 0:5] = (l_hip[:, 0:5] + r_hip[:, 0:5]) / 2.0
    neck[:, 0:5]    = (l_sh[:, 0:5]  + r_sh[:, 0:5])  / 2.0
    
    mid_hip[:, 5] = np.minimum(l_hip[:, 5], r_hip[:, 5])
    neck[:, 5]    = np.minimum(l_sh[:, 5],  r_sh[:, 5])
    
    anchor_flag = raw_data[:, I_NOSE, 6]
    mid_hip[:, 6] = anchor_flag
    neck[:, 6]    = anchor_flag

    return np.concatenate([raw_data, neck[:, np.newaxis], mid_hip[:, np.newaxis]], axis=1)

def get_hip_transform_6d(pos_data):
    r_vec = pos_data[:, I_R_HIP] - pos_data[:, I_L_HIP]
    x_axis = r_vec / (np.linalg.norm(r_vec, axis=1, keepdims=True) + 1e-8)
    
    y_global = np.zeros_like(x_axis); y_global[:, 1] = 1.0
    z_axis = np.cross(x_axis, y_global)
    z_axis = z_axis / (np.linalg.norm(z_axis, axis=1, keepdims=True) + 1e-8)
    y_axis = np.cross(z_axis, x_axis)
    
    rot_mats = np.stack([x_axis, y_axis, z_axis], axis=2)
    abs_6d = np.concatenate([x_axis, y_axis], axis=1)
    
    rot_delta_mats = np.zeros_like(rot_mats)
    rot_delta_mats[0] = np.eye(3)
    prev_T = np.transpose(rot_mats[:-1], (0, 2, 1))
    curr = rot_mats[1:]
    rot_delta_mats[1:] = np.matmul(prev_T, curr)
    
    d_x = rot_delta_mats[:, :, 0]
    d_y = rot_delta_mats[:, :, 1]
    delta_6d = np.concatenate([d_x, d_y], axis=1)
    
    return abs_6d, delta_6d

def align_to_canonical_frame(pos_data):
    l_hip = pos_data[:, I_L_HIP]
    r_hip = pos_data[:, I_R_HIP]
    
    x_axis = r_hip - l_hip
    x_len = np.linalg.norm(x_axis, axis=1, keepdims=True) + 1e-8
    x_axis = x_axis / x_len
    
    global_y = np.zeros_like(x_axis); global_y[:, 1] = 1.0 
    z_axis = np.cross(x_axis, global_y)
    z_len = np.linalg.norm(z_axis, axis=1, keepdims=True) + 1e-8
    z_axis = z_axis / z_len
    y_axis = np.cross(z_axis, x_axis)
    
    rot_mat = np.stack([x_axis, y_axis, z_axis], axis=2)
    pos_aligned = np.einsum('bjk,bkp->bjp', pos_data, rot_mat)
    return pos_aligned

def process_blazepose_frames(raw_data, window_size):
    data_27 = add_virtual_joints(raw_data)
    
    pos_world = data_27[:, :, 0:3]
    vis = data_27[:, :, 5:6]
    anchor = data_27[:, :, 6:7]
    
    root_pos = pos_world[:, I_MIDHIP:I_MIDHIP+1, :]
    pos_centered = pos_world - root_pos

    abs_6d, delta_6d = get_hip_transform_6d(pos_centered)
    
    root_feat = np.zeros((len(abs_6d), 14), dtype=np.float32)
    root_feat[:, 0:6] = abs_6d
    root_feat[:, 6:12] = delta_6d
    
    pos_canonical = align_to_canonical_frame(pos_centered)
    
    vel_canonical = np.zeros_like(pos_canonical)
    vel_canonical[1:] = pos_canonical[1:] - pos_canonical[:-1]
    vel_canonical[anchor[:, 0, 0] == 0] = 0.0
    
    parent_vecs = pos_canonical - pos_canonical[:, PARENTS]
    child_vecs = pos_canonical[:, CHILDREN] - pos_canonical
    
    body_feats = np.concatenate([
        pos_canonical,
        vel_canonical,
        parent_vecs,
        child_vecs,
        vis,
        anchor
    ], axis=2)
    
    final_feats = np.concatenate([root_feat[:, np.newaxis, :], body_feats], axis=1)
    
    F_len, J, C = final_feats.shape
    padded = np.concatenate([np.repeat(final_feats[:1], window_size-1, axis=0), final_feats], axis=0)
    
    s0, s1, s2 = padded.strides
    X_windows = np.lib.stride_tricks.as_strided(
        padded, shape=(F_len, window_size, J, C), strides=(s0, s0, s1, s2)
    )
    
    M_masks = np.zeros((F_len, window_size), dtype=bool)
    
    return X_windows.copy(), M_masks