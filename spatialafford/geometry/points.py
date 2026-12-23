import numpy as np


def generate_point(
    rgb_image,
    depth_image,
    mask,
    intrinsic,
    pose=None,
):
    """Generate 3D point coordinates and related rgb feature
    Args:
        rgb_image: (h, w, 3) rgb
        depth_image: (h, w) depth
        mask: (h, w) 0 or 1
        intrinsic: (3, 3)
        subsample: int
            resize stride
        world_coordinate: bool
        pose: (4, 4) matrix
            transfer from camera to world coordindate
    Returns:
        points: (N, 3) point cloud coordinates
            in world-coordinates if world_coordinate==True
            else in camera coordinates
        rgb_feat: (N, 3) rgb feature of each point
    """
    intrinsic_4x4 = np.identity(4)
    intrinsic_4x4[:3, :3] = intrinsic

    v, u = np.where(mask > 0)

    d = depth_image[v, u]

    d_filter = d != 0
    mat = np.vstack(
        (
            u[d_filter] * d[d_filter],
            v[d_filter] * d[d_filter],
            d[d_filter],
            np.ones_like(u[d_filter]),
        )
    )
    new_points_3d = np.dot(np.linalg.inv(intrinsic_4x4), mat)[:3]
    if pose is not None:
        new_points_3d_padding = np.vstack(
            (new_points_3d, np.ones((1, new_points_3d.shape[1])))
        )
        world_coord_padding = np.dot(pose, new_points_3d_padding)
        new_points_3d = world_coord_padding[:3]

    rgb_feat = rgb_image[v, u][d_filter]

    return new_points_3d.T, rgb_feat


def convert_world_pcd_to_cam_uv_xyz(world_pcd, cam_to_world_RT, cam_K):
    world_to_cam_RT = np.linalg.pinv(cam_to_world_RT)
    cam_points = world_to_cam_RT @ np.concatenate([world_pcd, np.ones((world_pcd.shape[0], 1))], axis=1).T
    cam_points = (cam_points.T)[:, :3]
    cam_uv = (cam_K @ cam_points.T).T
    cam_uv = cam_uv[:,:2] / cam_uv[:, 2:]
    cam_uv = np.round(cam_uv).astype(np.int32)
    return cam_uv, cam_points

def denoise(pcd, eps=0.04, min_points=4, min_ratio=0.2, do_rm_noise=True):
    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points)) + 1  # -1 for noise
    mask = np.ones(len(labels), dtype=bool)
    count = np.bincount(labels)

    max_cnt = 0
    valid_label = 0
    # remove component with less than min_ratio% points
    for i in range(len(count)):
        if count[i] < min_ratio * len(labels):
            mask[labels == i] = False
        if count[i] > max_cnt:
            valid_label = i
            max_cnt = count[i]
    if np.sum(mask) == 0:
        mask[labels == valid_label] = True

    remain_index = np.where(mask)[0]
    pcd = pcd.select_by_index(remain_index)
    if do_rm_noise:
        pcd, index = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        remain_index = remain_index[index]
    return pcd, remain_index

def denoise_keep_max(pcd, eps=0.04, min_points=4, do_rm_noise=True):
    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points)) + 1  # -1 for noise
    mask = np.zeros(len(labels), dtype=bool)
    count = np.bincount(labels)

    # remove component with less than 20% points
    max_cnt = 0
    valid_label = 0
    for i in range(len(count)):
        if count[i] > max_cnt:
            valid_label = i
            max_cnt = count[i]
    mask[labels == valid_label] = True

    remain_index = np.where(mask)[0]
    pcd = pcd.select_by_index(remain_index)

    if do_rm_noise:
        pcd, index = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        remain_index = remain_index[index]
    return pcd, remain_index    


def filter_boundary(depth, delta=0.05):
    remove_mask = np.zeros(depth.shape).astype(bool)
    delta_depth_1 = np.abs(depth[1:, :] - depth[:-1, :])
    delta_depth_2 = np.abs(depth[:, 1:] - depth[:, :-1])
    remove_mask[1:, :] = remove_mask[1:, :] | (delta_depth_1 > delta)
    remove_mask[:-1, :] = remove_mask[:-1, :] | (delta_depth_1 > delta)
    remove_mask[:, 1:] = remove_mask[:, 1:] | (delta_depth_2 > delta)
    remove_mask[:, :-1] = remove_mask[:, :-1] | (delta_depth_2 > delta)
    depth[remove_mask] = 0
    return depth    