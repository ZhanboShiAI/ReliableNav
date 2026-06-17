import quaternion
import numpy as np
import open3d as o3d

from scipy.spatial.transform import Rotation as R
from scipy.spatial.distance import cdist

def mask2ptcloud(
        depth_img: np.ndarray,
        mask: np.ndarray,
        intrinsics: np.ndarray,
        voxel_size: float = 0.05,
) -> o3d.geometry.PointCloud:
    ptcloud = o3d.geometry.PointCloud()

    depth_img = np.squeeze(depth_img)
    mask = np.squeeze(mask)

    u, v = np.meshgrid(np.arange(depth_img.shape[1]), np.arange(depth_img.shape[0]))
    z = depth_img
    valid = (z > 0) & (z < 5) & mask
    x = (u - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y = (v - intrinsics[1, 2]) * z / intrinsics[1, 1]

    points = np.stack([x, y, z], axis=-1)[valid]

    ptcloud.points = o3d.utility.Vector3dVector(points)
    r = ptcloud.get_rotation_matrix_from_xyz((np.pi, 0, 0))
    ptcloud.rotate(r, center=(0, 0, 0))

    ds_ptcloud = ptcloud.voxel_down_sample(voxel_size)

    return ds_ptcloud

def ptcloud_cluster_filter(
        ptcloud: o3d.geometry.PointCloud,
        eps: float = 0.3,
        min_points: int = 15,
        point_threshold: int = 30,
) -> o3d.geometry.PointCloud:
    ptcloud_return = o3d.geometry.PointCloud()
    labels = np.asarray(ptcloud.cluster_dbscan(
        eps=eps, min_points=min_points, print_progress=False,
    ))
    unique_labels = np.unique(labels)
    valid_labels = [
        label for label in unique_labels 
        if label != -1 and np.sum(labels == label) > point_threshold
    ]
    for label in valid_labels:
        cluster_pts = ptcloud.select_by_index(np.where(labels == label)[0])
        ptcloud_return += cluster_pts
        
    return ptcloud_return

def ptcloud_cluster_list(
        ptcloud: o3d.geometry.PointCloud,
        eps: float = 1.0,
        min_points: int = 15,
        point_threshold: int = 30,
) -> list[o3d.geometry.PointCloud]:
    ptcloud_return = list[o3d.geometry.PointCloud]()
    labels = np.asarray(ptcloud.cluster_dbscan(
        eps=eps, min_points=min_points, print_progress=False,
    ))
    unique_labels = np.unique(labels)
    valid_labels = [
        label for label in unique_labels 
        if label != -1 and np.sum(labels == label) > point_threshold
    ]
    for label in valid_labels:
        cluster_pts = ptcloud.select_by_index(np.where(labels == label)[0])
        cluster_ptcloud = o3d.geometry.PointCloud()
        cluster_ptcloud.points = o3d.utility.Vector3dVector(
            np.asarray(cluster_pts.points)
        )
        ptcloud_return.append(cluster_ptcloud)

    # merge the ptclouds with small distance
    merged_ptclouds = list[o3d.geometry.PointCloud]()
    while ptcloud_return:
        base_ptcloud = ptcloud_return.pop(0)
        merged = False

        for i in range(len(ptcloud_return)):
            other_ptcloud = ptcloud_return[i]
            dists = cdist(np.asarray(base_ptcloud.points), np.asarray(other_ptcloud.points))
            if np.mean(dists) < 0.1:
                base_ptcloud += other_ptcloud
                merged = True
                ptcloud_return.pop(i)
                break

        if merged:
            ptcloud_return.insert(0, base_ptcloud)
        else:
            merged_ptclouds.append(base_ptcloud)

    return merged_ptclouds

def ptcloud2mask(
        ptcloud: o3d.geometry.PointCloud,
        pos: np.ndarray,
        rot: quaternion.quaternion,
        intrinsics: np.ndarray,
        h_img: int,
        w_img: int,
) -> np.ndarray:
    points = np.asarray(ptcloud.points)
    points_homo = np.hstack([
        points, np.ones((points.shape[0], 1)),
    ])
    
    extrinsics = np.eye(4)
    extrinsics[:3, :3] = R.from_quat([rot.x, rot.y, rot.z, rot.w]).as_matrix()
    extrinsics[:3, 3] = pos
    extrinsics = np.linalg.inv(extrinsics)

    cam_points = np.matmul(extrinsics, points_homo.T).T[:, :3]
    depth_values = -cam_points[:, 2]
    # N * 1
    x = (cam_points[:, 0] * intrinsics[0, 0] / depth_values + intrinsics[0, 2]).astype(np.int32)
    # N * 1
    z = (-cam_points[:, 1] * intrinsics[1, 1] / depth_values - intrinsics[1, 2] + intrinsics[1, 2] * 2 - 1).astype(np.int32)
    valid = (
        (x >= 0) & (x < w_img) &
        (z >= 0) & (z < h_img) &
        (depth_values > 0) & (depth_values < 5.0)
    )

    mask = np.zeros((h_img, w_img), dtype=bool)
    mask[z[valid], x[valid]] = True

    return mask