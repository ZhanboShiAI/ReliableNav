from typing import Union
import quaternion
import numpy as np

from habitat_sim.utils.common import d3_40_colors_rgb

def draw_img(img: np.ndarray) -> np.ndarray:
    shape = img.shape
    assert len(shape) >= 2, "The image must have at least 2 dimensions."

    if len(shape) == 2:
        img = np.expand_dims(img, axis=-1)

    img = img[:, :, 0]
    rgb_img = np.zeros((shape[0], shape[1], 3), dtype=np.uint8)
    mask = (img > 0)
    rgb_img[mask] = d3_40_colors_rgb[img[mask] % 40]

    return rgb_img

def euclidean_dist(
        pos_list: Union[list[list[float]], list[float], np.ndarray], 
        pos: np.ndarray
) -> np.ndarray:
    if len(pos_list) == 0:
        return np.array([])
    np_pos_list = np.asarray(pos_list)
    if np_pos_list.ndim == 1:
        np_pos_list = np.expand_dims(np_pos_list, axis=0)
    if pos.ndim == 1:
        pos = np.expand_dims(pos, axis=0)
    return np.linalg.norm(np_pos_list - pos, axis=1)

def quat2degree(quat: quaternion.quaternion) -> int:
    pitch = np.arctan2(
        2 * (quat.w * quat.y + quat.z * quat.x), 
        1 - 2 * (quat.y ** 2 + quat.z ** 2)
    )
    degree = np.round((270 - np.degrees(pitch)) % 360)
    return int(degree)

