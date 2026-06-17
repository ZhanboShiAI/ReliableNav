import cv2
import numpy as np
import matplotlib.pyplot as plt

def _stitch_img(
        rgb_list: list[np.ndarray],
) -> np.ndarray:
    stitcher = cv2.Stitcher_create() # type: ignore
    try:
        status, rgb_panorama = stitcher.stitch(rgb_list)
        if status == cv2.Stitcher_OK: # type: ignore
            return rgb_panorama
        raise Exception("Failed to stitch rgb images")
    except:
        return rgb_list[1]

def get_stitched_img(
        rgb_imgs: list[np.ndarray], 
        idxs: list[int],
) -> list[np.ndarray]:
    rgb_return = []

    for idx in idxs:
        left_idx = (idx + 1) % len(rgb_imgs)
        right_idx = (idx - 1) % len(rgb_imgs)
        rgb_list = [rgb_imgs[left_idx], rgb_imgs[idx], rgb_imgs[right_idx]]
        
        stitched_rgb = _stitch_img(rgb_list)
        plt.imsave("stitched_{}.png".format(idx), stitched_rgb)
        rgb_return.append(stitched_rgb)

    return rgb_return    