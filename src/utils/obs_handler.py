import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from src.utils.misc import draw_img

class ObsHandler():
    def __init__(self, config):
        self._config = config

        self.depth_list = []
        self.instance_list = []
        self.rgb_list = []
        self._init_obs_list()

        self.rgb_path = []
        self.semantic_path = []
        self._init_img_path()


    def _init_obs_list(self) -> None:
        num_img = self._config.TASK_CONFIG.TASK.PANO_ROTATIONS
        if "DEPTH_SENSOR" in self._config.TASK_CONFIG.SIMULATOR.AGENT_0.SENSORS:
            self.depth_list.append("depth")
            for i in range(1, num_img):
                self.depth_list.append(f"depth_{i}")
        if "SEMANTIC_SENSOR" in self._config.TASK_CONFIG.SIMULATOR.AGENT_0.SENSORS:
            self.instance_list.append("semantic")
            for i in range(1, num_img):
                self.instance_list.append(f"semantic_{i}")
        if "RGB_SENSOR" in self._config.TASK_CONFIG.SIMULATOR.AGENT_0.SENSORS:
            self.rgb_list.append("rgb")
            for i in range(1, num_img):
                self.rgb_list.append(f"rgb_{i}")

    def _init_img_path(self) -> None:
        base_path = self._config.LLM.IMG_PATH
        rgb_path = os.path.join(base_path, "rgb")
        semnatic_path = os.path.join(base_path, "semantic")
        for rgb in self.rgb_list:
            if rgb == "rgb":
                rgb = "rgb_0"
            self.rgb_path.append(os.path.join(rgb_path, f"{rgb}.png"))
        for semantic in self.instance_list:
            if semantic == "semantic":
                semantic = "semantic_0"
            self.semantic_path.append(os.path.join(semnatic_path, f"{semantic}.png"))
            
    def save_obs_img(self, observations: dict) -> None:
        assert len(self.rgb_list) > 0, \
            "Func '_save_rgb_obs'(obs_manager.py) error: " + \
            "RGB list is empty. Stop the navigation. Please check the config file."
        
        for i, rgb in enumerate(self.rgb_list):
            rgb_obs = observations[rgb]
            rgb_img = Image.fromarray(rgb_obs)
            rgb_img.save(self.rgb_path[i])

    def save_semantic_img(self, img, idx: int) -> None:
        semantic_img = draw_img(img)
        plt.imsave(self.semantic_path[idx], semantic_img)

    def get_img_path(self, direction_list: list[int]) -> list[str]:
        imgs = []
        for direction in direction_list:
            imgs.append(self.rgb_path[direction])
        
        return imgs
    
    def add_mask(
            self, 
            mask: np.ndarray, 
            direction: int, 
            landmark: str,
            idx: int,
    ) -> None:
        rgb_img = plt.imread(self.rgb_path[direction])
        if rgb_img.dtype == np.float32:
            rgb_img = (rgb_img * 255).astype(np.uint8)
        
        # add highlight mask to the rgb image
        if rgb_img.shape[-1] == 4:
            highlight = np.zeros_like(rgb_img)
            highlight[mask] = [255, 0, 0, 255]
        else:
            highlight = np.zeros_like(rgb_img)
            highlight[mask] = [255, 0, 0]
        rgb_img = cv2.addWeighted(rgb_img, 1, highlight, 0.3, 0) # type: ignore

        # add landmark idx to the rgb image
        moments = cv2.moments(mask.astype(np.uint8)) # type: ignore
        if moments["m00"] != 0:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
        else:
            x, y, w, h = cv2.boundingRect(mask.astype(np.uint8)) # type: ignore
            cx = x + w // 2
            cy = y + h // 2

        font = cv2.FONT_HERSHEY_SIMPLEX # type: ignore
        font_scale = 0.5
        thickness = 1

        text = f"{landmark}_{idx}"
        (text_width, text_height), _ = cv2.getTextSize( # type: ignore
            text, font, font_scale, thickness
        )
        cx = cx - text_width // 2
        cy = cy + text_height // 2
        
        cv2.putText( # type: ignore
            rgb_img, text, (cx, cy), 
            font, font_scale, (0, 0, 0), thickness + 1
        )
        cv2.putText( # type: ignore
            rgb_img, text, (cx, cy), 
            font, font_scale, (255, 255, 255), thickness
        )

        plt.imsave(self.rgb_path[direction], rgb_img)

    def get_attr(self, attr: str):
        return getattr(self, attr, None)
    

    