import torch
import torchvision
import numpy as np
import torch.nn.functional as F
from detectron2.config import get_cfg

from src.thirdparty.GLEE.glee.models.glee_model import GLEE_Model
from src.thirdparty.GLEE.glee.config_deeplab import add_deeplab_config
from src.thirdparty.GLEE.glee.config import add_glee_config
from src.mapping.categories import GLEECategories

CATEGORIES = [cat["name"].lower() for cat in GLEECategories]

class GLEEHandler():
    def __init__(self, config, device="cuda:0"):
        self._device = device
        self._glee_model = self._init_glee(
            config.MODEL.GLEE_CONFIG_PATH, config.MODEL.GLEE_MODEL_PATH, device
        )

    def _init_glee(self, config_path, model_path, device):
        cfg_swin = get_cfg()
        add_deeplab_config(cfg_swin)
        add_glee_config(cfg_swin)
        conf_files_swin = config_path
        model_swin = torch.load(model_path)
        cfg_swin.merge_from_file(conf_files_swin)
        GLEEmodel_swin = GLEE_Model(cfg_swin, None, device, None, True).to(device)
        GLEEmodel_swin.load_state_dict(model_swin, strict=False)
        GLEEmodel_swin.eval()
        return GLEEmodel_swin
    
    def _glee_segmentation(
            self,
            img: np.ndarray,
            num_instances: int = 15,
            threshold: float = 0.25,
            device: str = "cuda:0",
    ):
        pixel_mean = torch.Tensor([123.675, 116.28, 103.53]).to(device).view(3, 1, 1)
        pixel_std = torch.Tensor([58.395, 57.12, 57.375]).to(device).view(3, 1, 1)
        normalizer = lambda x: (x - pixel_mean) / pixel_std
        ori_img = torch.as_tensor(np.ascontiguousarray(img.transpose(2, 0, 1)))
        ori_img = normalizer(ori_img.to(device))[None, ]

        _, _, h, w = ori_img.shape
        resizer = torchvision.transforms.Resize(800)
        resize_img = resizer(ori_img)
        img_size = torch.as_tensor((resize_img.shape[-2], resize_img.shape[-1]))
        re_size = resize_img.shape[-2:]
        stride = 32
        padding_size = ((img_size + stride - 1).div(stride, rounding_mode="floor") * stride).tolist()
        infer_img = torch.zeros(1, 3, padding_size[0], padding_size[1]).to(resize_img)
        infer_img[0, :, :img_size[0], :img_size[1]] = resize_img
        
        prompt_list = []
        with torch.no_grad():
            (outputs, _) = self._glee_model(
                infer_img, prompt_list, task="coco", batch_name_list=CATEGORIES, is_train=False
            )
        topK_instance = max(num_instances, 1)
        mask_pred = outputs["pred_masks"][0]
        mask_cls = outputs["pred_logits"][0]
        scores = mask_cls.sigmoid().max(-1)[0]
        scores, topk_indices = scores.topk(topK_instance, sorted=True)
        valid = scores > threshold
        topk_indices = topk_indices[valid]
        scores = scores[valid]
        pred_cls = mask_cls[topk_indices].max(-1)[1].tolist()
        if len(pred_cls) == 0:
            return [], [], []
        
        mask_pred = mask_pred[topk_indices]
        pred_masks = F.interpolate(
            mask_pred[None, ], size=(padding_size[0], padding_size[1]), mode="bilinear", align_corners=False
        )
        pred_masks = pred_masks[:, :, :re_size[0], :re_size[1]]
        pred_masks = F.interpolate(
            pred_masks, size=(h, w), mode="bilinear", align_corners=False
        )
        pred_masks = (pred_masks > 0).detach().cpu().numpy()[0]
        
        return pred_masks, pred_cls, scores

    def get_semantic_info(
            self, 
            img: np.ndarray, 
            threshold: int = 50
    ):
        pred_masks, pred_cls, scores = self._glee_segmentation(img)
        semantic_img = np.zeros_like(img[:, :, 0], dtype=np.uint8)
        for mask, cls in zip(pred_masks, pred_cls):
            mask_size = mask.sum()
            if mask_size > threshold:
                semantic_img[mask] = cls
        
        return semantic_img, pred_masks, pred_cls, scores
        
