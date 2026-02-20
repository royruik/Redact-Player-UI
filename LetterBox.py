import cv2
import numpy as np
import torch
import torch.nn.functional as F


class LetterBoxTorch:
    def __init__(self, image_dim_hwc=(2160, 3840, 3), resize_dim_hwc=(640, 640, 3)):
        self.resize_h = resize_dim_hwc[0]
        self.resize_w = resize_dim_hwc[1]
        self.resize_c = resize_dim_hwc[2]
        self.image_h = image_dim_hwc[0]
        self.image_w = image_dim_hwc[1]

        self.resize_ratio = min(self.resize_h/self.image_h, self.resize_w/self.image_w)
        self.unpad_h = int(self.image_h*self.resize_ratio)
        self.unpad_w = int(self.image_w*self.resize_ratio)
        self.dh_top = (self.resize_h - self.unpad_h)//2
        self.dw_left = (self.resize_w - self.unpad_w)//2
        
    def resize_img(self, img: torch.Tensor):
        resize_img = F.interpolate(img, size=(self.unpad_h, self.unpad_w), mode="bilinear")
        out_img = torch.zeros(size=(img.shape[0], img.shape[1], self.resize_h, self.resize_w), dtype=torch.float32, device=img.device)
        out_img[:, :, self.dh_top:self.unpad_h+self.dh_top, self.dw_left:self.unpad_w+self.dw_left] = resize_img 
        return out_img
    
    def bboxes2original(self, bboxes_xyxy: torch.Tensor):
        bboxes_xyxy = bboxes_xyxy.cpu()
        bboxes_xyxy[:, 0] = (bboxes_xyxy[:, 0] - self.dw_left)/self.resize_ratio
        bboxes_xyxy[:, 1] = (bboxes_xyxy[:, 1] - self.dh_top)/self.resize_ratio
        bboxes_xyxy[:, 2] = (bboxes_xyxy[:, 2] - self.dw_left)/self.resize_ratio
        bboxes_xyxy[:, 3] = (bboxes_xyxy[:, 3] - self.dh_top)/self.resize_ratio
        return bboxes_xyxy


class LetterBox:
    def __init__(self, image_dim_hwc=(2560, 3840, 3), resize_dim_hwc=(640, 640, 3)):
        self.resize_h = resize_dim_hwc[0]
        self.resize_w = resize_dim_hwc[1]
        self.resize_c = resize_dim_hwc[2]
        self.image_h = image_dim_hwc[0]
        self.image_w = image_dim_hwc[1]

        self.resize_ratio = min(self.resize_h/self.image_h, self.resize_w/self.image_w)
        self.unpad_h = int(self.image_h*self.resize_ratio)
        self.unpad_w = int(self.image_w*self.resize_ratio)
        self.dh_top = (self.resize_h - self.unpad_h)//2
        self.dw_left = (self.resize_w - self.unpad_w)//2
        
    def resize_img(self, img):
        resize_img = cv2.resize(img, (self.unpad_w, self.unpad_h))
        out_img = np.zeros((self.resize_h, self.resize_w, self.resize_c), dtype=np.uint8)
        out_img[self.dh_top:self.unpad_h+self.dh_top, 
                self.dw_left:self.unpad_w+self.dw_left, :] = resize_img
        
        return out_img
    
    def bboxes2original(self, bboxes_xyxy):
        bboxes_xyxy[:, 0] = (bboxes_xyxy[:, 0] - self.dw_left)/self.resize_ratio
        bboxes_xyxy[:, 1] = (bboxes_xyxy[:, 1] - self.dh_top)/self.resize_ratio
        bboxes_xyxy[:, 2] = (bboxes_xyxy[:, 2] - self.dw_left)/self.resize_ratio
        bboxes_xyxy[:, 3] = (bboxes_xyxy[:, 3] - self.dh_top)/self.resize_ratio

        return bboxes_xyxy.astype(int)
    