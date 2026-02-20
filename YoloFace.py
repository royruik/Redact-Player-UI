import torchvision
import torch
from LetterBox import LetterBoxTorch


class YoloFace:
    def __init__(self, model_path, conf=0.5, iou=0.5, stream_dim_hwc=(2160, 3840, 3)):
        self.model_path = model_path
        self.conf = conf
        self.iou = iou
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._model = None
        self._letterbox = LetterBoxTorch(image_dim_hwc=stream_dim_hwc)

        self._model_init()

    def _model_init(self):
        self._model = torch.load(self.model_path, weights_only=False)
        self._model.to(self.device)
        self._model.eval()

    def _preprocess(self, imgs_batch: torch.Tensor):
        img_input_batch = self._letterbox.resize_img(img=imgs_batch)
        img_input_batch = img_input_batch/255.0
        return img_input_batch


    def inference(self, imgs_batch: torch.Tensor):
        """
        
        image_batch --> B x C X H X W
        """

        imgs_preprocessed = self._preprocess(imgs_batch)
        outputs = self._model(imgs_preprocessed.contiguous())[0]  # B x 5 (xywh, conf) x 8400
        outputs = outputs.permute(0, 2, 1) # B x 8400 x 5
        results = self._postprocess(outputs)

        return results

    def _postprocess(self, inf_outputs: torch.Tensor):
        """
        inf_outputs --> B x 8400 x 5
        """
        out = []
        for pred in inf_outputs:
            pred = pred[pred[:, 4] > self.conf]
            bboxes_xywh = pred[:, 0:4]
            scores = pred[:, 4]

            # bboxes in xyxy
            bboxes_xyxy = bboxes_xywh.clone()
            bboxes_xyxy[:, 0] = bboxes_xywh[:, 0] - bboxes_xywh[:, 2]/2
            bboxes_xyxy[:, 1] = bboxes_xywh[:, 1] - bboxes_xywh[:, 3]/2
            bboxes_xyxy[:, 2] = bboxes_xywh[:, 0] + bboxes_xywh[:, 2]/2
            bboxes_xyxy[:, 3] = bboxes_xywh[:, 1] + bboxes_xywh[:, 3]/2

            # NMS
            nms = torchvision.ops.nms(boxes=bboxes_xyxy,
                                    scores=scores,
                                    iou_threshold=self.iou)
            
            bboxes_xyxy_out = bboxes_xyxy[nms]
            scores_out = scores[nms].cpu().numpy()

            # convert bboxes to original image dim
            bboxes_xyxy_original = self._letterbox.bboxes2original(bboxes_xyxy_out).numpy().astype(int)

            out.append({'bbox_xyxy': bboxes_xyxy_original, 'score': scores_out})

        return out
    
