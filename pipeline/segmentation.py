# eval_pipeline/segmentation.py
from __future__ import annotations
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple
import numpy as np
import cv2

class SegmentationModel:
    """
    纯分割版：OpenCV DNN + BiSeNetV2(ONNX)
    - predict_masks(img_bgr, dump_dir?) -> {class: mask(0/1)}
    - 无评分/无权重/无色差计算
    """
    def __init__(self,
                 classes: Iterable[str] = ("sky","ground","vegetation","building","person","vehicle","object","highlight"),
                 onnx_path: Path | str = "weights/bisenetv2_cityscapes_1024x512.onnx",
                 input_size: Tuple[int,int] = (512,1024),   # 固定与ONNX一致
                 mean=(123.675,116.28,103.53),
                 std=(58.395,57.12,57.375),
                 highlight_thresh: int = 240):
        self.classes = tuple(classes)
        self.onnx_path = str(onnx_path)
        self.H, self.W = input_size
        self.mean = np.array(mean, np.float32)
        self.std  = np.array(std,  np.float32)
        self.highlight_thresh = int(highlight_thresh)

        # 通过 cv2.dnn.readNetFromONNX 加载的推理网络对象（CPU 推理）
        self.net = cv2.dnn.readNetFromONNX(self.onnx_path)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)


        try: cv2.setNumThreads(0)
        except Exception: pass

        # Cityscapes trainId → 粗类（可按需调整）
        self.label_map: Dict[str, list[int]] = {
            "sky":        [10],
            "ground":     [0,1,9],
            "vegetation": [8],
            "building":   [2,3,4],
            "person":     [11,12],
            "vehicle":    [13,14,15,16,17,18],
            "object":     [5,6,7],
            "water":      [],        # Cityscapes没有水类
            # "highlight" 走亮度阈值，不在语义输出中
        }

    def predict_masks(self, img_bgr: np.ndarray, dump_dir: Optional[Path|str]=None) -> Dict[str, np.ndarray]:
        return self._seg_by_onnx(img_bgr, dump_dir)

    # --- 内部实现 ---
    def _preprocess(self, img_bgr: np.ndarray) -> np.ndarray:
        x = cv2.resize(img_bgr, (self.W, self.H), cv2.INTER_LINEAR)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32)
        x = (x - self.mean) / self.std
        return np.transpose(x, (2,0,1))[None, ...]

    def _forward(self, blob: np.ndarray) -> np.ndarray:
        self.net.setInput(blob)
        return self.net.forward()

    def _restore_label(self, out: np.ndarray, hw: Tuple[int,int]) -> np.ndarray:
        if out.ndim == 4:  # [1,C,H,W]
            pred = out[0].argmax(0).astype(np.uint8)
        else:              # [1,H,W]
            pred = out[0].astype(np.uint8)
        H0, W0 = hw
        return cv2.resize(pred, (W0, H0), cv2.INTER_NEAREST)

    def _highlight_mask(self, img_bgr: np.ndarray, exclude: Optional[np.ndarray]=None) -> np.ndarray:
        Y = (0.114*img_bgr[:,:,0] + 0.587*img_bgr[:,:,1] + 0.299*img_bgr[:,:,2]).astype(np.float32)
        m = (Y >= self.highlight_thresh).astype(np.uint8)
        if exclude is not None: m = (m & (1 - exclude)).astype(np.uint8)
        return m

    def _seg_by_onnx(self, img_bgr: np.ndarray, save_dir: Optional[Path|str]) -> Dict[str, np.ndarray]:
        H0, W0 = img_bgr.shape[:2]
        pred = self._restore_label(self._forward(self._preprocess(img_bgr)), (H0, W0))

        masks: Dict[str, np.ndarray] = {}
        for cls in self.classes:
            if cls == "highlight":
                continue
            ids = self.label_map.get(cls, [])
            masks[cls] = (np.isin(pred, ids).astype(np.uint8) if ids
                          else np.zeros((H0, W0), np.uint8))
        if "highlight" in self.classes:
            masks["highlight"] = self._highlight_mask(img_bgr, exclude=masks.get("sky"))

        if save_dir is not None:
            sd = Path(save_dir); sd.mkdir(parents=True, exist_ok=True)
            for cls, m in masks.items():
                cv2.imwrite(str(sd / f"{cls}.png"), m * 255)

        return masks


def make_segmentation_model(cfg) -> object:
    backend = getattr(cfg, "backend", "dnn")
    classes = getattr(cfg, "classes", ("sky","ground","vegetation","building","person","vehicle","object","highlight"))
    onnx_path = getattr(cfg, "onnx_path", "weights/bisenetv2_cityscapes_1024x512.onnx")
    input_size = tuple(getattr(cfg, "input_size", (512,1024)))
    highlight_thresh = int(getattr(cfg, "highlight_thresh", 240))
    return SegmentationModel(classes=classes,
                             onnx_path=onnx_path,
                             input_size=input_size,
                             highlight_thresh=highlight_thresh)
