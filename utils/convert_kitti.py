"""
KITTI → YOLO格式转换器
将KITTI 3D标注转换为YOLOv5训练所需的2D框格式
"""

import os
import shutil
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import List, Tuple, Optional

from .kitti_utils import (
    KITTICalibration, KITTILabel, KITTIObject,
    KITTI_CLASSES, KITTI_CLASS_NAMES, load_kitti_image
)


class KITTIToYOLOConverter:
    """将KITTI数据集转换为YOLOv5格式"""

    def __init__(self, kitti_root: str, output_root: str,
                 classes: Optional[List[str]] = None,
                 train_ratio: float = 0.8,
                 seed: int = 42):
        self.kitti_root = kitti_root
        self.output_root = output_root
        self.classes = classes or KITTI_CLASS_NAMES
        self.train_ratio = train_ratio
        self.seed = seed

        # 重建类别ID映射（只包含指定类别）
        self.cls_map = {name: idx for idx, name in enumerate(self.classes)}
        # 处理别名
        self.cls_aliases = {
            "Van": "Car",
            "Truck": "Car",
            "Person_sitting": "Pedestrian",
        }

    def _resolve_class(self, obj_type: str) -> Optional[int]:
        """将KITTI类别名映射为输出类别ID"""
        name = self.cls_aliases.get(obj_type, obj_type)
        return self.cls_map.get(name, None)

    def _get_frame_ids(self) -> List[str]:
        img_dir = os.path.join(self.kitti_root, "training", "image_2")
        if not os.path.exists(img_dir):
            raise FileNotFoundError(f"KITTI图像目录不存在: {img_dir}")
        files = sorted(f for f in os.listdir(img_dir) if f.endswith(".png"))
        return [os.path.splitext(f)[0] for f in files]

    def _obj_to_yolo(self, obj: KITTIObject, img_w: int, img_h: int) -> Optional[str]:
        """将单个KITTI目标转为YOLO标注行"""
        cls_id = self._resolve_class(obj.obj_type)
        if cls_id is None:
            return None

        x1, y1, x2, y2 = obj.bbox2d
        # 裁剪到图像边界
        x1 = max(0, min(x1, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        x2 = max(0, min(x2, img_w - 1))
        y2 = max(0, min(y2, img_h - 1))

        if x2 <= x1 or y2 <= y1:
            return None

        # YOLO格式：归一化的中心点+宽高
        cx = (x1 + x2) / 2.0 / img_w
        cy = (y1 + y2) / 2.0 / img_h
        w  = (x2 - x1) / img_w
        h  = (y2 - y1) / img_h

        if w <= 0 or h <= 0:
            return None

        return f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"

    def convert(self, use_3d_proj: bool = False) -> Tuple[int, int]:
        """
        执行转换
        Args:
            use_3d_proj: 是否使用3D框投影（更精确），否则直接用2D标注
        Returns:
            (train_count, val_count)
        """
        frame_ids = self._get_frame_ids()
        print(f"找到 {len(frame_ids)} 帧数据")

        # 打乱并划分
        random.seed(self.seed)
        random.shuffle(frame_ids)
        split = int(len(frame_ids) * self.train_ratio)
        train_ids = frame_ids[:split]
        val_ids   = frame_ids[split:]

        # 创建输出目录
        for subset in ["train", "val"]:
            os.makedirs(os.path.join(self.output_root, "images", subset), exist_ok=True)
            os.makedirs(os.path.join(self.output_root, "labels", subset), exist_ok=True)

        train_count = self._process_split(train_ids, "train", use_3d_proj)
        val_count   = self._process_split(val_ids,   "val",   use_3d_proj)

        self._write_yaml()

        print(f"\n转换完成: 训练集 {train_count} 张, 验证集 {val_count} 张")
        return train_count, val_count

    def _process_split(self, frame_ids: List[str], subset: str,
                       use_3d_proj: bool) -> int:
        img_out_dir   = os.path.join(self.output_root, "images",  subset)
        label_out_dir = os.path.join(self.output_root, "labels",  subset)

        src_img_dir   = os.path.join(self.kitti_root, "training", "image_2")
        src_label_dir = os.path.join(self.kitti_root, "training", "label_2")
        src_calib_dir = os.path.join(self.kitti_root, "training", "calib")

        count = 0
        for fid in tqdm(frame_ids, desc=f"处理 {subset}"):
            src_img = os.path.join(src_img_dir, f"{fid}.png")
            dst_img = os.path.join(img_out_dir, f"{fid}.png")

            if not os.path.exists(src_img):
                continue

            # 读取图像尺寸
            import cv2
            img = cv2.imread(src_img)
            if img is None:
                continue
            img_h, img_w = img.shape[:2]

            # 读取标签
            label_path = os.path.join(src_label_dir, f"{fid}.txt")
            label = KITTILabel.from_file(label_path)

            # 生成YOLO标注
            yolo_lines = []
            if use_3d_proj:
                calib_path = os.path.join(src_calib_dir, f"{fid}.txt")
                if os.path.exists(calib_path):
                    calib = KITTICalibration.from_file(calib_path)
                    for obj in label.objects:
                        line = self._obj_3d_to_yolo(obj, calib, img_w, img_h)
                        if line:
                            yolo_lines.append(line)
                else:
                    use_3d_proj = False  # fallback

            if not use_3d_proj:
                for obj in label.objects:
                    line = self._obj_to_yolo(obj, img_w, img_h)
                    if line:
                        yolo_lines.append(line)

            # 复制图像
            shutil.copy2(src_img, dst_img)

            # 写标签（即使为空也写，以确保图像有对应标签）
            label_out = os.path.join(label_out_dir, f"{fid}.txt")
            with open(label_out, "w") as f:
                f.write("\n".join(yolo_lines))

            count += 1

        return count

    def _obj_3d_to_yolo(self, obj: KITTIObject, calib: KITTICalibration,
                         img_w: int, img_h: int) -> Optional[str]:
        """将3D框投影为2D YOLO格式（用3D角点确定更紧的2D框）"""
        cls_id = self._resolve_class(obj.obj_type)
        if cls_id is None:
            return None

        try:
            corners_3d = obj.get_3d_corners()  # (8, 3)
            corners_2d = calib.project_cam_to_img(corners_3d)  # (8, 2)
        except Exception:
            return self._obj_to_yolo(obj, img_w, img_h)

        x1 = max(0, corners_2d[:, 0].min())
        y1 = max(0, corners_2d[:, 1].min())
        x2 = min(img_w - 1, corners_2d[:, 0].max())
        y2 = min(img_h - 1, corners_2d[:, 1].max())

        if x2 <= x1 or y2 <= y1:
            return None

        cx = (x1 + x2) / 2.0 / img_w
        cy = (y1 + y2) / 2.0 / img_h
        w  = (x2 - x1) / img_w
        h  = (y2 - y1) / img_h

        return f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"

    def _write_yaml(self):
        """写入数据集YAML配置"""
        yaml_path = os.path.join(self.output_root, "kitti.yaml")
        abs_path = os.path.abspath(self.output_root).replace("\\", "/")
        lines = [
            f"path: {abs_path}",
            "train: images/train",
            "val: images/val",
            "",
            f"nc: {len(self.classes)}",
            "",
            "names:",
        ]
        for i, name in enumerate(self.classes):
            lines.append(f"  {i}: {name}")
        with open(yaml_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"数据集配置已写入: {yaml_path}")

    def get_stats(self) -> dict:
        """统计转换后的数据集分布"""
        stats = {cls: {"train": 0, "val": 0} for cls in self.classes}
        for subset in ["train", "val"]:
            label_dir = os.path.join(self.output_root, "labels", subset)
            if not os.path.exists(label_dir):
                continue
            for lf in os.listdir(label_dir):
                with open(os.path.join(label_dir, lf)) as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            cls_id = int(parts[0])
                            if 0 <= cls_id < len(self.classes):
                                stats[self.classes[cls_id]][subset] += 1
        return stats
