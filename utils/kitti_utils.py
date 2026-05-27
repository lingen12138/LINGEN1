"""
KITTI数据集工具类
处理标定文件、标签文件、图像加载，以及坐标系变换
"""

import os
import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict


# KITTI类别映射（只保留主要类别）
KITTI_CLASSES = {
    "Car": 0,
    "Pedestrian": 1,
    "Cyclist": 2,
    "Van": 0,           # 合并到Car
    "Truck": 0,         # 合并到Car
    "Person_sitting": 1,# 合并到Pedestrian
    "Tram": -1,         # 忽略
    "Misc": -1,         # 忽略
    "DontCare": -1,     # 忽略
}

KITTI_CLASS_NAMES = ["Car", "Pedestrian", "Cyclist"]

# KITTI各类别平均尺寸 (h, w, l) 单位：米
KITTI_MEAN_DIMS = {
    "Car":        np.array([1.56, 1.63, 3.88]),
    "Pedestrian": np.array([1.73, 0.66, 0.84]),
    "Cyclist":    np.array([1.74, 0.60, 1.76]),
    "Van":        np.array([1.77, 1.90, 5.08]),
    "Truck":      np.array([3.26, 2.61, 10.72]),
}


@dataclass
class KITTICalibration:
    """KITTI标定参数"""
    P0: np.ndarray   # 左彩色相机投影矩阵 (3x4)
    P1: np.ndarray   # 右彩色相机投影矩阵 (3x4)
    P2: np.ndarray   # 左彩色相机(参考) 投影矩阵 (3x4)
    P3: np.ndarray   # 右彩色相机投影矩阵 (3x4)
    R0_rect: np.ndarray      # 矫正旋转矩阵 (3x3)
    Tr_velo_to_cam: np.ndarray  # 激光雷达→相机变换 (3x4)
    Tr_imu_to_velo: Optional[np.ndarray] = None

    @classmethod
    def from_file(cls, calib_path: str) -> "KITTICalibration":
        """从标定文件加载"""
        data = {}
        with open(calib_path, "r") as f:
            for line in f.readlines():
                line = line.rstrip()
                if not line or ":" not in line:
                    continue
                key, val = line.split(":", 1)
                data[key.strip()] = np.array([float(x) for x in val.split()])

        def get_mat(key, shape):
            return data[key].reshape(shape) if key in data else np.eye(shape[0], shape[1])

        P0 = get_mat("P0", (3, 4))
        P1 = get_mat("P1", (3, 4))
        P2 = get_mat("P2", (3, 4))
        P3 = get_mat("P3", (3, 4))
        R0 = get_mat("R0_rect", (3, 3))
        Tr_vc = get_mat("Tr_velo_to_cam", (3, 4))
        Tr_iv = data.get("Tr_imu_to_velo")
        if Tr_iv is not None:
            Tr_iv = Tr_iv.reshape(3, 4)

        return cls(P0=P0, P1=P1, P2=P2, P3=P3,
                   R0_rect=R0, Tr_velo_to_cam=Tr_vc, Tr_imu_to_velo=Tr_iv)

    def project_velo_to_img(self, pts_3d: np.ndarray) -> np.ndarray:
        """将激光雷达点云投影到图像平面
        Args:
            pts_3d: (N, 3) 激光雷达坐标系中的点
        Returns:
            pts_2d: (N, 2) 图像坐标
        """
        N = pts_3d.shape[0]
        pts_4d = np.hstack([pts_3d, np.ones((N, 1))])  # (N, 4)

        # velo → camera rect
        R0_4x4 = np.eye(4)
        R0_4x4[:3, :3] = self.R0_rect
        Tr_4x4 = np.vstack([self.Tr_velo_to_cam, [0, 0, 0, 1]])

        pts_cam = (R0_4x4 @ Tr_4x4 @ pts_4d.T).T  # (N, 4)

        # 只保留相机前方的点
        mask = pts_cam[:, 2] > 0
        pts_cam = pts_cam[mask]

        # 投影到图像
        pts_img = (self.P2 @ pts_cam.T).T  # (N, 3)
        pts_2d = pts_img[:, :2] / pts_img[:, 2:3]
        return pts_2d, mask

    def project_cam_to_img(self, pts_3d_cam: np.ndarray) -> np.ndarray:
        """将相机坐标系中的3D点投影到图像
        Args:
            pts_3d_cam: (N, 3) 相机坐标
        Returns:
            pts_2d: (N, 2) 图像坐标
        """
        N = pts_3d_cam.shape[0]
        pts_4d = np.hstack([pts_3d_cam, np.ones((N, 1))])
        pts_img = (self.P2 @ pts_4d.T).T
        pts_2d = pts_img[:, :2] / (pts_img[:, 2:3] + 1e-8)
        return pts_2d

    def get_intrinsic(self) -> Tuple[float, float, float, float]:
        """返回相机内参 (fx, fy, cx, cy)"""
        fx = self.P2[0, 0]
        fy = self.P2[1, 1]
        cx = self.P2[0, 2]
        cy = self.P2[1, 2]
        return fx, fy, cx, cy


@dataclass
class KITTIObject:
    """单个KITTI标注目标"""
    obj_type: str           # 类别名称
    truncated: float        # 截断程度 [0,1]
    occluded: int           # 遮挡程度 0-3
    alpha: float            # 观察角度 [-pi, pi]
    bbox2d: np.ndarray      # 2D框 [x1, y1, x2, y2]
    dimensions: np.ndarray  # 3D尺寸 [h, w, l]
    location: np.ndarray    # 3D中心 [x, y, z] 相机坐标
    rotation_y: float       # 偏航角 [-pi, pi]
    score: float = 1.0      # 检测置信度（评估时用）

    @property
    def cls_id(self) -> int:
        return KITTI_CLASSES.get(self.obj_type, -1)

    @property
    def is_valid(self) -> bool:
        return self.cls_id >= 0

    def get_difficulty(self) -> int:
        """返回KITTI难度等级 0:Easy 1:Moderate 2:Hard -1:忽略"""
        height = self.bbox2d[3] - self.bbox2d[1]
        if height < 25:
            return -1
        if self.truncated > 0.8 or self.occluded > 2:
            return -1
        if height >= 40 and self.truncated <= 0.15 and self.occluded == 0:
            return 0  # Easy
        if height >= 25 and self.truncated <= 0.30 and self.occluded <= 1:
            return 1  # Moderate
        return 2  # Hard

    def get_3d_corners(self) -> np.ndarray:
        """计算3D框的8个角点（相机坐标系）
        Returns:
            corners: (8, 3)
        """
        h, w, l = self.dimensions
        x, y, z = self.location
        ry = self.rotation_y

        # 局部坐标系中的角点 (以底面中心为原点)
        x_corners = [ l/2,  l/2, -l/2, -l/2,  l/2,  l/2, -l/2, -l/2]
        y_corners = [   0,    0,    0,    0,   -h,   -h,   -h,   -h ]
        z_corners = [ w/2, -w/2, -w/2,  w/2,  w/2, -w/2, -w/2,  w/2]

        corners_local = np.array([x_corners, y_corners, z_corners])  # (3, 8)

        # 绕Y轴旋转 rotation_y
        Ry = np.array([
            [ np.cos(ry), 0, np.sin(ry)],
            [          0, 1,          0],
            [-np.sin(ry), 0, np.cos(ry)],
        ])

        corners_3d = Ry @ corners_local  # (3, 8)
        corners_3d[0] += x
        corners_3d[1] += y
        corners_3d[2] += z

        return corners_3d.T  # (8, 3)


@dataclass
class KITTILabel:
    """KITTI标签文件（一帧的所有目标）"""
    objects: List[KITTIObject] = field(default_factory=list)

    @classmethod
    def from_file(cls, label_path: str) -> "KITTILabel":
        objects = []
        if not os.path.exists(label_path):
            return cls()
        with open(label_path, "r") as f:
            for line in f.readlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 15:
                    continue
                obj = KITTIObject(
                    obj_type=parts[0],
                    truncated=float(parts[1]),
                    occluded=int(parts[2]),
                    alpha=float(parts[3]),
                    bbox2d=np.array([float(x) for x in parts[4:8]]),
                    dimensions=np.array([float(x) for x in parts[8:11]]),  # h,w,l
                    location=np.array([float(x) for x in parts[11:14]]),   # x,y,z
                    rotation_y=float(parts[14]),
                    score=float(parts[15]) if len(parts) > 15 else 1.0,
                )
                objects.append(obj)
        return cls(objects=objects)

    def to_file(self, save_path: str):
        with open(save_path, "w") as f:
            for obj in self.objects:
                b = obj.bbox2d
                d = obj.dimensions
                l = obj.location
                line = (f"{obj.obj_type} {obj.truncated:.2f} {obj.occluded} "
                        f"{obj.alpha:.2f} "
                        f"{b[0]:.2f} {b[1]:.2f} {b[2]:.2f} {b[3]:.2f} "
                        f"{d[0]:.2f} {d[1]:.2f} {d[2]:.2f} "
                        f"{l[0]:.2f} {l[1]:.2f} {l[2]:.2f} "
                        f"{obj.rotation_y:.2f} {obj.score:.4f}\n")
                f.write(line)

    def filter_valid(self) -> "KITTILabel":
        return KITTILabel(objects=[o for o in self.objects if o.is_valid])


def load_kitti_image(image_path: str) -> np.ndarray:
    """加载KITTI图像（BGR格式）"""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"无法加载图像: {image_path}")
    return img


def load_velodyne(bin_path: str) -> np.ndarray:
    """加载激光雷达点云 (N, 4): x, y, z, intensity"""
    pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    return pts


class KITTIDataset:
    """KITTI数据集加载器"""

    def __init__(self, root: str, split: str = "training"):
        self.root = root
        self.split = split
        self.image_dir = os.path.join(root, split, "image_2")
        self.calib_dir = os.path.join(root, split, "calib")
        self.label_dir = os.path.join(root, split, "label_2")
        self.velo_dir = os.path.join(root, split, "velodyne")

        # 收集所有帧ID
        self.frame_ids = self._get_frame_ids()

    def _get_frame_ids(self) -> List[str]:
        if not os.path.exists(self.image_dir):
            return []
        files = sorted(os.listdir(self.image_dir))
        return [os.path.splitext(f)[0] for f in files if f.endswith(".png")]

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, idx: int) -> Dict:
        fid = self.frame_ids[idx]
        img = load_kitti_image(os.path.join(self.image_dir, f"{fid}.png"))
        calib = KITTICalibration.from_file(os.path.join(self.calib_dir, f"{fid}.txt"))

        label = None
        label_path = os.path.join(self.label_dir, f"{fid}.txt")
        if os.path.exists(label_path):
            label = KITTILabel.from_file(label_path)

        return {"frame_id": fid, "image": img, "calib": calib, "label": label}

    def get_calib(self, frame_id: str) -> KITTICalibration:
        return KITTICalibration.from_file(os.path.join(self.calib_dir, f"{frame_id}.txt"))

    def get_label(self, frame_id: str) -> KITTILabel:
        return KITTILabel.from_file(os.path.join(self.label_dir, f"{frame_id}.txt"))
