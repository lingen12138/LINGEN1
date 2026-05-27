"""
3D边界框工具函数
包括：深度估计、3D框反投影、3D IoU计算、NMS
"""

import numpy as np
from typing import List, Tuple, Optional
from scipy.spatial.transform import Rotation


# 各类别平均尺寸 (h, w, l) 单位：米
CLASS_MEAN_DIMS = {
    "Car":        np.array([1.56, 1.63, 3.88]),
    "Pedestrian": np.array([1.73, 0.66, 0.84]),
    "Cyclist":    np.array([1.74, 0.60, 1.76]),
    "Van":        np.array([1.77, 1.90, 5.08]),
    "Truck":      np.array([3.26, 2.61, 10.72]),
    "Misc":       np.array([1.60, 1.60, 3.50]),
}


class Box3D:
    """3D边界框（相机坐标系）"""

    def __init__(self, h: float, w: float, l: float,
                 x: float, y: float, z: float, ry: float,
                 cls_name: str = "", score: float = 1.0):
        self.h = h
        self.w = w
        self.l = l
        self.x = x
        self.y = y
        self.z = z
        self.ry = ry
        self.cls_name = cls_name
        self.score = score
        self.bbox2d: np.ndarray = None  # 原始 2D 检测框 [x1,y1,x2,y2]

    @property
    def location(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])

    @property
    def dimensions(self) -> np.ndarray:
        return np.array([self.h, self.w, self.l])

    def get_corners(self) -> np.ndarray:
        """获取8个角点坐标（相机坐标系）
        Returns: (8, 3)
        """
        h, w, l = self.h, self.w, self.l
        x, y, z = self.x, self.y, self.z
        ry = self.ry

        # 局部坐标（底面中心为原点）
        corners = np.array([
            [ l/2,    0,  w/2],
            [ l/2,    0, -w/2],
            [-l/2,    0, -w/2],
            [-l/2,    0,  w/2],
            [ l/2,   -h,  w/2],
            [ l/2,   -h, -w/2],
            [-l/2,   -h, -w/2],
            [-l/2,   -h,  w/2],
        ])  # (8, 3)

        Ry = np.array([
            [ np.cos(ry), 0, np.sin(ry)],
            [          0, 1,          0],
            [-np.sin(ry), 0, np.cos(ry)],
        ])

        corners = (Ry @ corners.T).T
        corners[:, 0] += x
        corners[:, 1] += y
        corners[:, 2] += z
        return corners

    def get_bev_box(self) -> np.ndarray:
        """获取BEV(鸟瞰)矩形框的4个角点 (x, z) 坐标
        Returns: (4, 2)
        """
        corners = self.get_corners()
        # 取底面4个角点（y=0侧，即index 0-3）
        bev = corners[:4, [0, 2]]  # (4, 2) [x, z]
        return bev

    def to_kitti_str(self) -> str:
        return (f"{self.cls_name} 0.0 0 0.0 "
                f"0.0 0.0 0.0 0.0 "
                f"{self.h:.2f} {self.w:.2f} {self.l:.2f} "
                f"{self.x:.2f} {self.y:.2f} {self.z:.2f} "
                f"{self.ry:.2f} {self.score:.4f}")


def depth_from_2d_box(box2d: np.ndarray, calib_mat: np.ndarray,
                      cls_name: str = "Car") -> float:
    """
    利用类别先验尺寸和焦距估计目标深度
    原理：真实高度 H ≈ (像素高度 * 深度) / 焦距
    => depth = focal_y * H_real / pixel_height

    Args:
        box2d: [x1, y1, x2, y2]
        calib_mat: P2 投影矩阵 (3x4)
        cls_name: 目标类别名
    Returns:
        depth: 估计深度（米）
    """
    mean_dims = CLASS_MEAN_DIMS.get(cls_name, CLASS_MEAN_DIMS["Car"])
    H_real = mean_dims[0]  # 真实高度

    fy = calib_mat[1, 1]   # 焦距 y
    pixel_h = max(box2d[3] - box2d[1], 1.0)

    depth = fy * H_real / pixel_h
    depth = np.clip(depth, 2.0, 80.0)
    return float(depth)


def backproject_2d_to_3d(box2d: np.ndarray, depth: float,
                          calib_mat: np.ndarray,
                          cls_name: str = "Car",
                          img_w: int = 1242) -> Box3D:
    """
    将2D检测框反投影到3D空间。
    - 深度: 由 depth_from_2d_box 给出（类别先验高度 / 像素高度 / fy）
    - 平面位置 (X, Z): 由 2D 框底边中心反投影
    - Y: 由相机高度先验 + 类别高度修正
    - 朝向 ry: 用 MultiBin 启发式估计观察角 alpha，再由 ry = alpha + atan2(x, z) 转换
              （KITTI 朝向约定，避免假设 alpha=0）
    """
    from .orientation import estimate_alpha_heuristic, alpha_to_ry

    mean_dims = CLASS_MEAN_DIMS.get(cls_name, CLASS_MEAN_DIMS["Car"])
    h, w, l = mean_dims

    fx = calib_mat[0, 0]
    fy = calib_mat[1, 1]
    cx = calib_mat[0, 2]
    cy = calib_mat[1, 2]

    # 2D 框底边中心 u, v_bottom（KITTI label 的 y 指底面中心，比中心 v 更稳）
    u = (box2d[0] + box2d[2]) / 2.0
    v_bot = box2d[3]

    # 反投影到相机坐标系
    x_3d = (u - cx) * depth / fx
    # 底边在像平面 -> 反投影得到的就是 3D 框底面中心的 y
    y_3d = (v_bot - cy) * depth / fy

    # alpha 启发式 + KITTI 朝向公式
    alpha = estimate_alpha_heuristic(box2d, cls_name, img_w=img_w)
    ry = alpha_to_ry(alpha, x_3d, depth)

    return Box3D(h=float(h), w=float(w), l=float(l),
                 x=float(x_3d), y=float(y_3d), z=float(depth),
                 ry=float(ry), cls_name=cls_name)


def compute_iou_2d(box1: np.ndarray, box2: np.ndarray) -> float:
    """计算两个2D框的IoU
    Args:
        box1, box2: [x1, y1, x2, y2]
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter + 1e-8

    return float(inter / union)


def polygon_area(corners: np.ndarray) -> float:
    """计算多边形面积（Shoelace公式）
    Args:
        corners: (N, 2)
    """
    n = len(corners)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += corners[i, 0] * corners[j, 1]
        area -= corners[j, 0] * corners[i, 1]
    return abs(area) / 2.0


def _convex_hull_area(pts1: np.ndarray, pts2: np.ndarray) -> float:
    """两个矩形框的相交面积（近似）"""
    try:
        from scipy.spatial import ConvexHull
        # 合并所有点并找交叉点（简化实现）
        all_pts = np.vstack([pts1, pts2])
        hull = ConvexHull(all_pts)
        return hull.volume
    except Exception:
        return 0.0


def compute_iou_bev(box1: Box3D, box2: Box3D) -> float:
    """计算BEV（鸟瞰图）IoU
    使用旋转矩形相交面积
    """
    try:
        import cv2
        # 获取BEV角点
        pts1 = box1.get_bev_box().astype(np.float32)
        pts2 = box2.get_bev_box().astype(np.float32)

        # 使用OpenCV旋转矩形相交
        ret, _ = cv2.rotatedRectangleIntersection(
            cv2.minAreaRect(pts1),
            cv2.minAreaRect(pts2)
        )
        if ret == cv2.INTERSECT_NONE:
            return 0.0

        _, intersect_pts = cv2.rotatedRectangleIntersection(
            cv2.minAreaRect(pts1),
            cv2.minAreaRect(pts2)
        )
        if intersect_pts is None or len(intersect_pts) == 0:
            return 0.0

        inter_area = cv2.contourArea(intersect_pts)
        area1 = box1.l * box1.w
        area2 = box2.l * box2.w
        union_area = area1 + area2 - inter_area + 1e-8
        return float(inter_area / union_area)
    except Exception:
        return _simple_bev_iou(box1, box2)


def _simple_bev_iou(box1: Box3D, box2: Box3D) -> float:
    """简化BEV IoU（不考虑旋转）"""
    def bev_extent(box):
        return (box.x - box.l/2, box.z - box.w/2,
                box.x + box.l/2, box.z + box.w/2)

    b1 = bev_extent(box1)
    b2 = bev_extent(box2)

    ix1 = max(b1[0], b2[0])
    iz1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iz2 = min(b1[3], b2[3])

    inter = max(0, ix2-ix1) * max(0, iz2-iz1)
    union = box1.l*box1.w + box2.l*box2.w - inter + 1e-8
    return float(inter / union)


def compute_iou_3d(box1: Box3D, box2: Box3D) -> float:
    """计算3D IoU
    3D IoU = BEV IoU * 高度重叠比
    """
    bev_iou = compute_iou_bev(box1, box2)
    if bev_iou == 0.0:
        return 0.0

    # 高度方向重叠
    ymax1 = box1.y
    ymin1 = box1.y - box1.h
    ymax2 = box2.y
    ymin2 = box2.y - box2.h

    h_inter = max(0, min(ymax1, ymax2) - max(ymin1, ymin2))
    h_union = max(ymax1, ymax2) - min(ymin1, ymin2) + 1e-8

    iou_3d = bev_iou * (h_inter / h_union)
    return float(iou_3d)


def nms_3d(boxes: List[Box3D], scores: List[float],
           iou_thres: float = 0.5) -> List[int]:
    """3D NMS
    Returns: 保留的索引列表
    """
    if not boxes:
        return []

    order = np.argsort(scores)[::-1]
    keep = []

    while len(order) > 0:
        i = order[0]
        keep.append(i)

        ious = np.array([compute_iou_3d(boxes[i], boxes[j])
                         for j in order[1:]])
        order = order[1:][ious < iou_thres]

    return keep
