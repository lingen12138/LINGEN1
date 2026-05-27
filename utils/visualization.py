"""
可视化工具
绘制2D框、3D框投影、BEV图、深度图等
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple

from .kitti_utils import KITTIObject, KITTICalibration
from .box3d_utils import Box3D


# 颜色定义（BGR）
COLORS = {
    "Car":        (0,   255,   0),    # 绿色
    "Pedestrian": (0,   128, 255),    # 橙色
    "Cyclist":    (255,   0, 128),    # 粉红
    "Van":        (0,   200,  50),
    "Truck":      (50,  200,   0),
    "default":    (200, 200, 200),
}

CLASS_COLORS = [(0, 255, 0), (0, 128, 255), (255, 0, 128)]  # Car, Ped, Cyc


def get_color(cls_name: str) -> Tuple[int, int, int]:
    return COLORS.get(cls_name, COLORS["default"])


def draw_2d_box(img: np.ndarray, box: np.ndarray, label: str = "",
                color: Tuple[int, int, int] = (0, 255, 0),
                thickness: int = 2) -> np.ndarray:
    """在图像上绘制2D边界框
    Args:
        img: BGR图像
        box: [x1, y1, x2, y2]
        label: 标签文字
        color: BGR颜色
        thickness: 线宽
    """
    img = img.copy()
    x1, y1, x2, y2 = [int(v) for v in box]

    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

    if label:
        font_scale = 0.5
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)
        # 背景
        cv2.rectangle(img, (x1, y1 - th - 4), (x1 + tw + 2, y1), color, -1)
        cv2.putText(img, label, (x1 + 1, y1 - 2), font, font_scale,
                    (0, 0, 0), 1, cv2.LINE_AA)

    return img


def draw_3d_box(img: np.ndarray, corners_2d: np.ndarray,
                color: Tuple[int, int, int] = (0, 255, 0),
                thickness: int = 2) -> np.ndarray:
    """在图像上绘制3D框的投影（线框）
    Args:
        img: BGR图像
        corners_2d: (8, 2) 8个角点的图像坐标
        color: BGR颜色
        thickness: 线宽
    """
    img = img.copy()
    corners = corners_2d.astype(int)

    # 3D框连线关系（底面→顶面）
    # 底面：0-1-2-3-0, 顶面：4-5-6-7-4, 竖边：0-4, 1-5, 2-6, 3-7
    face_edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],   # 底面
        [4, 5], [5, 6], [6, 7], [7, 4],   # 顶面
        [0, 4], [1, 5], [2, 6], [3, 7],   # 竖边
    ]

    h, w = img.shape[:2]

    def clamp_pt(pt):
        return (int(np.clip(pt[0], 0, w-1)), int(np.clip(pt[1], 0, h-1)))

    for e in face_edges:
        p1 = clamp_pt(corners[e[0]])
        p2 = clamp_pt(corners[e[1]])
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)

    # 前面（正面）用加粗线高亮
    front_edges = [[0, 1], [1, 5], [5, 4], [4, 0]]
    for e in front_edges:
        p1 = clamp_pt(corners[e[0]])
        p2 = clamp_pt(corners[e[1]])
        cv2.line(img, p1, p2, color, thickness + 1, cv2.LINE_AA)

    return img


def draw_kitti_objects(img: np.ndarray, objects: List[KITTIObject],
                       calib: Optional[KITTICalibration] = None,
                       draw_2d: bool = True,
                       draw_3d: bool = True) -> np.ndarray:
    """在图像上绘制KITTI目标（2D和/或3D框）"""
    img = img.copy()
    for obj in objects:
        if obj.cls_id < 0:
            continue
        color = get_color(obj.obj_type)

        if draw_2d:
            label = f"{obj.obj_type} {obj.score:.2f}"
            img = draw_2d_box(img, obj.bbox2d, label, color)

        if draw_3d and calib is not None:
            try:
                corners_3d = obj.get_3d_corners()  # (8, 3)
                corners_2d = calib.project_cam_to_img(corners_3d)  # (8, 2)
                img = draw_3d_box(img, corners_2d, color)
            except Exception:
                pass

    return img


def draw_box3d_objects(img: np.ndarray, boxes: List[Box3D],
                       calib: KITTICalibration) -> np.ndarray:
    """绘制Box3D对象列表"""
    img = img.copy()
    for box in boxes:
        color = get_color(box.cls_name)
        label = f"{box.cls_name} {box.score:.2f} {box.z:.1f}m"

        # 2D框（从3D框取得）
        corners_3d = box.get_corners()  # (8, 3)
        try:
            corners_2d = calib.project_cam_to_img(corners_3d)
            x1 = max(0, corners_2d[:, 0].min())
            y1 = max(0, corners_2d[:, 1].min())
            x2 = corners_2d[:, 0].max()
            y2 = corners_2d[:, 1].max()
            img = draw_2d_box(img, [x1, y1, x2, y2], label, color)
            img = draw_3d_box(img, corners_2d, color)
        except Exception:
            pass

    return img


def draw_bev(boxes: List[Box3D], img_size: int = 600,
             scale: float = 8.0, x_range: float = 40.0,
             z_range: float = 80.0) -> np.ndarray:
    """
    绘制鸟瞰图（Bird's Eye View）
    Args:
        boxes: 3D框列表
        img_size: 输出图像尺寸
        scale: 像素/米
        x_range: x方向范围（米）
        z_range: z方向范围（米）
    Returns:
        bev_img: BGR图像
    """
    bev_h = int(z_range * scale)
    bev_w = int(x_range * 2 * scale)
    bev = np.zeros((bev_h, bev_w, 3), dtype=np.uint8)
    bev[:] = (30, 30, 30)  # 深灰背景

    # 绘制网格线
    for d in range(0, int(z_range), 10):
        y_px = bev_h - int(d * scale)
        cv2.line(bev, (0, y_px), (bev_w, y_px), (60, 60, 60), 1)
        cv2.putText(bev, f"{d}m", (2, y_px - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)

    # 相机位置
    cam_x = bev_w // 2
    cam_y = bev_h - 5
    cv2.circle(bev, (cam_x, cam_y), 5, (0, 255, 255), -1)

    # 绘制视角扇形
    fov = 60  # 度
    angle1 = 90 - fov // 2
    angle2 = 90 + fov // 2
    r = int(z_range * scale)
    cv2.ellipse(bev, (cam_x, cam_y), (r, r), 0,
                -angle2, -angle1, (40, 40, 60), -1)

    # 绘制每个3D框
    for box in boxes:
        color = get_color(box.cls_name)
        bev_corners = box.get_bev_box()  # (4, 2) [x, z]

        # 转换到BEV图像坐标
        px = (bev_corners[:, 0] * scale + bev_w / 2).astype(int)
        pz = (bev_h - bev_corners[:, 1] * scale).astype(int)

        pts = np.stack([px, pz], axis=1)  # (4, 2)
        pts_valid = ((pts[:, 0] >= 0) & (pts[:, 0] < bev_w) &
                     (pts[:, 1] >= 0) & (pts[:, 1] < bev_h))

        if pts_valid.sum() >= 2:
            cv2.polylines(bev, [pts], True, color, 2)
            # 中心点
            cx = int(box.x * scale + bev_w / 2)
            cz = int(bev_h - box.z * scale)
            if 0 <= cx < bev_w and 0 <= cz < bev_h:
                cv2.circle(bev, (cx, cz), 3, color, -1)

    # 缩放到指定尺寸
    if bev.shape[0] != img_size or bev.shape[1] != img_size:
        bev = cv2.resize(bev, (img_size, img_size))

    return bev


def draw_depth_map(img: np.ndarray, pts_2d: np.ndarray,
                   depths: np.ndarray, max_depth: float = 60.0) -> np.ndarray:
    """在图像上叠加激光雷达深度点"""
    img = img.copy()
    h, w = img.shape[:2]

    # 深度到颜色映射
    for i in range(len(pts_2d)):
        u, v = int(pts_2d[i, 0]), int(pts_2d[i, 1])
        if 0 <= u < w and 0 <= v < h:
            d = depths[i]
            ratio = 1.0 - min(d / max_depth, 1.0)
            # 蓝→绿→红渐变
            r = int(255 * max(0, 2 * ratio - 1))
            g = int(255 * (1 - abs(2 * ratio - 1)))
            b = int(255 * max(0, 1 - 2 * ratio))
            cv2.circle(img, (u, v), 2, (b, g, r), -1)

    return img


def create_result_panel(img_with_boxes: np.ndarray,
                        bev_img: np.ndarray,
                        stats_text: List[str],
                        panel_width: int = 300) -> np.ndarray:
    """创建综合结果面板（图像 + BEV + 统计）"""
    h = img_with_boxes.shape[0]

    # 统计面板
    stats_panel = np.zeros((h, panel_width, 3), dtype=np.uint8)
    stats_panel[:] = (40, 40, 40)

    y = 30
    for text in stats_text:
        cv2.putText(stats_panel, text, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        y += 25

    # BEV缩放到合适高度
    bev_h = h // 2
    bev_resized = cv2.resize(bev_img, (panel_width, bev_h))

    # 拼接
    right = np.vstack([stats_panel[:bev_h], bev_resized])[:h]
    result = np.hstack([img_with_boxes, right])
    return result
