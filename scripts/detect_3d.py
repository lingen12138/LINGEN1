"""
3D目标检测推理脚本
在YOLOv5 2D检测结果基础上，利用标定矩阵恢复3D信息
用法：python scripts/detect_3d.py --source data/kitti/testing/image_2 --weights weights/best.pt
"""

import os
import sys
import argparse
import time
import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.kitti_utils import (
    KITTICalibration, KITTI_CLASS_NAMES, load_kitti_image
)
from utils.box3d_utils import (
    Box3D, depth_from_2d_box, backproject_2d_to_3d, nms_3d, CLASS_MEAN_DIMS
)
from utils.visualization import (
    draw_2d_box, draw_3d_box, draw_bev, draw_box3d_objects,
    get_color, CLASS_COLORS
)


class Detector3D:
    """YOLOv5 + 3D估计检测器"""

    def __init__(self, weights: str, conf_thres: float = 0.25,
                 iou_thres: float = 0.45, device: str = "",
                 img_size: int = 640, class_names: List[str] = None):
        self.weights = weights
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.device = device
        self.img_size = img_size
        self.class_names = class_names or KITTI_CLASS_NAMES
        self.model = None
        self._load_model()

    def _load_model(self):
        """加载YOLOv5模型"""
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.weights)
            self.backend = "ultralytics"
            print(f"[OK] 使用 ultralytics 加载模型: {self.weights}")
        except Exception as e:
            print(f"[警告] ultralytics加载失败: {e}")
            try:
                import torch
                self.model = torch.hub.load(
                    "ultralytics/yolov5", "custom",
                    path=self.weights, trust_repo=True
                )
                self.model.conf = self.conf_thres
                self.model.iou  = self.iou_thres
                self.backend = "torch_hub"
                print(f"[OK] 使用 torch.hub 加载模型: {self.weights}")
            except Exception as e2:
                print(f"[错误] 模型加载失败: {e2}")
                self.model = None
                self.backend = None

    def detect_2d(self, img: np.ndarray) -> List[dict]:
        """运行2D检测
        Returns:
            list of {box: [x1,y1,x2,y2], conf: float, cls: int, cls_name: str}
        """
        if self.model is None:
            return []

        results_list = []

        if self.backend == "ultralytics":
            results = self.model.predict(
                img,
                conf=self.conf_thres,
                iou=self.iou_thres,
                imgsz=self.img_size,
                verbose=False,
            )
            for r in results:
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    xyxy = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    cls  = int(box.cls[0])
                    cls_name = (self.class_names[cls]
                                if cls < len(self.class_names) else "Unknown")
                    results_list.append({
                        "box": xyxy, "conf": conf,
                        "cls": cls, "cls_name": cls_name
                    })

        elif self.backend == "torch_hub":
            df = self.model(img).pandas().xyxy[0]
            for _, row in df.iterrows():
                cls = int(row["class"])
                cls_name = (self.class_names[cls]
                            if cls < len(self.class_names) else str(row["name"]))
                results_list.append({
                    "box": np.array([row.xmin, row.ymin, row.xmax, row.ymax]),
                    "conf": float(row.confidence),
                    "cls": cls,
                    "cls_name": cls_name,
                })

        return results_list

    def detect_3d(self, img: np.ndarray,
                  calib: Optional[KITTICalibration] = None) -> List[Box3D]:
        """完整3D检测流程"""
        detections_2d = self.detect_2d(img)
        if not detections_2d:
            return []

        boxes_3d = []
        scores = []

        for det in detections_2d:
            box2d = det["box"]
            cls_name = det["cls_name"]
            conf = det["conf"]

            if calib is not None:
                depth = depth_from_2d_box(box2d, calib.P2, cls_name)
            else:
                # 无标定时用默认焦距估计
                fake_P2 = np.array([
                    [721.5, 0, 609.6, 0],
                    [0, 721.5, 172.9, 0],
                    [0, 0, 1, 0],
                ], dtype=float)
                depth = depth_from_2d_box(box2d, fake_P2, cls_name)

            P2 = calib.P2 if calib else fake_P2
            box3d = backproject_2d_to_3d(box2d, depth, P2, cls_name)
            box3d.score = conf
            box3d.bbox2d = box2d  # 保存原始 2D 框供评估使用
            boxes_3d.append(box3d)
            scores.append(conf)

        # 3D NMS去重
        keep = nms_3d(boxes_3d, scores, iou_thres=0.5)
        return [boxes_3d[i] for i in keep]

    def visualize(self, img: np.ndarray, boxes: List[Box3D],
                  calib: Optional[KITTICalibration] = None,
                  show_2d: bool = True, show_3d: bool = True,
                  show_depth: bool = False) -> np.ndarray:
        """可视化检测结果"""
        vis = img.copy()
        h_img, w_img = vis.shape[:2]

        fake_P2 = np.array([
            [721.5, 0, 609.6, 0],
            [0, 721.5, 172.9, 0],
            [0, 0, 1, 0],
        ], dtype=float)

        if calib is None:
            proj_calib = KITTICalibration(
                P0=fake_P2, P1=fake_P2, P2=fake_P2, P3=fake_P2,
                R0_rect=np.eye(3),
                Tr_velo_to_cam=np.zeros((3, 4))
            )
        else:
            proj_calib = calib

        for box in boxes:
            color = get_color(box.cls_name)
            label = f"{box.cls_name} {box.score:.2f}"
            if show_depth:
                label += f" {box.z:.1f}m"
            try:
                corners_3d = box.get_corners()
                corners_2d = proj_calib.project_cam_to_img(corners_3d)
                if show_2d:
                    x1 = max(0, int(corners_2d[:, 0].min()))
                    y1 = max(0, int(corners_2d[:, 1].min()))
                    x2 = min(w_img - 1, int(corners_2d[:, 0].max()))
                    y2 = min(h_img - 1, int(corners_2d[:, 1].max()))
                    vis = draw_2d_box(vis, [x1, y1, x2, y2], label, color)
                if show_3d:
                    vis = draw_3d_box(vis, corners_2d, color)
            except Exception:
                pass

        # 统计信息
        cls_count = {}
        for box in boxes:
            cls_count[box.cls_name] = cls_count.get(box.cls_name, 0) + 1

        y = 25
        for cls_name, cnt in cls_count.items():
            color = get_color(cls_name)
            cv2.putText(vis, f"{cls_name}: {cnt}",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            y += 25

        return vis


def detect_image(detector: Detector3D, img_path: str,
                 calib_path: Optional[str],
                 save_dir: str) -> dict:
    """对单张图像进行3D检测"""
    img = load_kitti_image(img_path)

    calib = None
    if calib_path and os.path.exists(calib_path):
        calib = KITTICalibration.from_file(calib_path)

    t0 = time.time()
    boxes = detector.detect_3d(img, calib)
    t1 = time.time()

    # 可视化
    vis = detector.visualize(img, boxes, calib)

    # 保存结果
    os.makedirs(save_dir, exist_ok=True)
    fname = os.path.basename(img_path)
    save_path = os.path.join(save_dir, fname)
    cv2.imwrite(save_path, vis)

    # BEV图
    if boxes:
        bev = draw_bev(boxes)
        bev_path = os.path.join(save_dir, f"bev_{fname}")
        cv2.imwrite(bev_path, bev)

    return {
        "image": img_path,
        "num_objects": len(boxes),
        "boxes": boxes,
        "time": t1 - t0,
        "save_path": save_path,
    }


def detect_video(detector: Detector3D, video_path: str,
                 save_dir: str, show: bool = False):
    """对视频进行3D检测"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir,
                            os.path.splitext(os.path.basename(video_path))[0] + "_3d.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    frame_idx = 0
    print(f"处理视频: {video_path} ({total}帧)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.time()
        boxes = detector.detect_3d(frame)
        vis = detector.visualize(frame, boxes)
        t1 = time.time()

        # FPS显示
        fps_text = f"FPS: {1/(t1-t0+1e-8):.1f}"
        cv2.putText(vis, fps_text, (w - 120, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        writer.write(vis)
        frame_idx += 1

        if frame_idx % 50 == 0:
            print(f"  进度: {frame_idx}/{total} ({100*frame_idx/max(total,1):.1f}%)")

        if show:
            cv2.imshow("3D Detection", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    writer.release()
    if show:
        cv2.destroyAllWindows()

    print(f"视频保存至: {out_path}")
    return out_path


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv5 3D目标检测推理")
    parser.add_argument("--source",  type=str, required=True,
                        help="输入: 图像路径/目录/视频文件")
    parser.add_argument("--weights", type=str, default="weights/best.pt",
                        help="模型权重路径")
    parser.add_argument("--calib",   type=str, default=None,
                        help="标定目录（KITTI格式）")
    parser.add_argument("--conf",    type=float, default=0.25)
    parser.add_argument("--iou",     type=float, default=0.45)
    parser.add_argument("--imgsz",   type=int, default=640)
    parser.add_argument("--device",  type=str, default="")
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name",    type=str, default="exp")
    parser.add_argument("--show",    action="store_true",
                        help="实时显示检测结果")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  YOLOv5 3D目标检测")
    print("=" * 60)

    if not os.path.exists(args.weights):
        print(f"[错误] 权重文件不存在: {args.weights}")
        print("请先训练: python scripts/train.py")
        sys.exit(1)

    detector = Detector3D(
        weights=args.weights,
        conf_thres=args.conf,
        iou_thres=args.iou,
        device=args.device,
        img_size=args.imgsz,
    )

    save_dir = os.path.join(args.project, args.name)
    source = args.source

    # 判断输入类型
    vid_exts = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
    img_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}

    if os.path.isfile(source):
        ext = os.path.splitext(source)[1].lower()
        if ext in vid_exts:
            # 视频
            detect_video(detector, source, save_dir, show=args.show)
        elif ext in img_exts:
            # 单张图像
            calib_path = None
            if args.calib:
                fid = os.path.splitext(os.path.basename(source))[0]
                calib_path = os.path.join(args.calib, f"{fid}.txt")
            res = detect_image(detector, source, calib_path, save_dir)
            print(f"检测到 {res['num_objects']} 个目标, 耗时 {res['time']*1000:.1f}ms")
            print(f"结果保存: {res['save_path']}")
    elif os.path.isdir(source):
        # 图像目录
        imgs = sorted([
            os.path.join(source, f) for f in os.listdir(source)
            if os.path.splitext(f)[1].lower() in img_exts
        ])
        print(f"找到 {len(imgs)} 张图像")
        total_time = 0
        for img_path in imgs:
            calib_path = None
            if args.calib:
                fid = os.path.splitext(os.path.basename(img_path))[0]
                calib_path = os.path.join(args.calib, f"{fid}.txt")
            res = detect_image(detector, img_path, calib_path, save_dir)
            total_time += res["time"]
            print(f"  {os.path.basename(img_path)}: "
                  f"{res['num_objects']}个目标, {res['time']*1000:.1f}ms")

        avg_fps = len(imgs) / (total_time + 1e-8)
        print(f"\n平均FPS: {avg_fps:.1f}")
        print(f"结果保存在: {save_dir}")
    else:
        print(f"[错误] 无效的输入: {source}")
        sys.exit(1)


if __name__ == "__main__":
    main()
