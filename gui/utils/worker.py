"""
后台检测工作线程
避免GUI主线程阻塞
"""

import time
import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from typing import List, Optional


class ImageDetectionWorker(QThread):
    """单张图像检测工作线程"""

    result_ready = pyqtSignal(object, object, float)  # img_vis, boxes, elapsed
    error_signal = pyqtSignal(str)

    def __init__(self, detector, img: np.ndarray, calib=None, show_opts: dict = None):
        super().__init__()
        self.detector = detector
        self.img = img
        self.calib = calib
        self.show_opts = {k: v for k, v in (show_opts or {}).items()
                         if k in ("show_2d", "show_3d", "show_depth")}

    def run(self):
        try:
            t0 = time.time()
            boxes = self.detector.detect_3d(self.img, self.calib)
            elapsed = time.time() - t0
            vis = self.detector.visualize(self.img, boxes, self.calib, **self.show_opts)
            self.result_ready.emit(vis, boxes, elapsed)
        except Exception as e:
            self.error_signal.emit(str(e))


class VideoDetectionWorker(QThread):
    """视频逐帧检测工作线程"""

    frame_ready  = pyqtSignal(object, object, float, int, int)
    # img_vis, boxes, elapsed, frame_idx, total_frames
    finished     = pyqtSignal()
    error_signal = pyqtSignal(str)

    def __init__(self, detector, video_path: str, show_opts: dict = None):
        super().__init__()
        self.detector = detector
        self.video_path = video_path
        self._running = True
        self._paused = False
        self.show_opts = {k: v for k, v in (show_opts or {}).items()
                         if k in ("show_2d", "show_3d", "show_depth")}

    def stop(self):
        self._running = False

    def pause(self):
        self._paused = True

    def resume(self):
        self._paused = False

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.error_signal.emit(f"无法打开视频: {self.video_path}")
            return

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_idx = 0

        try:
            while self._running:
                while self._paused and self._running:
                    time.sleep(0.05)

                ret, frame = cap.read()
                if not ret:
                    break

                t0 = time.time()
                boxes = self.detector.detect_3d(frame)
                elapsed = time.time() - t0
                vis = self.detector.visualize(frame, boxes, **self.show_opts)

                self.frame_ready.emit(vis, boxes, elapsed, frame_idx, total)
                frame_idx += 1

            self.finished.emit()
        except Exception as e:
            self.error_signal.emit(str(e))
        finally:
            cap.release()


class ModelLoadWorker(QThread):
    """模型加载工作线程"""

    model_ready  = pyqtSignal(object)
    error_signal = pyqtSignal(str)

    def __init__(self, weights: str, conf: float, iou: float,
                 device: str, img_size: int):
        super().__init__()
        self.weights = weights
        self.conf = conf
        self.iou = iou
        self.device = device
        self.img_size = img_size

    def run(self):
        try:
            import sys
            import os
            ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))
            if ROOT not in sys.path:
                sys.path.insert(0, ROOT)
            from scripts.detect_3d import Detector3D
            detector = Detector3D(
                weights=self.weights,
                conf_thres=self.conf,
                iou_thres=self.iou,
                device=self.device,
                img_size=self.img_size,
            )
            self.model_ready.emit(detector)
        except Exception as e:
            self.error_signal.emit(str(e))
