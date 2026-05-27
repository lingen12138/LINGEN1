"""
主窗口
YOLOv5 3D自动驾驶目标检测系统 - PyQt5 GUI
"""

import os
import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QSplitter, QStatusBar, QMenuBar, QAction,
    QFileDialog, QMessageBox, QLabel, QProgressBar,
    QDockWidget, QToolBar
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSlot
from PyQt5.QtGui import QFont, QIcon, QPalette, QColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gui.widgets.image_viewer import ImageViewer, BEVViewer
from gui.widgets.control_panel import ControlPanel
from gui.widgets.stats_panel import StatsPanel
from gui.dialogs.settings_dialog import SettingsDialog
from gui.utils.worker import ImageDetectionWorker, VideoDetectionWorker, ModelLoadWorker
from utils.visualization import draw_bev


class MainWindow(QMainWindow):
    """主窗口"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLOv5 3D自动驾驶目标检测系统")
        self.setMinimumSize(1280, 720)
        self.resize(1440, 860)

        # 状态
        self.detector = None
        self.current_img = None
        self.current_calib = None
        self.current_result_img = None
        self.current_boxes = []
        self.video_worker = None
        self.cam_timer = None
        self.cam_cap = None
        self.settings = {}
        self.is_video_mode = False

        self._build_ui()
        self._build_menu()
        self._build_statusbar()
        self._connect_signals()
        self._apply_dark_theme()

    # ============================================================
    # UI构建
    # ============================================================
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setSpacing(4)
        main_layout.setContentsMargins(4, 4, 4, 4)

        # 左：控制面板
        self.ctrl_panel = ControlPanel()
        main_layout.addWidget(self.ctrl_panel)

        # 中：图像显示区（主视图 + BEV）
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setSpacing(4)
        center_layout.setContentsMargins(0, 0, 0, 0)

        self.image_viewer = ImageViewer()
        center_layout.addWidget(self.image_viewer, stretch=4)

        self.bev_viewer = BEVViewer()
        self.bev_viewer.setVisible(True)
        center_layout.addWidget(self.bev_viewer, stretch=1)

        main_layout.addWidget(center, stretch=1)

        # 右：统计面板
        self.stats_panel = StatsPanel()
        main_layout.addWidget(self.stats_panel)

    def _build_menu(self):
        menubar = self.menuBar()

        # 文件菜单
        file_menu = menubar.addMenu("文件(&F)")

        act_open_img = QAction("打开图片(&I)", self)
        act_open_img.setShortcut("Ctrl+O")
        act_open_img.triggered.connect(self._open_image)
        file_menu.addAction(act_open_img)

        act_open_vid = QAction("打开视频(&V)", self)
        act_open_vid.setShortcut("Ctrl+Shift+O")
        act_open_vid.triggered.connect(self._open_video)
        file_menu.addAction(act_open_vid)

        file_menu.addSeparator()

        act_save = QAction("保存结果(&S)", self)
        act_save.setShortcut("Ctrl+S")
        act_save.triggered.connect(self._save_result)
        file_menu.addAction(act_save)

        file_menu.addSeparator()

        act_exit = QAction("退出(&Q)", self)
        act_exit.setShortcut("Ctrl+Q")
        act_exit.triggered.connect(self.close)
        file_menu.addAction(act_exit)

        # 模型菜单
        model_menu = menubar.addMenu("模型(&M)")

        act_load = QAction("加载权重(&L)", self)
        act_load.setShortcut("Ctrl+L")
        act_load.triggered.connect(self._load_model_from_menu)
        model_menu.addAction(act_load)

        # 视图菜单
        view_menu = menubar.addMenu("视图(&V)")

        self.act_show_bev = QAction("显示BEV视图", self, checkable=True)
        self.act_show_bev.setChecked(True)
        self.act_show_bev.triggered.connect(
            lambda c: self.bev_viewer.setVisible(c))
        view_menu.addAction(self.act_show_bev)

        # 设置菜单
        set_menu = menubar.addMenu("设置(&S)")
        act_settings = QAction("系统设置(&P)", self)
        act_settings.triggered.connect(self._open_settings)
        set_menu.addAction(act_settings)

        # 帮助菜单
        help_menu = menubar.addMenu("帮助(&H)")
        act_about = QAction("关于(&A)", self)
        act_about.triggered.connect(self._show_about)
        help_menu.addAction(act_about)

    def _build_statusbar(self):
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)
        self.status_label = QLabel("就绪")
        self.statusbar.addWidget(self.status_label)

        self.status_model = QLabel("模型: 未加载")
        self.statusbar.addPermanentWidget(self.status_model)

        self.status_fps = QLabel("FPS: --")
        self.statusbar.addPermanentWidget(self.status_fps)

    def _apply_dark_theme(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #0d1117;
            }
            QMenuBar {
                background-color: #161b22;
                color: #c9d1d9;
                border-bottom: 1px solid #30363d;
            }
            QMenuBar::item:selected {
                background-color: #21262d;
            }
            QMenu {
                background-color: #161b22;
                color: #c9d1d9;
                border: 1px solid #30363d;
            }
            QMenu::item:selected {
                background-color: #21262d;
            }
            QStatusBar {
                background-color: #161b22;
                color: #8b949e;
                border-top: 1px solid #30363d;
            }
            QSplitter::handle {
                background-color: #30363d;
            }
        """)

    # ============================================================
    # 信号连接
    # ============================================================
    def _connect_signals(self):
        cp = self.ctrl_panel
        cp.load_model_requested.connect(self._load_model)
        cp.open_image_requested.connect(self._on_open_image)
        cp.open_video_requested.connect(self._on_open_video)
        cp.open_camera_requested.connect(self._on_open_camera)
        cp.detect_requested.connect(self._detect)
        cp.stop_requested.connect(self._stop)
        cp.save_result_requested.connect(self._save_result)

    # ============================================================
    # 模型加载
    # ============================================================
    @pyqtSlot(str, float, float, str, int)
    def _load_model(self, weights: str, conf: float, iou: float,
                    device: str, imgsz: int):
        self._set_status(f"正在加载模型: {weights}...")
        self.ctrl_panel.load_btn.setEnabled(False)

        self.load_worker = ModelLoadWorker(weights, conf, iou, device, imgsz)
        self.load_worker.model_ready.connect(self._on_model_loaded)
        self.load_worker.error_signal.connect(self._on_model_error)
        self.load_worker.start()

    def _load_model_from_menu(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择权重文件", "", "PyTorch模型 (*.pt *.pth)")
        if path:
            self.ctrl_panel.weights_edit.setText(path)
            self.ctrl_panel._on_load_model()

    @pyqtSlot(object)
    def _on_model_loaded(self, detector):
        self.detector = detector
        self.ctrl_panel.set_model_loaded(True)
        self.ctrl_panel.load_btn.setEnabled(True)
        model_name = os.path.basename(self.ctrl_panel.weights_edit.text())
        self.status_model.setText(f"模型: {model_name}")
        self._set_status("模型加载成功，可以开始检测")
        self.stats_panel.add_log(f"模型加载成功: {model_name}")
        # 只有图像也已加载才启用检测按钮
        self.ctrl_panel.detect_btn.setEnabled(self.current_img is not None)

    @pyqtSlot(str)
    def _on_model_error(self, err: str):
        self.ctrl_panel.set_model_loaded(False, err[:40])
        self.ctrl_panel.load_btn.setEnabled(True)
        self._set_status(f"模型加载失败: {err}")
        QMessageBox.critical(self, "模型加载失败", err)

    # ============================================================
    # 文件打开
    # ============================================================
    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开图片", "",
            "图像文件 (*.png *.jpg *.jpeg *.bmp);;所有文件 (*)")
        if path:
            self._on_open_image(path)

    def _open_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开视频", "",
            "视频文件 (*.mp4 *.avi *.mov *.mkv);;所有文件 (*)")
        if path:
            self._on_open_video(path)

    @pyqtSlot(str)
    def _on_open_image(self, path: str):
        self._stop()
        img = cv2.imread(path)
        if img is None:
            QMessageBox.warning(self, "警告", f"无法读取图像: {path}")
            return
        self.current_img = img
        self.is_video_mode = False
        self.image_viewer.set_image(img)
        self.bev_viewer.clear()
        self.stats_panel.clear()
        self._set_status(f"已打开: {os.path.basename(path)}")
        self.stats_panel.add_log(f"打开图像: {os.path.basename(path)}")

        if self.detector is not None:
            self.ctrl_panel.detect_btn.setEnabled(True)

        # 尝试加载同目录标定文件
        self._try_load_calib(path)

    def _try_load_calib(self, img_path: str):
        """尝试在同目录或上级calib目录中找标定文件"""
        fid = os.path.splitext(os.path.basename(img_path))[0]
        candidates = [
            os.path.join(os.path.dirname(img_path), f"{fid}.txt"),
            os.path.join(os.path.dirname(img_path), "..", "calib", f"{fid}.txt"),
            os.path.join(os.path.dirname(img_path), "..", "..", "calib", f"{fid}.txt"),
        ]
        for cpath in candidates:
            if os.path.exists(cpath):
                try:
                    from utils.kitti_utils import KITTICalibration
                    self.current_calib = KITTICalibration.from_file(cpath)
                    self._set_status(f"已加载标定: {os.path.basename(cpath)}")
                    return
                except Exception:
                    pass
        self.current_calib = None

    @pyqtSlot(str)
    def _on_open_video(self, path: str):
        self._stop()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            QMessageBox.warning(self, "警告", f"无法打开视频: {path}")
            return
        ret, frame = cap.read()
        cap.release()
        if not ret:
            QMessageBox.warning(self, "警告", "视频为空或损坏")
            return

        self.current_video_path = path
        self.current_img = frame
        self.is_video_mode = True
        self.image_viewer.set_image(frame)
        self._set_status(f"已打开视频: {os.path.basename(path)}")
        self.stats_panel.add_log(f"打开视频: {os.path.basename(path)}")

        if self.detector is not None:
            self.ctrl_panel.detect_btn.setEnabled(True)

    @pyqtSlot(int)
    def _on_open_camera(self, cam_id: int):
        self._stop()
        cap = cv2.VideoCapture(cam_id)
        if not cap.isOpened():
            QMessageBox.warning(self, "警告", f"无法打开摄像头 {cam_id}")
            return
        self.cam_cap = cap
        self.is_video_mode = True
        self._set_status(f"已打开摄像头 {cam_id}")
        self.stats_panel.add_log(f"打开摄像头 {cam_id}")
        self._start_camera_detection()

    # ============================================================
    # 检测逻辑
    # ============================================================
    @pyqtSlot()
    def _detect(self):
        if self.detector is None:
            QMessageBox.warning(self, "警告", "请先加载模型")
            return
        if self.current_img is None:
            QMessageBox.warning(self, "警告", "请先打开图像或视频")
            return

        if self.is_video_mode and hasattr(self, "current_video_path"):
            self._start_video_detection()
        elif self.is_video_mode and self.cam_cap is not None:
            self._start_camera_detection()
        else:
            self._start_image_detection()

    def _start_image_detection(self):
        self.ctrl_panel.set_detecting(True)
        self._set_status("检测中...")
        show_opts = self.ctrl_panel.get_show_options()
        self.img_worker = ImageDetectionWorker(
            self.detector, self.current_img, self.current_calib, show_opts)
        self.img_worker.result_ready.connect(self._on_image_result)
        self.img_worker.error_signal.connect(self._on_detect_error)
        self.img_worker.finished.connect(
            lambda: self.ctrl_panel.set_detecting(False))
        self.img_worker.start()

    @pyqtSlot(object, object, float)
    def _on_image_result(self, vis_img, boxes, elapsed):
        self.current_result_img = vis_img
        self.current_boxes = boxes
        self.image_viewer.set_image(vis_img)
        self.stats_panel.update_stats(boxes, elapsed)
        self.ctrl_panel.set_save_enabled(True)
        self.status_fps.setText(f"FPS: {1/max(elapsed,1e-8):.1f}")
        self._set_status(f"检测完成: {len(boxes)}个目标, {elapsed*1000:.0f}ms")

        # BEV
        if boxes and self.ctrl_panel.show_bev_cb.isChecked():
            bev = draw_bev(boxes, img_size=280)
            self.bev_viewer.set_image(bev)

    def _start_video_detection(self):
        self.ctrl_panel.set_detecting(True)
        self._set_status("视频检测中...")
        show_opts = self.ctrl_panel.get_show_options()
        self.video_worker = VideoDetectionWorker(
            self.detector, self.current_video_path, show_opts)
        self.video_worker.frame_ready.connect(self._on_video_frame)
        self.video_worker.finished.connect(self._on_video_finished)
        self.video_worker.error_signal.connect(self._on_detect_error)
        self.video_worker.start()

    @pyqtSlot(object, object, float, int, int)
    def _on_video_frame(self, vis_img, boxes, elapsed, frame_idx, total):
        self.current_result_img = vis_img
        self.current_boxes = boxes
        self.image_viewer.set_image(vis_img)
        self.stats_panel.update_stats(boxes, elapsed, frame_idx, total)
        self.ctrl_panel.set_progress(frame_idx + 1, total)
        self.status_fps.setText(f"FPS: {1/max(elapsed,1e-8):.1f}")

        if boxes and self.ctrl_panel.show_bev_cb.isChecked() and frame_idx % 3 == 0:
            bev = draw_bev(boxes, img_size=280)
            self.bev_viewer.set_image(bev)

    @pyqtSlot()
    def _on_video_finished(self):
        self.ctrl_panel.set_detecting(False)
        self.ctrl_panel.set_save_enabled(True)
        self._set_status("视频检测完成")
        self.stats_panel.add_log("视频检测完成")

    def _start_camera_detection(self):
        if self.cam_timer is not None:
            self.cam_timer.stop()
        self.cam_timer = QTimer()
        self.cam_timer.timeout.connect(self._process_camera_frame)
        self.cam_timer.start(33)  # ~30fps
        self.ctrl_panel.set_detecting(True)

    def _process_camera_frame(self):
        if self.cam_cap is None or not self.cam_cap.isOpened():
            return
        ret, frame = self.cam_cap.read()
        if not ret:
            return

        import time
        t0 = time.time()
        if self.detector:
            boxes = self.detector.detect_3d(frame)
            vis = self.detector.visualize(frame, boxes)
        else:
            boxes = []
            vis = frame
        elapsed = time.time() - t0

        self.current_result_img = vis
        self.current_boxes = boxes
        self.image_viewer.set_image(vis)
        self.stats_panel.update_stats(boxes, elapsed)
        self.status_fps.setText(f"FPS: {1/max(elapsed,1e-8):.1f}")

    @pyqtSlot(str)
    def _on_detect_error(self, err: str):
        self.ctrl_panel.set_detecting(False)
        self._set_status(f"检测错误: {err}")
        QMessageBox.critical(self, "检测错误", err)

    # ============================================================
    # 停止
    # ============================================================
    @pyqtSlot()
    def _stop(self):
        if self.video_worker and self.video_worker.isRunning():
            self.video_worker.stop()
            self.video_worker.wait(2000)
        if self.cam_timer:
            self.cam_timer.stop()
            self.cam_timer = None
        if self.cam_cap:
            self.cam_cap.release()
            self.cam_cap = None
        self.ctrl_panel.set_detecting(False)
        self._set_status("已停止")

    # ============================================================
    # 保存结果
    # ============================================================
    @pyqtSlot()
    def _save_result(self):
        if self.current_result_img is None:
            QMessageBox.warning(self, "警告", "没有可保存的结果")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "保存结果", "result.jpg",
            "JPEG图像 (*.jpg);;PNG图像 (*.png);;所有文件 (*)")
        if path:
            cv2.imwrite(path, self.current_result_img)
            self._set_status(f"已保存: {path}")
            self.stats_panel.add_log(f"结果已保存: {os.path.basename(path)}")

    # ============================================================
    # 设置
    # ============================================================
    def _open_settings(self):
        dlg = SettingsDialog(self, self.settings)
        if dlg.exec_():
            self.settings = dlg.get_settings()
            self.stats_panel.add_log("设置已更新")

    # ============================================================
    # 关于
    # ============================================================
    def _show_about(self):
        QMessageBox.about(self, "关于",
            "<h2>YOLOv5 3D自动驾驶目标检测系统</h2>"
            "<p>基于YOLOv5的KITTI数据集3D目标检测毕业设计</p>"
            "<hr>"
            "<p><b>功能特性：</b></p>"
            "<ul>"
            "<li>支持KITTI数据集格式转换</li>"
            "<li>YOLOv5模型训练与推理</li>"
            "<li>3D边界框估计（单目）</li>"
            "<li>BEV鸟瞰图可视化</li>"
            "<li>图片/视频/摄像头实时检测</li>"
            "</ul>"
            "<p><b>技术栈：</b> PyTorch · YOLOv5 · KITTI · PyQt5 · OpenCV</p>")

    # ============================================================
    # 工具方法
    # ============================================================
    def _set_status(self, msg: str):
        self.status_label.setText(msg)

    def closeEvent(self, event):
        self._stop()
        super().closeEvent(event)
