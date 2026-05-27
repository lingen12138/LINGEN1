"""
左侧控制面板
模型配置、检测参数、文件加载按钮
"""

import os
import sys
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QPushButton, QLabel, QSlider, QDoubleSpinBox,
    QComboBox, QLineEdit, QFileDialog, QSpinBox,
    QCheckBox, QProgressBar, QFrame
)
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QFont, QIcon


_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DEFAULT_WEIGHTS = os.path.join(_PROJECT_ROOT, "weights", "best.pt")


class ControlPanel(QWidget):
    """左侧控制面板"""

    # 信号
    load_model_requested   = pyqtSignal(str, float, float, str, int)
    open_image_requested   = pyqtSignal(str)
    open_video_requested   = pyqtSignal(str)
    open_camera_requested  = pyqtSignal(int)
    detect_requested       = pyqtSignal()
    stop_requested         = pyqtSignal()
    save_result_requested  = pyqtSignal()
    settings_changed       = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMaximumWidth(280)
        self.setMinimumWidth(240)
        self._build_ui()
        self._apply_style()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(8, 8, 8, 8)

        # 标题
        title = QLabel("控制面板")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Microsoft YaHei", 13, QFont.Bold))
        title.setStyleSheet("color: #e94560; padding: 6px;")
        layout.addWidget(title)

        # === 模型配置 ===
        model_group = QGroupBox("模型配置")
        model_layout = QVBoxLayout(model_group)
        model_layout.setSpacing(6)

        # 权重文件
        wt_row = QHBoxLayout()
        self.weights_edit = QLineEdit(_DEFAULT_WEIGHTS)
        self.weights_edit.setPlaceholderText("权重文件路径...")
        wt_btn = QPushButton("浏览")
        wt_btn.setFixedWidth(50)
        wt_btn.clicked.connect(self._browse_weights)
        wt_row.addWidget(self.weights_edit)
        wt_row.addWidget(wt_btn)
        model_layout.addWidget(QLabel("权重文件:"))
        model_layout.addLayout(wt_row)

        # 设备
        dev_row = QHBoxLayout()
        dev_row.addWidget(QLabel("设备:"))
        self.device_combo = QComboBox()
        self.device_combo.addItems(["自动(CPU/GPU)", "CPU", "GPU 0", "GPU 1"])
        dev_row.addWidget(self.device_combo)
        model_layout.addLayout(dev_row)

        # 图像尺寸
        sz_row = QHBoxLayout()
        sz_row.addWidget(QLabel("推理尺寸:"))
        self.imgsz_combo = QComboBox()
        self.imgsz_combo.addItems(["320", "416", "512", "640", "1280"])
        self.imgsz_combo.setCurrentText("640")
        sz_row.addWidget(self.imgsz_combo)
        model_layout.addLayout(sz_row)

        # 加载模型按钮
        self.load_btn = QPushButton("加载模型")
        self.load_btn.setObjectName("primaryBtn")
        self.load_btn.clicked.connect(self._on_load_model)
        model_layout.addWidget(self.load_btn)

        # 模型状态
        self.model_status = QLabel("模型未加载")
        self.model_status.setAlignment(Qt.AlignCenter)
        self.model_status.setStyleSheet("color: #ff6b6b;")
        model_layout.addWidget(self.model_status)

        layout.addWidget(model_group)

        # === 检测参数 ===
        param_group = QGroupBox("检测参数")
        param_layout = QVBoxLayout(param_group)
        param_layout.setSpacing(4)

        # 置信度阈值
        conf_row = QHBoxLayout()
        conf_row.addWidget(QLabel("置信度:"))
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(1, 99)
        self.conf_slider.setValue(25)
        self.conf_label = QLabel("0.25")
        self.conf_label.setFixedWidth(35)
        self.conf_slider.valueChanged.connect(
            lambda v: self.conf_label.setText(f"{v/100:.2f}"))
        conf_row.addWidget(self.conf_slider)
        conf_row.addWidget(self.conf_label)
        param_layout.addLayout(conf_row)

        # IoU阈值
        iou_row = QHBoxLayout()
        iou_row.addWidget(QLabel("IoU:    "))
        self.iou_slider = QSlider(Qt.Horizontal)
        self.iou_slider.setRange(1, 99)
        self.iou_slider.setValue(45)
        self.iou_label = QLabel("0.45")
        self.iou_label.setFixedWidth(35)
        self.iou_slider.valueChanged.connect(
            lambda v: self.iou_label.setText(f"{v/100:.2f}"))
        iou_row.addWidget(self.iou_slider)
        iou_row.addWidget(self.iou_label)
        param_layout.addLayout(iou_row)

        # 显示选项
        self.show_2d_cb = QCheckBox("显示2D框")
        self.show_2d_cb.setChecked(True)
        self.show_3d_cb = QCheckBox("显示3D框")
        self.show_3d_cb.setChecked(True)
        self.show_bev_cb = QCheckBox("显示BEV视图")
        self.show_bev_cb.setChecked(True)
        self.show_depth_cb = QCheckBox("显示深度信息")
        self.show_depth_cb.setChecked(False)
        param_layout.addWidget(self.show_2d_cb)
        param_layout.addWidget(self.show_3d_cb)
        param_layout.addWidget(self.show_bev_cb)
        param_layout.addWidget(self.show_depth_cb)

        layout.addWidget(param_group)

        # === 输入源 ===
        input_group = QGroupBox("输入源")
        input_layout = QVBoxLayout(input_group)

        self.open_img_btn = QPushButton("打开图片")
        self.open_img_btn.clicked.connect(self._open_image)
        self.open_vid_btn = QPushButton("打开视频")
        self.open_vid_btn.clicked.connect(self._open_video)
        self.open_cam_btn = QPushButton("打开摄像头")
        self.open_cam_btn.clicked.connect(lambda: self.open_camera_requested.emit(0))

        input_layout.addWidget(self.open_img_btn)
        input_layout.addWidget(self.open_vid_btn)
        input_layout.addWidget(self.open_cam_btn)

        layout.addWidget(input_group)

        # === 操作按钮 ===
        action_group = QGroupBox("操作")
        action_layout = QVBoxLayout(action_group)

        self.detect_btn = QPushButton("开始检测")
        self.detect_btn.setObjectName("detectBtn")
        self.detect_btn.setEnabled(False)
        self.detect_btn.clicked.connect(self.detect_requested.emit)

        self.stop_btn = QPushButton("停止")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_requested.emit)

        self.save_btn = QPushButton("保存结果")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.save_result_requested.emit)

        action_layout.addWidget(self.detect_btn)
        action_layout.addWidget(self.stop_btn)
        action_layout.addWidget(self.save_btn)

        layout.addWidget(action_group)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(True)
        layout.addWidget(self.progress_bar)

        layout.addStretch()

    def _apply_style(self):
        self.setStyleSheet("""
            QWidget {
                background-color: #16213e;
                color: #e0e0e0;
                font-family: 'Microsoft YaHei', sans-serif;
                font-size: 12px;
            }
            QGroupBox {
                border: 1px solid #0f3460;
                border-radius: 6px;
                margin-top: 8px;
                padding-top: 8px;
                font-size: 12px;
                font-weight: bold;
                color: #53c8f4;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
            }
            QPushButton {
                background-color: #0f3460;
                color: #e0e0e0;
                border: 1px solid #1a5276;
                border-radius: 4px;
                padding: 5px 8px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #1a5276;
            }
            QPushButton:pressed {
                background-color: #0d2137;
            }
            QPushButton#primaryBtn {
                background-color: #e94560;
                color: white;
                font-weight: bold;
            }
            QPushButton#primaryBtn:hover {
                background-color: #c73652;
            }
            QPushButton#detectBtn {
                background-color: #27ae60;
                color: white;
                font-weight: bold;
                padding: 8px;
                font-size: 13px;
            }
            QPushButton#detectBtn:hover {
                background-color: #229954;
            }
            QPushButton:disabled {
                background-color: #2c2c3e;
                color: #666;
            }
            QLineEdit, QComboBox, QSpinBox {
                background-color: #0f2545;
                border: 1px solid #0f3460;
                border-radius: 3px;
                padding: 3px 6px;
                color: #e0e0e0;
            }
            QSlider::groove:horizontal {
                height: 4px;
                background: #0f3460;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #e94560;
                width: 14px;
                height: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }
            QCheckBox {
                spacing: 6px;
                color: #c0c0c0;
            }
            QCheckBox::indicator {
                width: 14px;
                height: 14px;
                border: 1px solid #0f3460;
                border-radius: 3px;
                background: #0f2545;
            }
            QCheckBox::indicator:checked {
                background: #e94560;
            }
            QProgressBar {
                border: 1px solid #0f3460;
                border-radius: 3px;
                background: #0f2545;
                text-align: center;
                color: white;
            }
            QProgressBar::chunk {
                background: #e94560;
                border-radius: 2px;
            }
        """)

    # ---- 槽函数 ----
    def _browse_weights(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择权重文件", "", "PyTorch模型 (*.pt *.pth);;所有文件 (*)")
        if path:
            self.weights_edit.setText(path)

    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开图片", "",
            "图像文件 (*.png *.jpg *.jpeg *.bmp *.tiff);;所有文件 (*)")
        if path:
            self.open_image_requested.emit(path)

    def _open_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "打开视频", "",
            "视频文件 (*.mp4 *.avi *.mov *.mkv *.wmv);;所有文件 (*)")
        if path:
            self.open_video_requested.emit(path)

    def _on_load_model(self):
        weights = self.weights_edit.text().strip()
        conf = self.conf_slider.value() / 100.0
        iou  = self.iou_slider.value() / 100.0
        dev_map = {
            "自动(CPU/GPU)": "",
            "CPU": "cpu",
            "GPU 0": "0",
            "GPU 1": "1",
        }
        device = dev_map.get(self.device_combo.currentText(), "")
        imgsz = int(self.imgsz_combo.currentText())
        self.load_model_requested.emit(weights, conf, iou, device, imgsz)

    # ---- 状态更新 ----
    def set_model_loaded(self, success: bool, msg: str = ""):
        if success:
            self.model_status.setText("✓ 模型已加载")
            self.model_status.setStyleSheet("color: #27ae60;")
        else:
            self.model_status.setText(f"✗ {msg}")
            self.model_status.setStyleSheet("color: #ff6b6b;")

    def set_detecting(self, detecting: bool):
        self.detect_btn.setEnabled(not detecting)
        self.stop_btn.setEnabled(detecting)
        self.progress_bar.setVisible(detecting)

    def set_progress(self, value: int, maximum: int = 100):
        self.progress_bar.setMaximum(maximum)
        self.progress_bar.setValue(value)

    def set_save_enabled(self, enabled: bool):
        self.save_btn.setEnabled(enabled)

    def get_conf(self) -> float:
        return self.conf_slider.value() / 100.0

    def get_iou(self) -> float:
        return self.iou_slider.value() / 100.0

    def get_show_options(self) -> dict:
        return {
            "show_2d": self.show_2d_cb.isChecked(),
            "show_3d": self.show_3d_cb.isChecked(),
            "show_bev": self.show_bev_cb.isChecked(),
            "show_depth": self.show_depth_cb.isChecked(),
        }
