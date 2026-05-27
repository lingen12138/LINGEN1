"""
系统设置对话框
"""

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QTabWidget,
    QWidget, QLabel, QLineEdit, QSpinBox, QDoubleSpinBox,
    QCheckBox, QComboBox, QGroupBox, QDialogButtonBox,
    QFileDialog, QPushButton, QFormLayout
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont


class SettingsDialog(QDialog):
    """系统设置对话框"""

    def __init__(self, parent=None, current_settings: dict = None):
        super().__init__(parent)
        self.setWindowTitle("系统设置")
        self.setMinimumSize(480, 400)
        self.settings = current_settings or {}
        self._build_ui()
        self._apply_style()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # 标签页
        tabs = QTabWidget()

        # 推理设置
        infer_tab = QWidget()
        self._build_infer_tab(infer_tab)
        tabs.addTab(infer_tab, "推理设置")

        # 显示设置
        display_tab = QWidget()
        self._build_display_tab(display_tab)
        tabs.addTab(display_tab, "显示设置")

        # 3D设置
        d3_tab = QWidget()
        self._build_3d_tab(d3_tab)
        tabs.addTab(d3_tab, "3D设置")

        layout.addWidget(tabs)

        # 按钮
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _build_infer_tab(self, tab: QWidget):
        layout = QFormLayout(tab)
        layout.setSpacing(12)

        self.max_det_spin = QSpinBox()
        self.max_det_spin.setRange(1, 300)
        self.max_det_spin.setValue(self.settings.get("max_det", 50))
        layout.addRow("最大检测数量:", self.max_det_spin)

        self.half_cb = QCheckBox("使用FP16半精度（需要GPU）")
        self.half_cb.setChecked(self.settings.get("half", False))
        layout.addRow("", self.half_cb)

        self.aug_cb = QCheckBox("测试时数据增强(TTA)")
        self.aug_cb.setChecked(self.settings.get("augment", False))
        layout.addRow("", self.aug_cb)

    def _build_display_tab(self, tab: QWidget):
        layout = QFormLayout(tab)
        layout.setSpacing(12)

        self.line_thick_spin = QSpinBox()
        self.line_thick_spin.setRange(1, 5)
        self.line_thick_spin.setValue(self.settings.get("line_thickness", 2))
        layout.addRow("框线粗细:", self.line_thick_spin)

        self.font_scale_spin = QDoubleSpinBox()
        self.font_scale_spin.setRange(0.3, 2.0)
        self.font_scale_spin.setSingleStep(0.1)
        self.font_scale_spin.setValue(self.settings.get("font_scale", 0.5))
        layout.addRow("字体大小:", self.font_scale_spin)

        self.bev_size_spin = QSpinBox()
        self.bev_size_spin.setRange(200, 600)
        self.bev_size_spin.setSingleStep(50)
        self.bev_size_spin.setValue(self.settings.get("bev_size", 300))
        layout.addRow("BEV图尺寸:", self.bev_size_spin)

    def _build_3d_tab(self, tab: QWidget):
        layout = QFormLayout(tab)
        layout.setSpacing(12)

        self.max_depth_spin = QDoubleSpinBox()
        self.max_depth_spin.setRange(10.0, 200.0)
        self.max_depth_spin.setValue(self.settings.get("max_depth", 80.0))
        self.max_depth_spin.setSuffix(" m")
        layout.addRow("最大检测深度:", self.max_depth_spin)

        self.min_depth_spin = QDoubleSpinBox()
        self.min_depth_spin.setRange(0.5, 10.0)
        self.min_depth_spin.setValue(self.settings.get("min_depth", 2.0))
        self.min_depth_spin.setSuffix(" m")
        layout.addRow("最小检测深度:", self.min_depth_spin)

        self.iou_3d_spin = QDoubleSpinBox()
        self.iou_3d_spin.setRange(0.1, 0.9)
        self.iou_3d_spin.setSingleStep(0.05)
        self.iou_3d_spin.setValue(self.settings.get("iou_3d", 0.5))
        layout.addRow("3D NMS IoU阈值:", self.iou_3d_spin)

    def _apply_style(self):
        self.setStyleSheet("""
            QDialog, QWidget {
                background-color: #16213e;
                color: #e0e0e0;
                font-family: 'Microsoft YaHei', sans-serif;
            }
            QTabWidget::pane {
                border: 1px solid #0f3460;
                background: #16213e;
            }
            QTabBar::tab {
                background: #0f2545;
                color: #888;
                padding: 6px 16px;
                border: 1px solid #0f3460;
            }
            QTabBar::tab:selected {
                background: #0f3460;
                color: #53c8f4;
            }
            QSpinBox, QDoubleSpinBox, QComboBox {
                background: #0f2545;
                border: 1px solid #0f3460;
                color: #e0e0e0;
                padding: 3px;
            }
            QCheckBox { color: #c0c0c0; }
            QDialogButtonBox QPushButton {
                background: #0f3460;
                color: #e0e0e0;
                border: none;
                padding: 6px 16px;
                border-radius: 4px;
            }
            QDialogButtonBox QPushButton:hover {
                background: #1a5276;
            }
        """)

    def get_settings(self) -> dict:
        return {
            "max_det":        self.max_det_spin.value(),
            "half":           self.half_cb.isChecked(),
            "augment":        self.aug_cb.isChecked(),
            "line_thickness": self.line_thick_spin.value(),
            "font_scale":     self.font_scale_spin.value(),
            "bev_size":       self.bev_size_spin.value(),
            "max_depth":      self.max_depth_spin.value(),
            "min_depth":      self.min_depth_spin.value(),
            "iou_3d":         self.iou_3d_spin.value(),
        }
