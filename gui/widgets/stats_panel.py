"""
右侧统计信息面板
显示检测结果统计：目标数量、类别分布、置信度、深度信息
"""

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QGroupBox, QLabel,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QTextEdit, QProgressBar, QFrame
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QColor
from typing import List


class StatsPanel(QWidget):
    """右侧统计面板"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMaximumWidth(260)
        self.setMinimumWidth(220)
        self._build_ui()
        self._apply_style()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(8, 8, 8, 8)

        # 标题
        title = QLabel("检测信息")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Microsoft YaHei", 13, QFont.Bold))
        title.setStyleSheet("color: #e94560; padding: 6px;")
        layout.addWidget(title)

        # === 实时指标 ===
        metrics_group = QGroupBox("实时指标")
        metrics_layout = QVBoxLayout(metrics_group)
        metrics_layout.setSpacing(4)

        self.fps_label    = self._make_metric_label("FPS", "-- fps")
        self.time_label   = self._make_metric_label("耗时", "-- ms")
        self.frame_label  = self._make_metric_label("帧序", "--/--")
        self.total_label  = self._make_metric_label("目标数", "0")

        for row in [self.fps_label, self.time_label,
                    self.frame_label, self.total_label]:
            metrics_layout.addWidget(row)

        layout.addWidget(metrics_group)

        # === 目标分布 ===
        dist_group = QGroupBox("目标分布")
        dist_layout = QVBoxLayout(dist_group)

        self.dist_table = QTableWidget(3, 2)
        self.dist_table.setHorizontalHeaderLabels(["类别", "数量"])
        self.dist_table.verticalHeader().setVisible(False)
        self.dist_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.dist_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.dist_table.setMaximumHeight(120)

        cls_names = ["Car", "Pedestrian", "Cyclist"]
        cls_colors = ["#27ae60", "#3498db", "#e74c3c"]
        for i, (name, color) in enumerate(zip(cls_names, cls_colors)):
            item = QTableWidgetItem(name)
            item.setForeground(QColor(color))
            self.dist_table.setItem(i, 0, item)
            self.dist_table.setItem(i, 1, QTableWidgetItem("0"))

        dist_layout.addWidget(self.dist_table)
        layout.addWidget(dist_group)

        # === 深度统计 ===
        depth_group = QGroupBox("深度分布(米)")
        depth_layout = QVBoxLayout(depth_group)

        self.depth_near  = self._make_metric_label("最近", "--m")
        self.depth_far   = self._make_metric_label("最远", "--m")
        self.depth_avg   = self._make_metric_label("平均", "--m")
        for row in [self.depth_near, self.depth_far, self.depth_avg]:
            depth_layout.addWidget(row)

        layout.addWidget(depth_group)

        # === 检测日志 ===
        log_group = QGroupBox("检测日志")
        log_layout = QVBoxLayout(log_group)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(150)
        self.log_text.setFont(QFont("Consolas", 9))
        log_layout.addWidget(self.log_text)

        layout.addWidget(log_group)

        layout.addStretch()

    def _make_metric_label(self, key: str, value: str) -> QFrame:
        frame = QFrame()
        row = QVBoxLayout(frame)
        row.setContentsMargins(4, 2, 4, 2)
        row.setSpacing(0)
        k_lbl = QLabel(key)
        k_lbl.setStyleSheet("color: #888; font-size: 10px;")
        v_lbl = QLabel(value)
        v_lbl.setStyleSheet("color: #53c8f4; font-size: 14px; font-weight: bold;")
        v_lbl.setObjectName(f"metric_{key}")
        row.addWidget(k_lbl)
        row.addWidget(v_lbl)
        # 保存value label引用
        frame._value_label = v_lbl
        return frame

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
            QTableWidget {
                background-color: #0f2545;
                border: 1px solid #0f3460;
                color: #e0e0e0;
                gridline-color: #1a3a5c;
            }
            QHeaderView::section {
                background-color: #0f3460;
                color: #53c8f4;
                padding: 4px;
                border: none;
            }
            QTextEdit {
                background-color: #0d1b2a;
                border: 1px solid #0f3460;
                color: #00ff88;
                font-family: Consolas, monospace;
            }
            QFrame {
                border: none;
                background: transparent;
            }
        """)

    def update_stats(self, boxes, elapsed: float,
                     frame_idx: int = -1, total: int = -1):
        """更新统计信息"""
        if elapsed > 0:
            fps = 1.0 / elapsed
            self.fps_label._value_label.setText(f"{fps:.1f} fps")
            self.time_label._value_label.setText(f"{elapsed*1000:.1f} ms")
        else:
            self.fps_label._value_label.setText("-- fps")
            self.time_label._value_label.setText("-- ms")

        if frame_idx >= 0 and total > 0:
            self.frame_label._value_label.setText(f"{frame_idx+1}/{total}")
        else:
            self.frame_label._value_label.setText("--/--")

        self.total_label._value_label.setText(str(len(boxes)))

        # 类别分布
        cls_count = {"Car": 0, "Pedestrian": 0, "Cyclist": 0}
        depths = []
        for box in boxes:
            if box.cls_name in cls_count:
                cls_count[box.cls_name] += 1
            depths.append(box.z)

        for i, cls in enumerate(["Car", "Pedestrian", "Cyclist"]):
            self.dist_table.setItem(i, 1,
                QTableWidgetItem(str(cls_count[cls])))

        # 深度统计
        if depths:
            self.depth_near._value_label.setText(f"{min(depths):.1f}m")
            self.depth_far._value_label.setText(f"{max(depths):.1f}m")
            self.depth_avg._value_label.setText(f"{sum(depths)/len(depths):.1f}m")
        else:
            for lbl in [self.depth_near, self.depth_far, self.depth_avg]:
                lbl._value_label.setText("--m")

        # 日志
        import datetime
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        log_line = (f"[{ts}] {len(boxes)}个目标 "
                    f"({elapsed*1000:.0f}ms)")
        self.log_text.append(log_line)
        # 自动滚动到底部
        sb = self.log_text.verticalScrollBar()
        sb.setValue(sb.maximum())

    def clear(self):
        """清空统计"""
        self.fps_label._value_label.setText("-- fps")
        self.time_label._value_label.setText("-- ms")
        self.frame_label._value_label.setText("--/--")
        self.total_label._value_label.setText("0")
        for lbl in [self.depth_near, self.depth_far, self.depth_avg]:
            lbl._value_label.setText("--m")
        for i in range(3):
            self.dist_table.setItem(i, 1, QTableWidgetItem("0"))
        self.log_text.clear()

    def add_log(self, msg: str):
        import datetime
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{ts}] {msg}")
        sb = self.log_text.verticalScrollBar()
        sb.setValue(sb.maximum())
