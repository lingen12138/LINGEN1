"""
图像显示控件
支持缩放、平移、自适应显示
"""

import cv2
import numpy as np
from PyQt5.QtWidgets import QLabel, QSizePolicy
from PyQt5.QtCore import Qt, QPoint, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QColor


class ImageViewer(QLabel):
    """支持缩放和平移的图像显示控件"""

    clicked = pyqtSignal(QPoint)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(400, 300)
        self.setStyleSheet("background-color: #1a1a2e; border: 1px solid #333;")
        self.setText("请加载图像或视频")
        self.setStyleSheet(
            "background-color: #1a1a2e;"
            "border: 2px solid #0f3460;"
            "color: #888888;"
            "font-size: 14px;"
        )

        self._orig_img: np.ndarray = None
        self._scale: float = 1.0

    def set_image(self, img: np.ndarray):
        """显示BGR numpy图像"""
        self._orig_img = img
        self._update_display()

    def _update_display(self):
        if self._orig_img is None:
            return
        h, w = self._orig_img.shape[:2]

        # 自适应缩放到控件大小
        vh = self.height() - 4
        vw = self.width()  - 4
        scale = min(vw / max(w, 1), vh / max(h, 1))
        nw = max(1, int(w * scale))
        nh = max(1, int(h * scale))
        self._scale = scale

        img_rgb = cv2.cvtColor(self._orig_img, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)

        qimg = QImage(resized.data, nw, nh, nw * 3, QImage.Format_RGB888)
        self.setPixmap(QPixmap.fromImage(qimg))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_display()

    def mousePressEvent(self, event):
        self.clicked.emit(event.pos())
        super().mousePressEvent(event)

    def clear_image(self):
        self._orig_img = None
        self.clear()
        self.setText("请加载图像或视频")


class BEVViewer(QLabel):
    """鸟瞰图显示控件"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(200, 200)
        self.setMaximumSize(350, 350)
        self.setStyleSheet(
            "background-color: #1a1a2e;"
            "border: 2px solid #0f3460;"
            "color: #888888;"
            "font-size: 12px;"
        )
        self.setText("BEV视图\n(Bird's Eye View)")

    def set_image(self, img: np.ndarray):
        h, w = img.shape[:2]
        size = min(self.width(), self.height()) - 4
        resized = cv2.resize(img, (size, size))
        img_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        qimg = QImage(img_rgb.data, size, size, size * 3, QImage.Format_RGB888)
        self.setPixmap(QPixmap.fromImage(qimg))

    def clear(self):
        super().clear()
        self.setText("BEV视图\n(Bird's Eye View)")

    def resizeEvent(self, event):
        super().resizeEvent(event)
