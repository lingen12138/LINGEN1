"""
朝向估计模块 - Deep3DBox 风格 MultiBin
- 把 [-pi, pi] 划分为 N 个 bin，每个 bin 输出置信度 + bin内连续残差
- 提供 KITTI alpha <-> bin 编码/解码工具
- 提供推理期启发式：用 2D 框纵横比 + 框在图像中的水平偏移估计 alpha

参考: Mousavian A, et al. 3D Bounding Box Estimation Using Deep Learning and Geometry,
      CVPR 2017. (Deep3DBox)
"""
import numpy as np
from typing import Tuple, List, Optional

NUM_BINS = 8
BIN_SIZE = 2.0 * np.pi / NUM_BINS
BIN_CENTERS = np.array([
    -np.pi + (i + 0.5) * BIN_SIZE for i in range(NUM_BINS)
], dtype=np.float32)


def alpha_to_bin(alpha: float) -> Tuple[int, float]:
    """KITTI 观察角 alpha -> (bin_idx, residual)
    alpha 取值 [-pi, pi]
    residual 为 bin 中心到 alpha 的偏移，范围 (-BIN_SIZE/2, BIN_SIZE/2]
    """
    alpha = wrap_pi(alpha)
    bin_idx = int(np.floor((alpha + np.pi) / BIN_SIZE))
    bin_idx = max(0, min(NUM_BINS - 1, bin_idx))
    residual = alpha - BIN_CENTERS[bin_idx]
    residual = wrap_pi(residual)
    return bin_idx, float(residual)


def bin_to_alpha(bin_idx: int, residual: float) -> float:
    """(bin_idx, residual) -> alpha"""
    bin_idx = max(0, min(NUM_BINS - 1, int(bin_idx)))
    alpha = BIN_CENTERS[bin_idx] + residual
    return float(wrap_pi(alpha))


def wrap_pi(a: float) -> float:
    """把角度规范到 (-pi, pi]"""
    a = (a + np.pi) % (2 * np.pi) - np.pi
    return a


def alpha_to_ry(alpha: float, x: float, z: float) -> float:
    """KITTI 观察角 alpha + 目标位置 (x, z) -> 偏航角 ry
    KITTI 约定: ry = alpha + arctan2(x, z)
    """
    return wrap_pi(alpha + np.arctan2(x, z))


def ry_to_alpha(ry: float, x: float, z: float) -> float:
    return wrap_pi(ry - np.arctan2(x, z))


def estimate_alpha_heuristic(box2d: np.ndarray,
                              cls_name: str,
                              img_w: int = 1242) -> float:
    """无监督启发式 alpha 估计 - 当没有训练朝向回归头时的退化方案。

    思路:
      - 车辆纵横比 (w/h) 越大越接近侧面 (|alpha| ≈ pi/2)
      - 车辆纵横比越小越接近正/背面 (alpha ≈ 0 或 pi)
      - 框在图像左侧倾向于车头朝右（正 alpha），右侧倾向于朝左
      - 行人/骑行者尺寸先验不可靠，返回 0（论文中常用做法）

    虽然简陋，但比当前的 alpha=0 假设强，且对评估 AP_BEV/AP_3D 有改善。
    真正高精度需要训练 MultiBin 回归头（见 train_orientation.py 占位）。
    """
    if cls_name not in ("Car", "Van", "Truck"):
        return 0.0

    x1, y1, x2, y2 = box2d
    w = max(x2 - x1, 1.0)
    h = max(y2 - y1, 1.0)
    aspect = w / h               # 车辆纵横比
    cx_box = (x1 + x2) / 2.0
    img_cx = img_w / 2.0

    # 1) 纵横比 -> |alpha|
    # 经验值：正面/背面 aspect ~ 1.0-1.5；纯侧面 aspect ~ 2.5-3.5
    if aspect < 1.5:
        abs_alpha = 0.1                          # 接近正/背面
    elif aspect < 2.2:
        abs_alpha = np.pi / 4                    # 45°
    else:
        abs_alpha = np.pi / 2                    # 接近纯侧面

    # 2) 框水平位置 -> alpha 符号（车在图像左侧通常车头朝右）
    sign = 1.0 if cx_box < img_cx else -1.0

    return wrap_pi(sign * abs_alpha)


# ============== 训练期工具（供后续 MultiBin 头训练用） ==============
def encode_alpha_targets(alphas: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """批量编码 alpha 为训练目标
    Args:
        alphas: (N,) 真值 alpha
    Returns:
        bin_cls: (N,) 整数 bin 标签
        bin_res: (N,) 残差（连续值）
    """
    bin_cls = np.zeros(len(alphas), dtype=np.int64)
    bin_res = np.zeros(len(alphas), dtype=np.float32)
    for i, a in enumerate(alphas):
        b, r = alpha_to_bin(float(a))
        bin_cls[i] = b
        bin_res[i] = r
    return bin_cls, bin_res


def decode_multibin_outputs(bin_logits: np.ndarray,
                             bin_res: np.ndarray) -> np.ndarray:
    """从 MultiBin 网络输出解码 alpha
    Args:
        bin_logits: (N, NUM_BINS) bin 置信度（未 softmax）
        bin_res:    (N, NUM_BINS) 每个 bin 的残差预测
    Returns:
        alphas: (N,) 解码后 alpha
    """
    bin_idx = np.argmax(bin_logits, axis=-1)
    res = np.take_along_axis(bin_res, bin_idx[:, None], axis=-1).squeeze(-1)
    alphas = np.array([
        bin_to_alpha(int(b), float(r)) for b, r in zip(bin_idx, res)
    ], dtype=np.float32)
    return alphas


if __name__ == "__main__":
    # 自检
    print(f"NUM_BINS={NUM_BINS}, BIN_SIZE={np.degrees(BIN_SIZE):.1f}deg")
    print(f"BIN_CENTERS (deg): {np.degrees(BIN_CENTERS).round(1)}")
    for alpha_deg in [-180, -90, -45, 0, 45, 90, 135, 180]:
        a = np.radians(alpha_deg)
        b, r = alpha_to_bin(a)
        recovered = bin_to_alpha(b, r)
        print(f"alpha={alpha_deg:>5}° -> bin={b}, res={np.degrees(r):.1f}° "
              f"-> recovered={np.degrees(recovered):.1f}°")
