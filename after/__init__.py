# fmt: off

# AFTER 单次观测处理包：各处理阶段在仓库根目录用 python -m after.<模块名> 运行，批处理入口在 batch_processing/。
# 这里放各模块共用的常量。内置资源相对源码位置定位，从任意目录运行都能找到。

from pathlib import Path

REPOSITORY_ROOT        = Path(__file__).resolve().parent.parent
DEFAULT_GAIN_CSV       = REPOSITORY_ROOT / "gain_para.csv"                          # FAST 各波束的增益参数表
DEFAULT_CAL_NPZ        = REPOSITORY_ROOT / "highcal_20201014_psr_tny.npz"           # 噪声管定标温度表
DEFAULT_DETECTOR_MODEL = REPOSITORY_ROOT / "models" / "best_model_yolo11n_ema.pth"  # 默认的 burst 检测模型

C_M_S               = 299_792_458.0  # 光速，m/s
DISPERSION_CONSTANT = 4.15e3         # 色散常数：延迟 (s) = 常数 × DM (pc cm^-3) × 频率 (MHz) 的 -2 次方之差

# fmt: on
