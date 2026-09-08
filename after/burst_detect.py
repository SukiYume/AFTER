# fmt: off

"""
爆发检测流水线 (YOLO)

从 calibration.py 输出的 *_cal.h5 中定位爆发。
支持 auto（全自动）、semi-auto（模型给初始框、人工确认/修改）和
manual（纯手工标记）；默认使用 semi-auto。

用法:
    python -m after.burst_detect                          # 半自动交互
    python -m after.burst_detect --mode auto              # 自动模式
    python -m after.burst_detect --conf 0.3               # 自定义置信度阈值

输出:
    默认写到 <cal-dir>/detections：
    detections.json  — 每个文件的爆发区域列表
    plots/           — 每个文件的检测诊断图
"""

import argparse
import glob
import json
import os
from typing import Any, TypedDict, cast

import h5py
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

# 导入 seaborn 会向 Matplotlib 注册 ``mako`` 颜色映射。
import seaborn  # noqa: F401  # 仅导入以注册颜色映射，不直接调用模块成员
import torch
from matplotlib.backend_bases import MouseButton
from matplotlib.widgets import RectangleSelector
from scipy.ndimage import zoom
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel

from . import DEFAULT_DETECTOR_MODEL
from .provenance import code_signature, dependency_versions, file_sha256, signature
from .rfi import cal_rfi

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULT_MAX_HORIZONTAL_ASPECT = 3.0

# 与 calibration.py 的 quicklook 保持同样的画布大小。
TWO_PANEL_FIGSIZE        = (5, 5)
# 交互窗口右侧显示定标 JPG 时只增加宽度，保持原有高度和拖框面板大小。
REFERENCE_REVIEW_FIGSIZE = (11, 6)


class _ReviewState(TypedDict):
    """Mutable state shared by Matplotlib callbacks."""

    command: str | None
    showing_model: bool
    user_boxes: list[tuple[tuple[float, float, float, float], Any, Any]]


def detection_configuration(model_path, model_name, conf, rfi_fft, max_horizontal_aspect):
    """记录影响检测及 RFI 写回的配置；auto/semi-auto 共用同一模型配置。"""
    config = {
        "model_name": model_name if model_path is not None else "manual",
        "model_sha256": file_sha256(model_path) if model_path is not None else None,
        "confidence": float(conf),
        "rfi_fft": bool(rfi_fft),
        "max_horizontal_aspect": float(max_horizontal_aspect),
        "dependencies": dependency_versions("torch", "ultralytics", "numpy", "scipy", "h5py"),
        "code_sha256": code_signature(__file__, os.path.join(os.path.dirname(__file__), "rfi.py")),
    }
    return config, signature(config)


def detection_record_is_current(h5_path, record, config_signature):
    """只有当前 H5、标注、RFI 产物与检测配置均一致时复用记录。"""
    if not isinstance(record, dict) or record.get("config_signature") != config_signature:
        return False
    if record.get("h5_sha256") != file_sha256(h5_path):
        return False
    try:
        with h5py.File(h5_path, "r") as handle:
            if "bursts" not in handle.attrs or "burst_rfi_method" not in handle.attrs:
                return False
            regions = json.loads(handle.attrs["bursts"])
            if regions != record.get("bursts") or bool(regions) != record.get("has_burst"):
                return False
            shape = handle["data"].shape
            return (
                len(shape) == 3 and shape[0] == 4
                and "burst_rfi_mask" in handle
                and handle["burst_rfi_mask"].shape == shape[1:]
                and "burst_rfi_channel" in handle
                and handle["burst_rfi_channel"].shape == (shape[2],)
            )
    except (OSError, KeyError, TypeError, ValueError):
        return False


def detection_record(h5_path, result, config, config_signature):
    """在 H5 标注及 RFI 写回完成后记录文件内容版本。"""
    return {
        **result,
        "configuration": config,
        "config_signature": config_signature,
        "h5_sha256": file_sha256(h5_path),
    }


def _find_reference_jpg(h5_path):
    """查找与定标 H5 配套、位于同一目录的 quicklook JPG。

    ``name_cal.h5`` 和 ``name.h5`` 默认对应 ``name.jpg``，也接受带 ``_cal``
    后缀的 JPG。找不到时返回 None，交互窗口使用双面板布局。
    """
    stem, _    = os.path.splitext(os.fspath(h5_path))
    plain_stem = stem[:-4] if stem.lower().endswith("_cal") else stem
    candidates = [plain_stem + ".jpg"]
    if plain_stem != stem:
        candidates.append(stem + ".jpg")

    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return None


def load_yolo_model(model_path, model_name="yolo11n"):
    """构建 YOLOv11 并加载训练好的权重文件 (.pth)。

    参数
    ----------
    model_path : str
        权重文件路径，例如 ``best_model_yolo11n_ema.pth``。
    model_name : str
        训练时使用的模型配置名（如 'yolo11n'），需要与权重匹配。

    返回
    -------
    model : DetectionModel
        推理模式、已放到 *device* 上的模型。
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到模型权重: {model_path}")

    # 按配置 YAML 构建模型结构，nc=1 为单类别（爆发）
    model = DetectionModel(f"{model_name}.yaml", ch=3, nc=1, verbose=False)

    # init_criterion 是为了让 state_dict 的 key 与训练时保存的一致
    model_with_args = cast(Any, model)
    if getattr(model_with_args, "args", None) is None:
        model_with_args.args = get_cfg()
    model_with_args.args.box = 7.5
    model_with_args.args.cls = 0.5
    model_with_args.args.dfl = 1.5
    model.init_criterion()

    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    print(f"[OK] 模型已加载: {model_path}")
    return model


def _fill_nonfinite(data):
    """把 NaN/inf 替换为全局中值，避免下采样和模型输入出现非有限值。

    YOLO 推理不需要保留 NaN 的语义，因此这里统一用有限值中值补齐。
    这个函数只返回副本，不会修改传入的 H5 数据。
    """
    arr = np.asarray(data, dtype=np.float32).copy()
    bad = ~np.isfinite(arr)
    if np.any(bad):
        good     = arr[~bad]
        fill     = float(np.median(good)) if good.size else 0.0
        arr[bad] = fill
    return arr


def normalize_image(data, pmin=5, pmax=95):
    """把动态谱按频率通道均值归一化，并百分位裁剪到 [0, 1]。

    统一约定：本脚本内部的动态谱数据保持 ``(time, freq)`` 形状。
    归一化步骤固定为：
      1. 沿时间维度求每个频率通道的平均值；
      2. 每个频率通道除以自己的时间平均值；
      3. 对归一化后的二维图做 5%–95% 百分位 clip；
      4. 线性映射到 [0, 1]，作为模型输入。

    这套归一化仅用于 YOLO 模型输入。人工交互窗口使用 calibration.py 的
    quicklook 处理方式，以 Jy 为单位显示；显示副本不会修改模型输入或 H5。

    调用方会加 .T 转成 (freq, time) 图像坐标送入 YOLO。

    参数
    ----------
    data : ndarray (nsamp, nchan)
        Stokes I 动态谱，第一维是时间，第二维是频率通道。
    pmin, pmax : float
        裁剪的下/上百分位，默认 5%–95%。

    返回
    -------
    ndarray (nsamp, nchan) float32，取值 [0, 1]
    """
    img = _fill_nonfinite(data)

    # 每个频率通道用自己的时间平均值归一化。denom 形状为 (1, nchan)，
    # 会自动 broadcast 到 (nsamp, nchan)。
    denom    = np.mean(img, axis=0, keepdims=True)
    valid    = np.isfinite(denom) & (np.abs(denom) > 1e-8)
    fallback = float(np.median(denom[valid])) if np.any(valid) else 1.0
    if not np.isfinite(fallback) or abs(fallback) <= 1e-8:
        fallback = 1.0
    denom = np.where(valid, denom, fallback)
    img   = img / denom

    vmin, vmax = np.percentile(img, (pmin, pmax))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        return np.zeros_like(img, dtype=np.float32)

    img = np.clip(img, vmin, vmax)
    img = (img - vmin) / (vmax - vmin + 1e-8)
    return img.astype(np.float32)


def prepare_calibration_display(
    stokes_I, freq, time_reso, time_factor=1, freq_factor=1
):
    """按 calibration.py 的 quicklook 方式准备人工检查用动态谱。

    这里只复制 Stokes I、逐频率通道除以时间平均值，并按 calibration 保存的
    额外倍率下采样。特意不读取或屏蔽任何 RFI 通道，也不会改动原数组。
    """
    plot_I      = np.asarray(stokes_I, dtype=np.float32).copy()
    plot_freq   = np.asarray(freq).copy()
    time_factor = max(1, int(time_factor))
    freq_factor = max(1, int(freq_factor))

    # plot_I -= np.nanmedian(plot_I, axis=0)
    plot_I /= np.nanmean(plot_I, axis=0, keepdims=True) + 1e-8
    nsamp, nchan = plot_I.shape

    if time_factor > 1:
        nt = nsamp // time_factor
        plot_I = np.nanmean(
            plot_I[: nt * time_factor].reshape(nt, time_factor, nchan),
            axis=1,
        )
        nsamp = nt

    if freq_factor > 1:
        nc = nchan // freq_factor
        plot_I = np.nanmean(
            plot_I[:, : nc * freq_factor].reshape(nsamp, nc, freq_factor),
            axis=2,
        )
        plot_freq = plot_freq[: nc * freq_factor].reshape(nc, freq_factor).mean(axis=1)

    return plot_I, plot_freq, float(time_reso) * time_factor


def write_detection_results(h5_path, iquv, burst_regions, rfi_fft=False, npol=4):
    """写入已确认的 burst 区域, 并据此计算/保存检测后 RFI。

    这段逻辑刻意跟 burst_analysis.py 保持一致: 非 burst 采样作为
    noise_mask, 先按噪声段中值减基线；四路产品分别在 Stokes I / V 上找 RFI，
    两路产品只使用有效的 Stokes I。不覆盖 calibration 阶段的 mask。
    """
    npol = int(npol)
    if npol not in (2, 4):
        raise ValueError(f"npol 必须为 2 或 4，实际为 {npol}")
    work = np.asarray(iquv, dtype=np.float32).copy()
    if work.ndim != 3 or work.shape[0] != 4:
        raise ValueError(f"iquv 必须是 (4,nsamp,nchan)，实际形状为 {work.shape}")
    nsamp = work.shape[1]
    nchan = work.shape[2]

    noise_mask = np.ones(nsamp, dtype=bool)
    for region in burst_regions:
        ts = max(0, min(nsamp, int(region["time_start"])))
        te = max(0, min(nsamp, int(region["time_end"])))
        if te > ts:
            noise_mask[ts:te] = False
    if not np.any(noise_mask):
        noise_mask[:] = True

    baseline = np.nanmedian(work[:, noise_mask, :], axis=1, keepdims=True)
    work     = work - baseline

    rfi_channel_i, rfi_pixel_i = cal_rfi(
        work[0], noise_mask, down_time=1, down_freq=1, fft=rfi_fft
    )
    if npol == 4:
        rfi_channel_v, rfi_pixel_v = cal_rfi(
            work[3], noise_mask, down_time=1, down_freq=1, fft=rfi_fft
        )
    else:
        rfi_channel_v = np.zeros(nchan, dtype=bool)
        rfi_pixel_v   = np.zeros((nsamp, nchan), dtype=bool)

    rfi_channel              = rfi_channel_i | rfi_channel_v
    rfi_pixel                = rfi_pixel_i | rfi_pixel_v
    rfi_mask                 = rfi_pixel.copy()
    rfi_mask[:, rfi_channel] = True
    rfi_fraction             = float(np.sum(rfi_mask) / rfi_mask.size) if rfi_mask.size else 0.0
    plot_I                   = work[0].copy()
    plot_I[rfi_mask]         = np.nan

    with h5py.File(h5_path, "a") as f:
        f.attrs["bursts"] = json.dumps(burst_regions, ensure_ascii=False)
        for name, data in (
            ("burst_rfi_mask", rfi_mask),
            ("burst_rfi_channel", rfi_channel),
        ):
            if name in f:
                del f[name]
            f.create_dataset(name, data=data)
        f.attrs["burst_rfi_fraction"]           = rfi_fraction
        f.attrs["burst_rfi_channel_count"]      = int(np.sum(rfi_channel))
        f.attrs["burst_rfi_noise_sample_count"] = int(np.sum(noise_mask))
        f.attrs["burst_rfi_method"]             = "fft" if rfi_fft else "entropy"
        f.attrs["burst_rfi_source"]             = "burst_detect"
    return rfi_channel, rfi_fraction, plot_I


def prepare_image_tiles(stokes_I, target_size=512, time_factor=None, freq_factor=None):
    """把 Stokes I 下采样并按时间轴切成若干 target_size × target_size 的 YOLO 输入。

    长时间数据 (nsamp_save 远大于 target_size) 时, 单纯压缩到 512 会让窄
    的爆发糊成一团, 模型很难探测. 这里先按 (time_factor, freq_factor) 做
    "清晰下采样" — 默认值跟 calibration 阶段画图用的下采样倍率对齐 —
    再沿时间轴每 target_size 列切成一个 tile, 各 tile 独立送 YOLO 推理,
    最后由 boxes_to_regions_tiled 把各 tile 的像素坐标换算回保存数据的
    采样点 / 通道索引.

    两轴算法对称:
      1. 块均值下采样到 *_factor 整数倍;
      2. 若结果不等于 target_size, 用线性插值精确补到 target_size;
      3. 时间方向再按 target_size 切 tile, 末尾不够的用中值填充.
    步骤 2 让"频率太少 / 太多"和"时间太短"三种情况合并到同一条路径上.

    参数
    ----------
    stokes_I : ndarray (nsamp, nchan)
    target_size : int
    time_factor, freq_factor : int or None
        像素 → 保存数据的采样点 / 通道转换倍率. None = 自动 (尽量装进
        单张 target_size × target_size 图).

    返回
    -------
    tiles : list of ndarray (target_size, target_size) float32  [0, 1]
        每个 tile 已经过 normalize_image，并转成图像坐标 (freq, time)。
    offsets : list of int   每个 tile 的起始时间偏移, 单位 = 保存数据的采样点
    time_factor : int or float   实际像素 → 保存采样点的换算倍率
    freq_factor : int or float   实际像素 → 保存通道的换算倍率
    """
    nsamp, nchan = stokes_I.shape
    data         = _fill_nonfinite(stokes_I)

    # ---- 频率轴: 块均值 + (必要时) 线性插值, 最终得到 target_size 通道 ----
    if freq_factor is None:
        freq_factor = max(1, nchan // target_size)
    if freq_factor > 1:
        nc_keep = (nchan // freq_factor) * freq_factor
        data = (
            data[:, :nc_keep]
            .reshape(nsamp, nc_keep // freq_factor, freq_factor)
            .mean(axis=2)
        )
    if data.shape[1] != target_size:
        # 不能整除或还偏多/偏少时, 都用线性插值精确对齐
        data        = np.asarray(zoom(data, (1, target_size / data.shape[1]), order=1))
        freq_factor = nchan / target_size

    # ---- 时间轴: 块均值下采样, 太短再线性插值补到 target_size ----
    if time_factor is None:
        time_factor = max(1, nsamp // target_size)
    nt_keep = (nsamp // time_factor) * time_factor
    nt_ds   = nt_keep // time_factor
    data = np.asarray(
        data[:nt_keep].reshape(nt_ds, time_factor, target_size).mean(axis=1)
        if time_factor > 1
        else data[:nt_keep]
    )
    if nt_ds < target_size:
        data        = np.asarray(zoom(data, (target_size / nt_ds, 1), order=1))
        time_factor = nsamp / target_size
        nt_ds       = target_size

    # ---- 按 target_size 切 tile, 末尾不足的用中值填充 (单 tile 是 n_tiles=1 的特例) ----
    n_tiles        = int(np.ceil(nt_ds / target_size))
    med            = float(np.median(data))
    tiles, offsets = [], []
    for k in range(n_tiles):
        start = k * target_size
        end   = start + target_size
        if end <= nt_ds:
            tile = data[start:end]
        else:
            pad  = np.full((end - nt_ds, target_size), med, dtype=data.dtype)
            tile = np.concatenate([data[start:nt_ds], pad], axis=0)
        tiles.append(normalize_image(tile).T)
        offsets.append(start * time_factor)  # 起点偏移 (保存采样点)

    return tiles, offsets, time_factor, freq_factor


def filter_inference_boxes(
    scores, boxes, max_horizontal_aspect=DEFAULT_MAX_HORIZONTAL_ASPECT
):
    """去掉横向伪框；重叠框按面积从大到小只保留最大框。"""
    if scores is None or boxes is None:
        return None, None
    if max_horizontal_aspect <= 0:
        raise ValueError("max_horizontal_aspect must be positive")

    scores = np.asarray(scores)
    boxes  = np.asarray(boxes)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"boxes must have shape (N, 4), got {boxes.shape}")
    if scores.ndim != 1 or len(scores) != len(boxes):
        raise ValueError("scores must have shape (N,) matching boxes")

    width, height = boxes[:, 2], boxes[:, 3]
    valid = (
        np.isfinite(scores)
        & np.all(np.isfinite(boxes), axis=1)
        & (width > 0)
        & (height > 0)
        & (width <= max_horizontal_aspect * height)
    )
    scores, boxes = scores[valid], boxes[valid]
    if not len(boxes):
        return None, None

    half_width, half_height = boxes[:, 2] / 2, boxes[:, 3] / 2
    xyxy = np.column_stack(
        [
            boxes[:, 0] - half_width,
            boxes[:, 1] - half_height,
            boxes[:, 0] + half_width,
            boxes[:, 1] + half_height,
        ]
    )
    order = sorted(
        range(len(boxes)),
        key     = lambda i: (float(boxes[i, 2] * boxes[i, 3]), float(scores[i])),
        reverse = True,
    )

    keep: list[int] = []
    for index in order:
        candidate = xyxy[index]
        overlaps = any(
            min(candidate[2], xyxy[kept][2]) > max(candidate[0], xyxy[kept][0])
            and min(candidate[3], xyxy[kept][3]) > max(candidate[1], xyxy[kept][1])
            for kept in keep
        )
        if not overlaps:
            keep.append(index)

    return scores[keep], boxes[keep]


def predict_single(
    model, img_float32, conf=0.25, max_horizontal_aspect=DEFAULT_MAX_HORIZONTAL_ASPECT
):
    """对单张 512×512 灰度图做 YOLO 推理并过滤模型框。

    参数
    ----------
    model : DetectionModel
    img_float32 : ndarray (512, 512) float32，取值 [0, 1]
    conf : float
        置信度阈值，低于此值的预测被过滤。
    max_horizontal_aspect : float
        允许的最大模型像素宽高比，默认 3；超过后视为横向 RFI 框。

    返回
    -------
    pred_scores : ndarray (N,) 或 None
        每个检测框的置信度。
    pred_boxes  : ndarray (N, 4) [cx, cy, w, h] 像素坐标，或 None
        无检测时返回 None。
    """
    # 灰度 → 3 通道 tensor
    img_t = torch.from_numpy(img_float32).float()
    img_t = img_t.unsqueeze(0).expand(3, -1, -1).contiguous()
    img_t = img_t.unsqueeze(0).to(device)  # (1, 3, 512, 512)

    with torch.no_grad():
        preds = model(img_t)

    # 模型输出可能是 tuple（推理模式）或单个 tensor
    pred = preds[0] if isinstance(preds, (list, tuple)) else preds
    # 输出轴依次为批次、候选锚框、框坐标与类别分数，通常形如 (1, N, 5)。
    pred = pred.permute(0, 2, 1)

    box   = pred[0, :, :4]  # [cx, cy, w, h]
    score = pred[0, :, 4]   # 置信度（单类别）

    # 置信度过滤
    keep       = score > conf
    box, score = box[keep], score[keep]

    if len(box) == 0:
        return None, None

    score_np, box_np = filter_inference_boxes(
        score.cpu().numpy(), box.cpu().numpy(), max_horizontal_aspect
    )
    if score_np is None or box_np is None:
        return None, None
    order = np.argsort(-score_np, kind="stable")
    return score_np[order], box_np[order]


def boxes_to_regions_tiled(tile_results, time_factor, freq_factor, nsamp, nchan):
    """把多 tile 的 YOLO 像素坐标合成保存数据坐标系下的爆发区域。

    参数
    ----------
    tile_results : list of (boxes, scores, time_offset)
        每个 tile 的 YOLO 输出 + 该 tile 在保存采样点轴上的起点偏移.
    time_factor, freq_factor : int or float
        像素 → 保存采样点 / 通道的换算倍率.
    nsamp, nchan : int
        保存数据的维度, 用来 clamp 边界.

    返回
    -------
    regions : list of dict (time_start/end, freq_start/end, confidence)
    """
    regions = []
    for boxes, scores, t_offset in tile_results:
        if boxes is None:
            continue
        for i in range(len(boxes)):
            cx, cy, w, h = boxes[i]
            t_start      = max(0, int((cx - w / 2) * time_factor) + int(t_offset))
            t_end        = min(nsamp, int((cx + w / 2) * time_factor) + int(t_offset))
            f_start      = max(0, int((cy - h / 2) * freq_factor))
            f_end        = min(nchan, int((cy + h / 2) * freq_factor))
            regions.append(
                {
                    "time_start": t_start,
                    "time_end": t_end,
                    "freq_start": f_start,
                    "freq_end": f_end,
                    "confidence": float(scores[i]),
                }
            )
    return regions


def _draw_burst_box(
    ax_profile,
    ax_spec,
    t0_ms,
    t1_ms,
    f0_mhz,
    f1_mhz,
    edge="lime",
    face="steelblue",
    alpha=0.2,
    lw=1.0,
):
    """在两个面板上画一对 box: 谱面板 Rectangle + profile axvspan, 返回 (rect, span).

    单框单元的最低层入口, 上层既有按 region dict 批量画的 add_region_patches,
    也有交互模式按鼠标拖拽的 ms/MHz 坐标直接调用. 输入两角顺序无所谓.
    """
    t_lo, t_hi = (t0_ms, t1_ms) if t0_ms <= t1_ms else (t1_ms, t0_ms)
    f_lo, f_hi = (f0_mhz, f1_mhz) if f0_mhz <= f1_mhz else (f1_mhz, f0_mhz)
    rect = patches.Rectangle(
        (t_lo, f_lo),
        t_hi - t_lo,
        f_hi - f_lo,
        linewidth = lw,
        edgecolor = edge,
        facecolor = "none",
        linestyle = "--",
    )
    ax_spec.add_patch(rect)
    span = ax_profile.axvspan(t_lo, t_hi, alpha=alpha, facecolor=face)
    return rect, span


def add_region_patches(
    ax_profile,
    ax_spec,
    burst_regions,
    freq,
    time_reso,
    nchan,
    edge="lime",
    face="steelblue",
    label_conf=False,
    linewidth=1.0,
):
    """对一组 burst region 在 profile + 谱面板上叠加 box.

    返回 [(rect, span), ...] 跟 burst_regions 一一对应, 方便交互模式做 undo.
    label_conf=True 时会在谱面板每个框顶端写出 YOLO 置信度.
    """
    artists = []
    for r in burst_regions:
        t0 = r["time_start"] * time_reso * 1e3
        t1 = r["time_end"] * time_reso * 1e3
        f0 = freq[np.clip(r["freq_start"], 0, nchan - 1)]
        f1 = freq[np.clip(r["freq_end"] - 1, 0, nchan - 1)]
        rect, span = _draw_burst_box(
            ax_profile, ax_spec, t0, t1, f0, f1, edge=edge, face=face, lw=linewidth
        )
        if label_conf:
            ax_spec.text(
                t0,
                max(f0, f1),
                f"{r['confidence']:.2f}",
                color    = edge,
                fontsize = 8,
                va       = "bottom",
            )
        artists.append((rect, span))
    return artists


def bbox_to_region(x0, y0, x1, y1, freq, time_reso, nsamp, nchan, confidence=1.0):
    """把鼠标拖拽得到的矩形 (时间 ms, 频率 MHz) 转换为 burst region 字典。

    手动模式和半自动重标记模式共享这段坐标转换，保证两种交互模式完全一致。
    输入的两个角顺序无所谓，函数内部会取 min/max 自动归一。
    """
    t_min = np.clip(min(x0, x1), 0, nsamp * time_reso * 1e3)
    t_max = np.clip(max(x0, x1), 0, nsamp * time_reso * 1e3)
    f_min = np.clip(min(y0, y1), min(freq[0], freq[-1]), max(freq[0], freq[-1]))
    f_max = np.clip(max(y0, y1), min(freq[0], freq[-1]), max(freq[0], freq[-1]))

    t_start = max(0, int(t_min / (time_reso * 1e3)))
    t_end   = min(nsamp, int(np.ceil(t_max / (time_reso * 1e3))))

    if freq[0] <= freq[-1]:
        f_start = int(np.searchsorted(freq, f_min, side="left"))
        f_end   = int(np.searchsorted(freq, f_max, side="right"))
    else:
        freq_asc  = freq[::-1]
        asc_start = int(np.searchsorted(freq_asc, f_min, side="left"))
        asc_end   = int(np.searchsorted(freq_asc, f_max, side="right"))
        f_start   = nchan - asc_end
        f_end     = nchan - asc_start
    f_start = max(0, min(nchan, f_start))
    f_end   = max(0, min(nchan, f_end))
    return {
        "time_start": t_start,
        "time_end": t_end,
        "freq_start": f_start,
        "freq_end": f_end,
        "confidence": confidence,
    }


def _render_two_panel(
    fig, stokes_I, freq, time_reso, interpolation=None, subplot_spec=None
):
    """在 fig 上构建标准两面板布局: 上 profile + 下动态谱, 返回 (ax_profile, ax_spec).

    输入是 prepare_calibration_display 准备好的显示数据。本函数只负责共享
    绘图样式，不画 burst box。
    ``subplot_spec`` 不为 None 时把两面板嵌入指定区域，供交互窗口在右侧并排
    放置定标 JPG；默认在整幅画布中绘制。
    ``interpolation=None`` 时使用 Matplotlib 默认值；人工交互窗口可传入
    ``bilinear`` 减轻屏幕显示的颗粒感，自动保存图使用默认插值。
    """
    nsamp, _ = stokes_I.shape
    image    = np.asarray(stokes_I, dtype=np.float32).T
    profile  = np.nanmean(stokes_I, axis=1)
    finite   = image[np.isfinite(image)]
    if finite.size:
        vmin, vmax = np.nanpercentile(finite, [5, 95])
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            center     = float(np.nanmedian(finite))
            vmin, vmax = center - 1.0, center + 1.0
    else:
        image      = np.zeros_like(image, dtype=np.float32)
        vmin, vmax = 0, 1
    time_ms     = np.arange(nsamp) * time_reso * 1e3
    time_end_ms = nsamp * time_reso * 1e3

    gs = (
        fig.add_gridspec(4, 1, hspace=0)
        if subplot_spec is None
        else subplot_spec.subgridspec(4, 1, hspace=0)
    )
    ax_prof = fig.add_subplot(gs[0, 0])
    ax_prof.step(time_ms, profile, where="mid", color="royalblue", lw=0.8)
    ax_prof.set_xlim(0, time_end_ms)
    ax_prof.set_xticks([])
    ax_prof.set_ylabel("Flux (Jy)")

    ax_spec      = fig.add_subplot(gs[1:, 0])
    image_kwargs = {}
    if interpolation is not None:
        image_kwargs["interpolation"] = interpolation
    ax_spec.imshow(
        image,
        aspect = "auto",
        origin = "lower",
        cmap   = "mako",
        vmin   = vmin,
        vmax   = vmax,
        extent = [0, time_end_ms, freq[0], freq[-1]],
        **image_kwargs,
    )
    ax_spec.set_xlabel("Time (ms)")
    ax_spec.set_ylabel("Frequency (MHz)")
    return ax_prof, ax_spec


def plot_detection(stokes_I, freq, time_reso, burst_regions, save_path):
    """绘制动态谱 + 检测框叠加图 (自动模式落盘版)."""
    nchan            = stokes_I.shape[1]
    fig              = plt.figure(figsize=TWO_PANEL_FIGSIZE)
    ax_prof, ax_spec = _render_two_panel(fig, stokes_I, freq, time_reso)
    add_region_patches(
        ax_prof,
        ax_spec,
        burst_regions,
        freq,
        time_reso,
        nchan,
        label_conf = True,
        linewidth  = 1,
    )
    fig.align_labels()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _raise_window(fig):
    """把图窗提升到前台并激活 (Windows/Qt/Tk 后端兼容版).

    review_interactive 在 plt.show(block=False) 之后单独调一次, 防止图窗
    被终端 / IDE 盖住, 导致用户看不到要审查的画面。各后端 manager.window
    暴露的方法不一样 (Qt: showNormal/raise_/activateWindow, Tk: 没有),
    所以全用 hasattr 探测; 任何异常都吞掉, 这一步失败不应影响主流程。
    """
    try:
        manager = fig.canvas.manager
        if hasattr(manager, "window"):
            window = manager.window
            if hasattr(window, "showNormal"):
                window.showNormal()
            if hasattr(window, "raise_"):
                window.raise_()
            if hasattr(window, "activateWindow"):
                window.activateWindow()
    except Exception:
        pass


def review_interactive(
    stokes_I,
    freq,
    time_reso,
    burst_regions=None,
    time_factor=1,
    freq_factor=1,
    reference_image_path=None,
):
    """显示动态谱供人工确认或重新标注爆发位置。

    burst_regions=None → 纯手动标注模式, 直接拖拽鼠标画框；
    burst_regions 有内容 → 展示模型检测结果, 用户可按 Enter 接受。
    动态谱按 calibration.py 的 quicklook 方式显示，但不读取或屏蔽 RFI。
    找到配套 JPG 时，同一窗口右侧显示该定标 quicklook 作为只读参考；右侧图像
    不参与拖框、坐标转换或数据处理。

    交互逻辑 (一图窗内完成, 不来回切终端):
      * Enter / Return    → 接受当前显示的框 (模型框 或 已经画过的用户框)
      * x                  → 当前文件标为无 burst, 跳到下一张
      * 鼠标左键拖拽       → 立即清掉模型框, 进入手动重画状态; 画完的矩形会
                            实时回显在图上, 可以连续拖出多个框
      * 鼠标右键           → 撤销最近一次画的用户框 (多次右键 = 连续 pop,
                            为空则忽略). 模型框不会被右键撤销.
      * q / Esc           → 正常结束整批处理并保存已完成进度
      * 关闭窗口           → 等价于按 Enter, 误关不会中断批处理
    """
    burst_regions = burst_regions or []
    nsamp, nchan  = stokes_I.shape

    title_review = (
        "Enter: accept | x: no burst | drag: redraw\n"
        "right-click: undo drawn box | q/Esc: quit"
    )
    title_draw = (
        "Drag: add box | right-click: undo | x: no burst\nEnter: finish | q/Esc: quit"
    )
    showing_model = bool(burst_regions)

    display_I, display_freq, display_time_reso = prepare_calibration_display(
        stokes_I,
        freq,
        time_reso,
        time_factor = time_factor,
        freq_factor = freq_factor,
    )
    reference_image = None
    if reference_image_path is not None:
        try:
            reference_image = plt.imread(reference_image_path)
        except (OSError, ValueError) as exc:
            print(f"  [警告] 无法读取参考图 {reference_image_path}: {exc}")

    # 有参考图时只横向扩展窗口：左侧交互面板保持约 6×6 英寸，右侧显示
    # 只读 JPG。缺少参考图时使用 6×6 英寸双面板布局。
    if reference_image is None:
        fig = plt.figure(figsize=(6, 6), dpi=110)
        ax_prof, ax_spec = _render_two_panel(
            fig, display_I, display_freq, display_time_reso, interpolation="bilinear"
        )
    else:
        # 嵌套 GridSpec 交给 constrained layout 排版；对这种布局调用
        # tight_layout 会产生兼容性警告，并可能挤压右侧参考图。
        fig = plt.figure(
            figsize            = REFERENCE_REVIEW_FIGSIZE,
            dpi                = 110,
            constrained_layout = True,
        )
        outer = fig.add_gridspec(1, 2, width_ratios=(1.08, 0.92), wspace=0.08)
        ax_prof, ax_spec = _render_two_panel(
            fig,
            display_I,
            display_freq,
            display_time_reso,
            interpolation = "bilinear",
            subplot_spec  = outer[0],
        )
        ax_reference = fig.add_subplot(outer[1])
        ax_reference.imshow(reference_image)
        ax_reference.set_axis_off()
        ax_reference.set_title(
            "Calibration reference\n" + os.path.basename(reference_image_path),
            fontsize = 8,
            pad      = 6,
        )
    # title 挂在上面板, 才会出现在图窗顶端而不是两面板之间.
    ax_prof.set_title(title_review if showing_model else title_draw, fontsize=10, pad=6)

    # 模型框的 (rect, span) artist 列表; 第一次拖拽时整体清掉.
    model_artists = (
        add_region_patches(
            ax_prof,
            ax_spec,
            burst_regions,
            freq,
            time_reso,
            nchan,
            label_conf = False,
            linewidth  = 1.5,
        )
        if showing_model
        else []
    )

    # 可变状态放进 dict，方便回调修改；每个用户框同时保存坐标和两个 artist。
    state: _ReviewState = {
        # 三种结束指令依次表示接受当前框、确认无爆发、退出整批处理。
        "command": None,
        "showing_model": showing_model,
        # 每项同时保存原始坐标、动态谱矩形和时间轮廓阴影，便于成组撤销。
        "user_boxes": [],
    }

    def on_select(eclick, erelease):
        """RectangleSelector 回调: 一次拖拽完成 → 累计一个用户框并实时回显."""
        xlim = ax_spec.get_xlim()
        ylim = ax_spec.get_ylim()

        def clamp_event_xy(event):
            """拖拽到坐标轴外时贴到最近边缘, 方便直接框到全边界。"""
            if event.xdata is None and event.ydata is None:
                return None
            if event.xdata is None:
                x = xlim[0] if event.x < ax_spec.bbox.x0 else xlim[1]
            else:
                x = event.xdata
            if event.ydata is None:
                y = ylim[0] if event.y < ax_spec.bbox.y0 else ylim[1]
            else:
                y = event.ydata
            return (
                float(np.clip(x, min(xlim), max(xlim))),
                float(np.clip(y, min(ylim), max(ylim))),
            )

        p0 = clamp_event_xy(eclick)
        p1 = clamp_event_xy(erelease)
        if p0 is None or p1 is None:
            return
        # 第一次拖拽: 清掉模型框 (谱面板 Rectangle + profile axvspan), 切到手动重画.
        if state["showing_model"]:
            for rect, span in model_artists:
                rect.remove()
                span.remove()
            state["showing_model"] = False
            ax_prof.set_title(title_draw, fontsize=10, pad=6)
        x0, x1 = sorted([p0[0], p1[0]])
        y0, y1 = sorted([p0[1], p1[1]])
        # 立刻回显: 黄色虚线框 + profile gold 半透明高亮, 跟模型的 lime/steelblue 区分.
        rect, span = _draw_burst_box(
            ax_prof, ax_spec, x0, x1, y0, y1, edge="yellow", face="gold", lw=1.5
        )
        state["user_boxes"].append(((x0, y0, x1, y1), rect, span))
        fig.canvas.draw_idle()

    def on_mouse_press(event):
        """右键 = 撤销最近一次画的用户框 (LIFO). 用户栈为空 / 模型框状态时静默忽略.

        button==3 是 matplotlib 对鼠标右键的统一编号 (跨平台). 左键的拖拽走
        RectangleSelector 自己的逻辑 (button=[1] 过滤), 不会进这里.
        """
        if event.button != 3 or not state["user_boxes"]:
            return
        _, rect, span = state["user_boxes"].pop()
        rect.remove()
        span.remove()
        fig.canvas.draw_idle()

    def on_key(event):
        """处理复核窗口的快捷键，并结束当前 Matplotlib 事件循环。

        Enter 接受当前区域，X 明确记录为空，Q/Escape 请求退出整批流程。
        回调只写入 ``state``；最终如何保存由外层函数统一决定。
        """
        key = (event.key or "").lower()
        if key in ("enter", "return"):
            state["command"] = "accept"
            fig.canvas.stop_event_loop()
        elif key == "x":
            state["command"] = "empty"
            fig.canvas.stop_event_loop()
        elif key in ("q", "escape"):
            state["command"] = "quit"
            fig.canvas.stop_event_loop()

    def on_close(_event):
        """把直接关闭窗口视为接受当前结果，避免误关导致整批任务中断。"""
        if state["command"] is None:
            state["command"] = "accept"
            fig.canvas.stop_event_loop()

    _selector = RectangleSelector(
        ax_spec,
        on_select,
        useblit     = True,
        button      = MouseButton.LEFT,
        minspanx    = 5,
        minspany    = 5,
        spancoords  = "pixels",
        interactive = False,
    )
    cid_key   = fig.canvas.mpl_connect("key_press_event", on_key)
    cid_close = fig.canvas.mpl_connect("close_event", on_close)
    cid_mouse = fig.canvas.mpl_connect("button_press_event", on_mouse_press)

    if reference_image is None:
        # 双面板共用紧凑间距。
        fig.tight_layout(pad=0.8)
        fig.subplots_adjust(hspace=0)
    plt.show(block=False)
    fig.canvas.draw_idle()
    _raise_window(fig)
    plt.pause(0.2)

    if showing_model:
        print(
            "  图窗内按 Enter 接受模型框, 按 x 标为无爆发, 鼠标左键拖拽即重画 (右键撤销), q/Esc 退出。"
        )
    else:
        print(
            "  在图窗中拖拽鼠标左键画爆发框, 按 x 标为无爆发, 右键撤销最近一框, 画完按 Enter, q/Esc 退出。"
        )

    try:
        fig.canvas.start_event_loop(timeout=0)
    finally:
        fig.canvas.mpl_disconnect(cid_key)
        fig.canvas.mpl_disconnect(cid_close)
        fig.canvas.mpl_disconnect(cid_mouse)

    plt.close(fig)
    if state["command"] == "quit":
        return None
    if state["command"] == "empty":
        return []

    # 一次都没拖拽 → 接受模型推理结果 (手动模式下 burst_regions 为空, 也合法)
    if state["showing_model"]:
        return burst_regions
    # 用户重画过 → 用拖拽得到的矩形 (允许零框, 表示该文件没有真实爆发)
    return [
        bbox_to_region(*box, freq, time_reso, nsamp, nchan)
        for box, _, _ in state["user_boxes"]
    ]


def detect_one_file(
    h5_path,
    model,
    conf=0.25,
    mode="auto",
    plot_dir=None,
    rfi_fft=False,
    max_horizontal_aspect=DEFAULT_MAX_HORIZONTAL_ASPECT,
):
    """对一个定标后 h5 文件做爆发检测。

    参数
    ----------
    h5_path : str
        *_cal.h5 文件路径。
    model : DetectionModel or None
        manual 模式下可传 None.
    conf : float
        置信度阈值。
    mode : str
        'auto'(YOLO 全自动) / 'semi-auto'(YOLO + 人工审查) / 'manual'(纯手工标记).
    plot_dir : str or None
        若不为 None，保存检测诊断图到该目录。
    rfi_fft : bool
        检测确认后写入 H5 的 RFI 是否使用 FFT 方法; 默认使用与
        burst_analysis.py 相同的熵方法。
    max_horizontal_aspect : float
        模型框允许的最大宽高比；重叠框始终优先保留面积最大的框。

    长数据切 tile: 当 nsamp_save 经过"清晰下采样"后还宽于 512 时, 把图按
    时间轴每 512 列切一片送 YOLO 推理. 检测下采样倍率默认取 calibration
    阶段画图用的 plot_down_time / down_time, 与目视一致.

    返回
    -------
    result : dict or None
        包含 'bursts'（区域列表）和 'has_burst'（是否检测到爆发）；用户按
        q/Esc 时返回 None。
    """
    with h5py.File(h5_path, "r") as f:
        data_dataset = f["data"]
        freq_dataset = f["freq"]
        if not isinstance(data_dataset, h5py.Dataset):
            raise TypeError(f"H5 'data' is not a dataset: {h5_path}")
        if not isinstance(freq_dataset, h5py.Dataset):
            raise TypeError(f"H5 'freq' is not a dataset: {h5_path}")
        # 轴顺序为 (I/Q/U/V, 时间采样点, 频率通道)
        iquv      = np.asarray(data_dataset[...])
        # 一维频率轴，长度等于频率通道数
        freq      = np.asarray(freq_dataset[...])
        time_reso = float(np.asarray(f.attrs["time_reso"]).item())
        save_dt   = int(f.attrs.get("down_time", 1))
        plot_dt   = int(f.attrs.get("plot_down_time", save_dt))
        save_df   = int(f.attrs.get("down_freq", 1))
        plot_df   = int(f.attrs.get("plot_down_freq", save_df))
        npol      = int(f.attrs.get("npol", 4))

    stokes_I         = iquv[0]  # Stokes I，轴顺序为（时间采样点，频率通道）
    nsamp, nchan     = stokes_I.shape
    plot_time_factor = max(1, plot_dt // save_dt)
    plot_freq_factor = max(1, plot_df // save_df)
    reference_image_path = (
        _find_reference_jpg(h5_path) if mode in ("manual", "semi-auto") else None
    )

    if mode == "manual":
        burst_regions = review_interactive(
            stokes_I,
            freq,
            time_reso,
            time_factor          = plot_time_factor,
            freq_factor          = plot_freq_factor,
            reference_image_path = reference_image_path,
        )
    else:
        # auto / semi-auto: YOLO 推理.
        # 检测时间下采样跟 calibration 画图倍率一致 (像素 → 保存采样点的换算)
        tiles, offsets, time_factor, freq_factor = prepare_image_tiles(
            stokes_I, target_size=512, time_factor=plot_time_factor
        )

        if len(tiles) > 1:
            print(
                f"    长数据: 分 {len(tiles)} 个 tile 推理 "
                f"(time_factor={time_factor}, freq_factor={freq_factor})"
            )

        tile_results = []
        for tile, offset in zip(tiles, offsets, strict=True):
            scores, boxes = predict_single(
                model, tile, conf=conf, max_horizontal_aspect=max_horizontal_aspect
            )
            tile_results.append((boxes, scores, offset))
        burst_regions = boxes_to_regions_tiled(
            tile_results, time_factor, freq_factor, nsamp, nchan
        )

    # semi-auto: 把 YOLO 结果交给用户审查 / 修改
    if mode == "semi-auto":
        burst_regions = review_interactive(
            stokes_I,
            freq,
            time_reso,
            burst_regions,
            time_factor          = plot_time_factor,
            freq_factor          = plot_freq_factor,
            reference_image_path = reference_image_path,
        )
    if burst_regions is None:
        return None

    fname = os.path.basename(h5_path)
    print(f"  [{fname}] 检测到 {len(burst_regions)} 个爆发")

    rfi_channel, rfi_fraction, plot_I = write_detection_results(
        h5_path,
        iquv,
        burst_regions,
        rfi_fft = rfi_fft,
        npol    = npol,
    )
    print(
        f"  [{fname}] 检测后 RFI: "
        f"{int(np.sum(rfi_channel))} 通道, {rfi_fraction * 100:.1f}% mask"
    )

    if plot_dir is not None:
        os.makedirs(plot_dir, exist_ok=True)
        plot_path = os.path.join(plot_dir, os.path.splitext(fname)[0] + "_det.png")
        plot_detection(plot_I, freq, time_reso, burst_regions, plot_path)

    # H5 中已写入 attrs['bursts'] 和检测后 RFI; detections.json 只负责断点续跑。
    return {
        "bursts": burst_regions,
        "has_burst": len(burst_regions) > 0,
    }


def main(argv=None):
    """执行检测并逐文件保存可验证的恢复记录。"""
    parser = argparse.ArgumentParser(description="YOLO 爆发检测")
    parser.add_argument("--cal-dir", default="./cal/", help="定标 h5 文件目录")
    parser.add_argument(
        "--model-path", default=str(DEFAULT_DETECTOR_MODEL), help="YOLO 权重文件路径"
    )
    parser.add_argument("--model-name", default="yolo11n", help="YOLO 模型配置名")
    parser.add_argument(
        "--output-dir", default=None, help="输出目录；默认写到 <cal-dir>/detections"
    )
    parser.add_argument("--conf", default=0.25, type=float, help="置信度阈值")
    parser.add_argument(
        "--max-horizontal-aspect",
        default = DEFAULT_MAX_HORIZONTAL_ASPECT,
        type    = float,
        help    = "过滤 width/height 超过该值的横向模型框",
    )
    parser.add_argument(
        "--mode",
        default = "semi-auto",
        choices = ["auto", "semi-auto", "manual"],
        help    = "auto=全自动; semi-auto=YOLO+人工审查（默认）; manual=纯手工标记",
    )
    parser.add_argument(
        "--max-files", default=None, type=int, help="最多处理多少个文件（调试用）"
    )
    parser.add_argument(
        "--rfi-fft", action="store_true", help="检测确认后写入 H5 的 RFI 改用 FFT 法"
    )
    args = parser.parse_args(argv)
    if args.max_horizontal_aspect <= 0:
        parser.error("--max-horizontal-aspect 必须大于 0")
    if args.output_dir is None:
        args.output_dir = os.path.join(args.cal_dir, "detections")

    if args.mode == "auto":
        plt.switch_backend("Agg")

    # manual 模式不需要 YOLO 模型
    model = (
        None
        if args.mode == "manual"
        else load_yolo_model(args.model_path, args.model_name)
    )

    # 查找定标 h5 文件
    h5_files = sorted(
        glob.glob(os.path.join(args.cal_dir, "**", "*_cal.h5"), recursive=True)
    )
    if args.max_files is not None:
        h5_files = h5_files[: args.max_files]
    if not h5_files:
        print(f"未找到 *_cal.h5 文件: {args.cal_dir}")
        exit()
    print(f"找到 {len(h5_files)} 个定标文件")

    # 逐文件检测 (支持断点续标)
    os.makedirs(args.output_dir, exist_ok=True)
    plot_dir = os.path.join(args.output_dir, "plots")
    det_path = os.path.join(args.output_dir, "detections.json")

    # 文件内容与配置共同决定记录是否仍有效。空 burst 列表同样可以完成复核。
    config, config_signature = detection_configuration(
        args.model_path if args.mode != "manual" else None,
        args.model_name, args.conf, args.rfi_fft, args.max_horizontal_aspect,
    )
    detections = {}
    if os.path.exists(det_path):
        with open(det_path) as f:
            detections = json.load(f)
        print(f"  已载入 {len(detections)} 条历史记录，将核对 H5 和检测配置")

    quit_requested = False
    verified_keys = set()
    for h5_path in h5_files:
        fname      = os.path.basename(h5_path)
        record_key = os.path.relpath(h5_path, args.cal_dir).replace(os.sep, "/")
        expected_plot = os.path.join(plot_dir, os.path.splitext(fname)[0] + "_det.png")
        if (
            detection_record_is_current(h5_path, detections.get(record_key), config_signature)
            and os.path.isfile(expected_plot)
        ):
            verified_keys.add(record_key)
            print(f"  [{fname}] 跳过 (当前 H5、标注和配置已核验)")
            continue
        if record_key in detections:
            print(f"  [{fname}] 重新检测 (历史记录已失效或缺少版本信息)")
            # 当前文件退出复核时，历史标签也应保持失效状态。
            detections.pop(record_key)
        result = detect_one_file(
            h5_path,
            model,
            conf                  = args.conf,
            mode                  = args.mode,
            plot_dir              = plot_dir,
            rfi_fft               = args.rfi_fft,
            max_horizontal_aspect = args.max_horizontal_aspect,
        )
        if result is None:
            quit_requested = True
            break
        detections[record_key] = detection_record(h5_path, result, config, config_signature)
        verified_keys.add(record_key)
        # 每文件落盘一次, 中途中断 / Ctrl+C 不会丢已经标好的进度
        temp_det_path          = det_path + ".tmp"
        with open(temp_det_path, "w") as f:
            json.dump(detections, f, indent=2)
        os.replace(temp_det_path, det_path)

    n_done = len(verified_keys)
    n_with = sum(
        bool(detections[key]["has_burst"]) for key in verified_keys
    )
    if quit_requested:
        # 当前文件不记为已处理，下次从它继续。
        temp_det_path = det_path + ".tmp"
        with open(temp_det_path, "w") as f:
            json.dump(detections, f, indent=2)
        os.replace(temp_det_path, det_path)
        print(f"\n[退出] 当前进度已保存: {det_path}")
        print(
            f"已处理 {n_done}/{len(h5_files)} 个文件，"
            f"其中 {n_with} 个检测到爆发"
        )
    else:
        print(f"[OK] 检测结果已保存: {det_path}")
        print(f"\n完成: {n_with}/{len(h5_files)} 个文件检测到爆发")

if __name__ == "__main__":
    main()

# fmt: on
