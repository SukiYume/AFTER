# fmt: off

# 爆发分析：对已标注的 *_cal.h5 逐个爆发测量流量性质、DM、RM 和偏振，汇总成一张结果表。
#   1. 读入 IQUV、频率轴和 attrs["bursts"] 中已接受的区域；需要时在已保存的分辨率上再做整数倍下采样。
#   2. 用非 burst 时段估计每个 Stokes、每个通道随时间平滑变化的背景，线性插值跨过 burst 区间后减掉。
#   3. 在减完背景的数据上重新标记 RFI 通道（四路用 I/Q/U/V，两路只用 I），与定标、检测阶段保存的通道掩码取并集。
#      默认只屏蔽整通道，--rfi-pixel-mask 再加上逐像素掩码。
#   4. 每个爆发：流量性质和 DM 用完整的检测框；RM 和偏振只用框内 Stokes I 足够强的时间采样点，两路数据不做。
#   5. 结果逐行汇总，写 burst_results.csv 和 analysis_manifest.json。
# time_reso 在定标阶段已经是下采样后的采样间隔，这里计算 fluence、到达时间和宽度时直接使用。
# 输出：<output-dir> 下的 burst_results.csv 和 analysis_manifest.json；每个 H5 一个子目录，放诊断图、rfi_channels.csv 和 baseline_profile.csv。
# 运行：python -m after.burst_analysis --cal-dir 定标目录 [--output-dir 输出目录] [--rm-min -1000 --rm-max 1000] [--dm-range 5]

import os, glob, json, argparse
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import h5py
from scipy.ndimage import gaussian_filter1d

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns  # noqa: F401  导入时注册 mako 色表
from matplotlib import gridspec

from .burst_dm import analyze_dm
from .burst_pol import RM_CONTRAST_THRESHOLD, analyze_pol, plot_polarization, profile_noise_statistics
from .burst_properties import PROPERTY_FIELDS, calc_burst_properties, invalid_properties
from .rfi import cal_rfi, robust_channel_mask

NO_POLARIZATION_REASON = "输入观测只有 AA/BB 两路，RM 和偏振不可用"


# 偏振没有测量结果时的字段：测量值都是 NaN，保留中心频率、状态和原因，不用 0 冒充测量结果
#   status : invalid（数据不满足条件）、failed（计算出错）或 unavailable（两路数据）
def empty_pol_result(freq, status, reason, rm_min, rm_max):

    finite_freq = np.asarray(freq)[np.isfinite(freq)]

    return {
        "rm"                        : np.nan,
        "rm_err"                    : np.nan,
        "rm_contrast"               : np.nan,
        "rm_significance"           : np.nan,
        "rm_grid_size"              : np.nan,
        "rm_grid_step"              : np.nan,
        "rm_rmsf_fwhm"              : np.nan,
        "rm_grid_samples_per_fwhm"  : np.nan,
        "linear_frac"               : np.nan,
        "linear_frac_err"           : np.nan,
        "circular_frac"             : np.nan,
        "circular_frac_err"         : np.nan,
        "center_freq"               : float(np.mean(finite_freq)) if finite_freq.size else np.nan,
        "pol_status"                : status,
        "pol_error_reason"          : str(reason),
        "rm_status"                 : status,
        "rm_error_reason"           : str(reason),
        "rm_search_min"             : float(rm_min),
        "rm_search_max"             : float(rm_max),
        "rm_contrast_threshold"     : RM_CONTRAST_THRESHOLD,
    }


# 结果表固定在最前面的列；每行另有 RM 时间门和 RFI 的记录列，排在这些列之后
RESULT_COLUMNS = [
    "file_name", "burst_idx", *PROPERTY_FIELDS, "properties_status", "properties_error_reason", "valid_channel_count", "noise_sample_count",
    "dm", "dm_err", "dm_status", "dm_error_reason", *empty_pol_result(np.array([]), "", "", 0, 0).keys(), "bootstrap_seed", "n_boot",
]


# 已确认但无法测量的爆发也保留一行，写明原因；props 给出时用它，否则生成一份无效的流量性质
def invalid_analysis_row(h5_path, index, freq, reason, polarization_available, rm_min, rm_max, props=None):

    return {
        "file_name": os.path.basename(h5_path), "burst_idx": index,
        **(invalid_properties(reason) if props is None else props),
        "dm": np.nan, "dm_err": np.nan, "dm_status": "invalid", "dm_error_reason": reason,
        **empty_pol_result(
            freq, "invalid" if polarization_available else "unavailable",
            reason if polarization_available else NO_POLARIZATION_REASON,
            rm_min, rm_max,
        ),
    }


# 沿 axis 做整数倍的块平均（忽略 NaN），末尾不足一块的部分丢弃；factor 不大于 1 时原样返回
def downsample_mean(arr, axis, factor):

    if factor <= 1: return arr
    n_keep    = (arr.shape[axis] // factor) * factor
    arr       = arr[tuple(slice(0, n_keep) if i == axis else slice(None) for i in range(arr.ndim))]
    new_shape = (*arr.shape[:axis], n_keep // factor, factor, *arr.shape[axis + 1 :])

    return np.nanmean(arr.reshape(new_shape), axis=axis + 1)


# 把通道掩码下采样到 target_size 个通道：一组里有一个坏通道，合并后的通道就是坏的；mask 为 None 时返回全 False
def downsample_channel_mask(mask, factor, target_size):

    if mask is None: return np.zeros(target_size, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if factor <= 1: result = mask[:target_size].copy()
    else: result = np.asarray(mask[: (mask.size // factor) * factor].reshape(-1, factor).any(axis=1), dtype=bool)[:target_size]
    if result.size < target_size: result = np.pad(result, (0, target_size - result.size), constant_values=False)

    return result


# 用脉冲外的采样点估计随时间平滑变化的背景
#   iquv            : (Stokes, 时间, 频率)
#   noise_mask      : (时间,) 的 bool，True 表示脉冲外的采样点，至少两个
#   smooth_fraction : 高斯平滑的 sigma 占总采样点数的比例；0 表示用脉冲外的常数均值
#   return          : 与 iquv 同形的背景
def estimate_background(iquv, noise_mask, smooth_fraction=0.05):

    data     = np.asarray(iquv, dtype=np.float64)
    noise    = np.asarray(noise_mask, dtype=bool)
    fraction = float(smooth_fraction)
    if not np.isfinite(fraction) or fraction < 0: raise ValueError("baseline_smooth_fraction 必须是非负有限数")
    center = np.nanmean(data[:, noise, :], axis=1, keepdims=True)
    if fraction == 0: return np.broadcast_to(center, data.shape).copy()

    # 只对脉冲外的有限采样点做高斯加权平均，再在这些采样点之间线性插值；首尾没有背景采样点的区间沿用最近的估计
    valid      = noise[None, :, None] & np.isfinite(data)
    sigma      = max(1.0, fraction * data.shape[1])
    weights    = gaussian_filter1d(valid.astype(float), sigma, axis=1, mode="nearest")
    values     = gaussian_filter1d(np.where(valid, data - center, 0.0), sigma, axis=1, mode="nearest")
    smooth     = np.divide(values, weights, out=np.zeros_like(values), where=weights > 0)
    background = np.full_like(data, np.nan)
    time_index = np.arange(data.shape[1])
    for stokes in range(data.shape[0]):
        for channel in range(data.shape[2]):
            selected = valid[stokes, :, channel]
            if np.any(selected):
                background[stokes, :, channel] = center[stokes, 0, channel] + np.interp(time_index, time_index[selected], smooth[stokes, selected, channel])
    background += np.nanmean((data - background)[:, noise, :], axis=1, keepdims=True)  # 对齐零点，让脉冲外残差的均值为 0

    return background


# 画总览图：动态谱加时间轮廓，高亮各个爆发的时段
def plot_dynamic_spectrum(stokes_I, freq, time_reso, burst_regions, save_path):

    time_ms = np.arange(stokes_I.shape[0]) * time_reso * 1e3
    fig     = plt.figure(figsize=(5, 5))
    gs      = gridspec.GridSpec(4, 1, hspace=0)
    ax0     = fig.add_subplot(gs[0, 0])
    ax0.step(time_ms, np.nanmean(stokes_I, axis=1), where="mid", color="royalblue", lw=0.8)
    ax0.set_xlim(time_ms[0], time_ms[-1])
    ax0.set_xticks([])
    ax0.set_ylabel("Flux (Jy)")
    for r in burst_regions:
        ax0.axvspan(r["time_start"] * time_reso * 1e3, r["time_end"] * time_reso * 1e3, alpha=0.2, color="steelblue")
    ax1        = fig.add_subplot(gs[1:, 0])
    vmin, vmax = np.nanpercentile(stokes_I, [2, 98])
    ax1.imshow(
        stokes_I.T, aspect="auto", origin="lower", cmap="mako", vmin=vmin, vmax=vmax,
        extent=(float(time_ms[0]), float(time_ms[-1]), float(freq[0]), float(freq[-1])),
    )
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Frequency (MHz)")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


# 在检测框内选出用于 RM 的强 Stokes I 时间采样点。只看 I 的轮廓，不看 Q、U 或 RM 曲线，避免为了某个预期的 RM 去调时间窗
#   stokes_I      : (时间, 频率)
#   freq_index    : (频率,) 的 bool，参与求轮廓的通道
#   noise_mask    : (时间,) 的 bool，噪声采样点
#   burst_region  : 爆发区域字典
#   peak_fraction : 采样点要高于主峰的这个比例
#   min_snr       : 采样点还要高于这么多倍噪声
#   return        : mask 是 (时间,) 的 bool，多峰信号可以不连续；info 是峰值位置、峰值信噪比、噪声、阈值和入选点数
def select_strong_time_samples(stokes_I, freq_index, noise_mask, burst_region, peak_fraction=0.2, min_snr=3.0):

    nsamp = stokes_I.shape[0]
    mask  = np.zeros(nsamp, dtype=bool)
    ts    = max(0, min(nsamp, int(burst_region["time_start"])))
    te    = max(0, min(nsamp, int(burst_region["time_end"])))
    if te <= ts or not np.any(freq_index):
        return mask, {
            "peak_sample": ts, "peak_snr": 0.0,
            "noise_sigma": np.nan, "threshold": np.nan, "sample_count": 0,
        }  # 没有可用的时段或通道时返回空的时间门

    # 轮廓减去噪声均值后用三点三角核轻微平滑，保留同时高于主峰比例和噪声阈值的采样点；一个都没有时只留峰值
    profile                   = np.nanmean(stokes_I[:, freq_index], axis=1)
    noise_center, noise_sigma = profile_noise_statistics(profile, noise_mask)
    region_smooth             = np.convolve(np.nan_to_num(profile - noise_center, nan=0.0), np.array([0.25, 0.5, 0.25]), mode="same")[ts:te]
    peak_sample               = ts + int(np.argmax(region_smooth))
    peak_value                = float(np.max(region_smooth))
    threshold                 = max(float(np.clip(peak_fraction, 0.0, 1.0)) * peak_value, float(min_snr) * noise_sigma)
    mask[ts:te]               = region_smooth >= threshold
    if not np.any(mask): mask[peak_sample] = True

    return mask, {
        "peak_sample": peak_sample, "peak_snr": peak_value / noise_sigma,
        "noise_sigma": noise_sigma, "threshold": threshold, "sample_count": int(np.count_nonzero(mask)),
    }


# 把布尔数组换成左闭右开的连续 True 区间列表 [(start, end)]
def true_runs(mask):

    edges = np.diff(np.pad(np.asarray(mask, dtype=np.int8), (1, 1)))

    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


# 保存 RM 所用时间门和频率通道的诊断图：蓝色是检测框，绿色是入选的时间采样点
def plot_rm_selection(stokes_I, freq, time_reso, burst_region, rm_time_mask, rm_freq_index, save_path):

    time_ms = np.arange(stokes_I.shape[0]) * time_reso * 1e3
    profile = np.nanmean(stokes_I[:, rm_freq_index], axis=1) if np.any(rm_freq_index) else np.nanmean(stokes_I, axis=1)
    fig     = plt.figure(figsize=(6, 5))
    gs      = gridspec.GridSpec(4, 1, hspace=0)
    ax0     = fig.add_subplot(gs[0, 0])
    ax0.step(time_ms, profile, where="mid", color="royalblue", lw=0.8)
    ax0.axvspan(burst_region["time_start"] * time_reso * 1e3, burst_region["time_end"] * time_reso * 1e3, color="steelblue", alpha=0.15, label="detection box")
    for start, end in true_runs(rm_time_mask):
        ax0.axvspan(start * time_reso * 1e3, end * time_reso * 1e3, color="limegreen", alpha=0.35)
    ax0.set_xlim(time_ms[0], time_ms[-1])
    ax0.set_xticks([])
    ax0.set_ylabel("Flux (Jy)")
    ax1        = fig.add_subplot(gs[1:, 0])
    finite     = stokes_I[np.isfinite(stokes_I)]
    vmin, vmax = np.nanpercentile(finite, [2, 98]) if finite.size else (0.0, 1.0)
    ax1.imshow(
        stokes_I.T, aspect="auto", origin="lower", cmap="mako", vmin=vmin, vmax=vmax,
        extent=(float(time_ms[0]), float(time_ms[-1]), float(freq[0]), float(freq[-1])),
    )
    for start, end in true_runs(rm_time_mask):
        ax1.axvspan(start * time_reso * 1e3, end * time_reso * 1e3, color="limegreen", alpha=0.22)
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Frequency (MHz)")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# 分析一个 _cal.h5 中的全部爆发，返回结果行（字典）的列表
#   cal_h5_path              : 已标注的定标 H5
#   output_dir               : 输出根目录，本文件的产物放在以文件名命名的子目录里
#   rfi_fft                  : True 用 FFT 方法标记 RFI 通道，False 用熵方法
#   rfi_channel_only         : True 只屏蔽整通道；False 再加上逐像素掩码
#   rfi_channel_sigma        : 局部稳健通道统计的阈值；后两个参数是它的频率窗口宽度和向两侧扩展的通道数
#   dm_range, dm_step        : DM 搜索范围（±）和步长；dm_snr_threshold 是拟合时压低弱试验 DM 的阈值
#   rm_min, rm_max           : RM 搜索范围
#   rm_peak_fraction         : RM 时间门：采样点要高于主峰的这个比例；设 0 时只按信噪比选
#   rm_min_time_snr          : RM 时间门：采样点还要高于这么多倍噪声
#   rm_freq_min, rm_freq_max : 只用于 RM 的频率边界 (MHz)，不影响流量和 DM
#   strongest_burst_only     : True 时每个文件只分析峰值信噪比最高的区域；噪声时段仍排除文件中的全部区域
#   n_boot, rng              : 流量误差的 bootstrap 次数和随机数发生器
#   target_down_time         : 相对原始数据的目标时间下采样倍率，必须是 H5 已存倍率的整数倍；None 表示用 H5 的分辨率
#   target_down_freq         : 相对原始数据的目标频率下采样倍率，要求同上
#   baseline_smooth_fraction : 背景高斯平滑的 sigma 占总时长的比例
def analyze_one_file(
    cal_h5_path, output_dir,
    rfi_fft=False, rfi_channel_only=True, rfi_channel_sigma=6.0, rfi_channel_window=31, rfi_channel_grow=1,
    dm_range=10.0, dm_step=0.1, dm_snr_threshold=5.0,
    rm_min=-50000, rm_max=50000, rm_peak_fraction=0.2, rm_min_time_snr=3.0,
    rm_freq_min=None, rm_freq_max=None,
    strongest_burst_only=False, n_boot=200, rng=None,
    target_down_time=None, target_down_freq=None, baseline_smooth_fraction=0.05,
):

    # 1. 读入数据和标注。通道掩码只读一维的；手工恢复过标注的 H5 可以没有检测阶段的 burst_rfi_channel
    basename  = os.path.splitext(os.path.basename(cal_h5_path))[0]
    burst_dir = os.path.join(output_dir, basename)
    with h5py.File(cal_h5_path, "r") as f:
        iquv                 = f["data"][...]  # (I/Q/U/V, 时间, 频率)
        freq                 = f["freq"][...]
        attrs                = dict(f.attrs)
        gain                 = f["gain"][...] if "gain" in f else None
        gain_err             = f["gain_err"][...] if "gain_err" in f else None
        stored_cal_channel   = f["rfi_channel"][...] if "rfi_channel" in f else None
        stored_burst_channel = f["burst_rfi_channel"][...] if "burst_rfi_channel" in f else None
    polarization_available = int(attrs["npol"]) == 4
    if "bursts" not in attrs: raise ValueError(f"{basename}: 缺少 attrs['bursts']，请先完成检测或标注恢复")
    burst_regions = json.loads(attrs["bursts"])
    if not isinstance(burst_regions, list): raise ValueError(f"{basename}: attrs['bursts'] 必须是区域列表")
    if not burst_regions:
        print(f"  [{basename}] 无爆发可分析")
        return []
    if not polarization_available: print(f"  [{basename}] npol=2：保留流量/DM 分析，跳过 RM/偏振分析")
    os.makedirs(burst_dir, exist_ok=True)
    time_reso = float(attrs["time_reso"])
    file_mjd  = float(attrs["file_mjd"])
    dm_zero   = float(attrs["dm"])

    # 标注可能是手工恢复的：边界必须是整数，并且落在当前 H5 的范围内，否则说明标注与这个 H5 不匹配
    for region in burst_regions:
        if not isinstance(region, dict) or any(
            not isinstance(region.get(key), int) or isinstance(region.get(key), bool)
            for key in ("time_start", "time_end", "freq_start", "freq_end")
        ):
            raise ValueError(f"{basename}: 检测区域必须包含整数采样及通道边界")
        if not (
            0 <= region["time_start"] < region["time_end"] <= iquv.shape[1]
            and 0 <= region["freq_start"] < region["freq_end"] <= iquv.shape[2]
        ):
            raise ValueError(f"{basename}: 检测区域为空或越界，需复核标注与当前 H5")

    # 2. 额外下采样：在 H5 已有的分辨率上再合并，区域边界和 time_reso 同步换算（起点向下取整，终点向上取整）
    saved_dt, saved_df = int(attrs["down_time"]), int(attrs["down_freq"])
    tgt_dt             = saved_dt if target_down_time is None else int(target_down_time)
    tgt_df             = saved_df if target_down_freq is None else int(target_down_freq)
    if tgt_dt < saved_dt or tgt_df < saved_df:
        raise ValueError(f"target_down_time/freq=({tgt_dt},{tgt_df}) 小于 _cal.h5 已存的 ({saved_dt},{saved_df}); 请重做 calibration 降低保存倍率")
    if tgt_dt % saved_dt != 0 or tgt_df % saved_df != 0:
        raise ValueError(f"target_down_time/freq=({tgt_dt},{tgt_df}) 必须能被 _cal.h5 已存的 ({saved_dt},{saved_df}) 整除")
    extra_dt, extra_df = tgt_dt // saved_dt, tgt_df // saved_df
    if extra_dt > 1 or extra_df > 1: print(f"  [{basename}] 额外下采样 (extra_dt={extra_dt}, extra_df={extra_df})")
    if extra_dt > 1:
        iquv      = downsample_mean(iquv, axis=1, factor=extra_dt)
        time_reso = time_reso * extra_dt
        for r in burst_regions:
            r["time_start"] = min(r["time_start"] // extra_dt, iquv.shape[1])
            r["time_end"]   = min(-(-r["time_end"] // extra_dt), iquv.shape[1])
    if extra_df > 1:
        iquv = downsample_mean(iquv, axis=2, factor=extra_df)
        freq = downsample_mean(freq, axis=0, factor=extra_df)
        if gain is not None: gain = downsample_mean(gain, axis=0, factor=extra_df)
        if gain_err is not None: gain_err = downsample_mean(gain_err, axis=0, factor=extra_df)
        for r in burst_regions:
            r["freq_start"] = min(r["freq_start"] // extra_df, iquv.shape[2])
            r["freq_end"]   = min(-(-r["freq_end"] // extra_df), iquv.shape[2])
    stored_cal_channel   = downsample_channel_mask(stored_cal_channel, extra_df, iquv.shape[2])
    stored_burst_channel = downsample_channel_mask(stored_burst_channel, extra_df, iquv.shape[2])
    n_empty              = sum(r["time_end"] <= r["time_start"] or r["freq_end"] <= r["freq_start"] for r in burst_regions)
    if n_empty: raise ValueError(f"{basename}: 目标下采样使 {n_empty} 个爆发区间为空，请使用更细的分析分辨率")
    nsamp, nchan = iquv.shape[1:]

    # 3. 噪声采样点是全部爆发之外的时段；少于 2 个时每个爆发各留一行无效结果
    noise_mask = np.ones(nsamp, dtype=bool)
    for r in burst_regions: noise_mask[r["time_start"] : r["time_end"]] = False
    if np.count_nonzero(noise_mask) < 2:
        reason = "已接受的爆发区域之外，背景采样点少于 2"
        print(f"  [{basename}] 数据无效: {reason}")
        return [
            invalid_analysis_row(
                cal_h5_path, i, freq, reason,
                polarization_available, rm_min, rm_max,
                invalid_properties(reason, noise_sample_count=np.count_nonzero(noise_mask)),
            )
            for i in range(len(burst_regions))
        ]

    # 4. 减背景。先减背景再找 RFI，通道之间固定的基线结构就不会影响 RFI 通道的判断
    baseline = estimate_background(iquv, noise_mask, baseline_smooth_fraction)
    iquv     = iquv - baseline

    # 5. 重新标记 RFI：参与分析的任何一个 Stokes 显示持续污染，就屏蔽整个通道；再并上定标和检测阶段保存的通道掩码
    rfi_stokes                = iquv if polarization_available else iquv[:1]
    cal_channels, pixel_masks = zip(*(cal_rfi(plane, noise_mask, down_time=1, down_freq=1, fft=rfi_fft) for plane in rfi_stokes))
    recalculated_channel      = np.logical_or.reduce(cal_channels)
    robust_channel            = robust_channel_mask(rfi_stokes, noise_mask, sigma=rfi_channel_sigma, local_window=rfi_channel_window, grow=rfi_channel_grow)
    rfi_channel               = stored_cal_channel | stored_burst_channel | recalculated_channel | robust_channel
    rfi_mask                  = np.zeros_like(pixel_masks[0], dtype=bool)
    if not rfi_channel_only: rfi_mask |= np.logical_or.reduce(pixel_masks)
    rfi_mask[:, rfi_channel]  = True
    print(
        f"  [{basename}] RFI 模式: {'仅通道级' if rfi_channel_only else '通道级 + 像素级'}; "
        f"坏通道 {np.count_nonzero(rfi_channel)}/{rfi_channel.size} "
        f"(cal={np.count_nonzero(stored_cal_channel)}, detect={np.count_nonzero(stored_burst_channel)}, "
        f"重算={np.count_nonzero(recalculated_channel)}, 增强={np.count_nonzero(robust_channel)}), "
        f"总掩码像素 {np.count_nonzero(rfi_mask)}/{rfi_mask.size}"
    )
    pd.DataFrame({
        "channel_index"           : np.arange(freq.size),
        "frequency_mhz"           : freq,
        "stored_calibration"      : stored_cal_channel,
        "stored_detection"        : stored_burst_channel,
        "recalculated_all_stokes" : recalculated_channel,
        "robust_local_statistics" : robust_channel,
        "final_channel_mask"      : rfi_channel,
    }).to_csv(os.path.join(burst_dir, "rfi_channels.csv"), index=False)
    for s in iquv: s[rfi_mask] = np.nan  # 四个 Stokes 用同一张掩码
    I, Q, U, V = iquv

    # 6. 保存 Stokes I 的背景和残差轮廓，画总览图；两者共用同一张掩码，像素级掩码打开时也能保持 raw = background + residual
    background_profile = np.nanmean(np.where(rfi_mask, np.nan, baseline[0]), axis=1)
    residual_profile   = np.nanmean(I, axis=1)
    pd.DataFrame({
        "time_s"              : np.arange(nsamp) * time_reso,
        "background_sample"   : noise_mask,
        "raw_stokes_i"        : background_profile + residual_profile,
        "smooth_background_i" : background_profile,
        "residual_stokes_i"   : residual_profile,
    }).to_csv(os.path.join(burst_dir, "baseline_profile.csv"), index=False)
    plot_dynamic_spectrum(I, freq, time_reso, burst_regions, os.path.join(burst_dir, "dynamic_spectrum.png"))

    # 7. strongest_burst_only：按 RM 时间门的峰值信噪比只留最强的一个区域
    usable_chan     = ~np.all(np.isnan(I), axis=0)  # 至少有一个时间点不是 NaN 的通道；全是 NaN 的通道不参与频率方向的计算
    channel_index   = np.arange(nchan)
    indexed_regions = list(enumerate(burst_regions))
    if strongest_burst_only and len(indexed_regions) > 1:
        scored = []
        for original_idx, candidate in indexed_regions:
            candidate_freq = (channel_index >= candidate["freq_start"]) & (channel_index < candidate["freq_end"]) & usable_chan
            scored.append((
                select_strong_time_samples(
                    I, candidate_freq, noise_mask, candidate,
                    peak_fraction=rm_peak_fraction, min_snr=rm_min_time_snr,
                )[1]["peak_snr"],
                original_idx, candidate,
            ))
        _, keep_idx, keep_region = max(scored, key=lambda item: item[0])
        indexed_regions          = [(keep_idx, keep_region)]
        print(f"  [{basename}] strongest-burst-only: 保留爆发 {keep_idx}, 文件内原有 {len(burst_regions)} 个区域")

    # 8. 逐个爆发分析
    results           = []
    PAV_ALL, PAE_ALL  = [], []  # 各爆发的 PA 及误差，只在自己的时间窗内有值，合并图用
    last_pol_profiles = None    # 最后一个偏振分析成功的爆发的 (profile_I, profile_L, profile_V)，合并图用
    for bi, region in indexed_regions:
        print(f"  [{basename}] 分析爆发 {bi}...")

        # 8.1 流量性质：有效通道是检测框内的非 RFI 通道；数据不满足测量条件时留一行带原因的无效结果，后面的测量跳过
        freq_index = (channel_index >= region["freq_start"]) & (channel_index < region["freq_end"]) & usable_chan
        props      = calc_burst_properties(
            I, freq, time_reso, file_mjd,
            region, noise_mask, rfi_mask, freq_index,
            gain=gain, gain_err=gain_err, n_boot=n_boot, rng=rng,
        )
        if props["properties_status"] != "ok":
            results.append(invalid_analysis_row(cal_h5_path, bi, freq, props["properties_error_reason"], polarization_available, rm_min, rm_max, props))
            print(f"    基本物理量无效: {props['properties_error_reason']}")
            continue

        # 8.2 RM 用的通道和时间采样点：通道可以再限定频率范围，时间只取 I 轮廓中足够强的采样点
        rm_freq_index = np.zeros(nchan, dtype=bool)
        rm_time_mask  = np.zeros(nsamp, dtype=bool)
        rm_time_info  = {"peak_snr": np.nan}
        if polarization_available:
            rm_freq_index = freq_index.copy()
            if rm_freq_min is not None: rm_freq_index &= freq >= float(rm_freq_min)
            if rm_freq_max is not None: rm_freq_index &= freq <= float(rm_freq_max)
            rm_time_mask, rm_time_info = select_strong_time_samples(
                I, rm_freq_index, noise_mask, region,
                peak_fraction=rm_peak_fraction, min_snr=rm_min_time_snr,
            )
        rm_indices = np.flatnonzero(rm_time_mask)
        if polarization_available:
            print(
                f"    RM 时间采样: {rm_indices.tolist()} ({rm_indices.size} 点, peak S/N={rm_time_info['peak_snr']:.1f}); "
                f"有效频率通道 {np.count_nonzero(rm_freq_index)}"
            )
            plot_rm_selection(I, freq, time_reso, region, rm_time_mask, rm_freq_index, os.path.join(burst_dir, f"burst{bi}_rm_window.png"))

        # 8.3 DM 精化
        dm_out = analyze_dm(I, freq, time_reso, dm_zero, region, burst_dir, bi, dm_range=dm_range, dm_step=dm_step, snr_threshold=dm_snr_threshold)

        # 8.4 RM 和偏振：两路数据不可用；时间门为空或通道少于 2 个时数据无效；计算出错时记为失败，分析继续
        pa_arrays = None
        if not polarization_available:
            pol_out = empty_pol_result(freq, "unavailable", NO_POLARIZATION_REASON, rm_min, rm_max)
        elif not rm_indices.size or np.count_nonzero(rm_freq_index) < 2:
            pol_out = empty_pol_result(freq, "invalid", "RM 强时间样本为空或有效频率通道少于 2", rm_min, rm_max)
        else:
            try:
                pol_out, pa_arrays = analyze_pol(
                    I, Q, U, V, freq, time_reso,
                    rm_time_mask, rm_freq_index, noise_mask,
                    burst_dir, bi, rm_min=rm_min, rm_max=rm_max,
                )
                pol_out.update({"pol_status": "ok", "pol_error_reason": ""})
            except Exception as e:
                print(f"    偏振分析失败: {e}")
                pol_out = empty_pol_result(freq, "failed", f"{type(e).__name__}: {e}", rm_min, rm_max)
        if pa_arrays is not None:
            PAV_ALL.append(pa_arrays["PAV"])
            PAE_ALL.append(pa_arrays["PAE"])
            last_pol_profiles = (pa_arrays["profile_I"], pa_arrays["profile_L"], pa_arrays["profile_V"])

        # 8.5 汇总成一行
        results.append({
            "file_name"              : os.path.basename(cal_h5_path),
            "burst_idx"              : bi,
            "rm_time_indices"        : ";".join(str(int(i)) for i in rm_indices),
            "rm_time_sample_count"   : int(rm_indices.size),
            "rm_time_start_ms"       : float(rm_indices[0] * time_reso * 1e3) if rm_indices.size else np.nan,
            "rm_time_end_ms"         : float((rm_indices[-1] + 1) * time_reso * 1e3) if rm_indices.size else np.nan,
            "rm_time_peak_snr"       : float(rm_time_info["peak_snr"]),
            "rm_peak_fraction"       : float(rm_peak_fraction),
            "rm_min_time_snr"        : float(rm_min_time_snr),
            "rm_freq_channel_count"  : int(np.count_nonzero(rm_freq_index)),
            "rm_freq_low_mhz"        : float(np.min(freq[rm_freq_index])) if np.any(rm_freq_index) else np.nan,
            "rm_freq_high_mhz"       : float(np.max(freq[rm_freq_index])) if np.any(rm_freq_index) else np.nan,
            "rfi_channel_count"      : int(np.count_nonzero(rfi_channel)),
            "rfi_pixel_mask_applied" : bool(not rfi_channel_only),
            **props, **dm_out, **pol_out,
        })

    # 9. 跨爆发的合并偏振图：各爆发的 PA 拼在一条时间轴上，轮廓用最后一个成功的爆发的
    if PAV_ALL:
        PAV_comb = np.full_like(PAV_ALL[0], np.nan)
        PAE_comb = np.full_like(PAE_ALL[0], np.nan)
        for pav_i, pae_i in zip(PAV_ALL, PAE_ALL):
            ok           = ~np.isnan(pav_i)
            PAV_comb[ok] = pav_i[ok]
            PAE_comb[ok] = pae_i[ok]
        plot_polarization(
            np.arange(nsamp, dtype=np.float64), PAV_comb, PAE_comb, *last_pol_profiles,
            I, freq, time_reso,
            os.path.join(burst_dir, "combined_polarization.pdf"), fmt="pdf",
        )
    print(f"  [{basename}] 共分析 {len(results)} 个爆发")

    return results


# 把运行清单写成 JSON：先写临时文件再改名
def write_manifest(path, manifest):

    path.with_name(path.name + ".tmp").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(path.with_name(path.name + ".tmp"), path)


if __name__ == "__main__":

    # 1. 命令行参数
    parser = argparse.ArgumentParser(description="爆发分析流水线")
    parser.add_argument("--cal-dir", default="./cal/", help="定标 h5 目录，递归查找 *_cal.h5")
    parser.add_argument("--output-dir", default=None, help="输出目录；默认写到 <cal-dir>/analysis")
    parser.add_argument("--rfi-fft", action="store_true", help="RFI 改用 FFT 法；默认用熵法")
    parser.add_argument("--rfi-pixel-mask", action="store_true", help="在通道级 RFI 之外再应用逐像素掩码；默认只屏蔽整通道")
    parser.add_argument("--rfi-channel-sigma", default=6.0, type=float, help="局部鲁棒通道 RFI 阈值 (默认 6)")
    parser.add_argument("--rfi-channel-window", default=31, type=int, help="局部通道统计的频率窗口 (默认 31)")
    parser.add_argument("--rfi-channel-grow", default=1, type=int, help="坏通道向两侧扩展的频道数 (默认 1)")
    parser.add_argument("--dm-range", default=10.0, type=float, help="DM 搜索范围：以 H5 中的参考 DM 为中心 ±dm-range")
    parser.add_argument("--dm-step", default=0.1, type=float, help="DM 搜索步长")
    parser.add_argument("--dm-snr-threshold", default=5.0, type=float, help="DM 拟合中压低弱试验 DM 的信噪比阈值")
    parser.add_argument("--rm-min", default=-50000, type=float, help="RM 下限；网格步长由有效 lambda^2 覆盖自动计算")
    parser.add_argument("--rm-max", default=50000, type=float, help="RM 上限；网格步长由有效 lambda^2 覆盖自动计算")
    parser.add_argument("--rm-peak-fraction", default=0.2, type=float, help="RM 时间门的主峰分数阈值 (默认 0.2)")
    parser.add_argument("--rm-min-time-snr", default=3.0, type=float, help="RM 时间门的最低 I 轮廓 S/N (默认 3)")
    parser.add_argument("--rm-freq-min", default=None, type=float, help="RM 专用最低频率 MHz (默认使用检测框下限)")
    parser.add_argument("--rm-freq-max", default=None, type=float, help="RM 专用最高频率 MHz (默认使用检测框上限)")
    parser.add_argument("--strongest-burst-only", action="store_true", help="每个 H5 只分析峰值 S/N 最高的检测区域")
    parser.add_argument("--n-boot", default=200, type=int, help="Bootstrap 次数")
    parser.add_argument("--seed", default=42, type=int, help="Bootstrap 随机种子")
    parser.add_argument("--baseline-smooth-fraction", default=0.05, type=float, help="时间背景高斯 sigma 占总时长的比例 (默认 0.05；0 使用常数均值)")
    parser.add_argument("--target-down-time", default=None, type=int, help="相对原始数据的目标时间下采样倍率, 必须是 _cal.h5 已存倍率的整数倍")
    parser.add_argument("--target-down-freq", default=None, type=int, help="相对原始数据的目标频率下采样倍率, 必须是 _cal.h5 已存倍率的整数倍")
    args       = parser.parse_args()
    output_dir = args.output_dir or os.path.join(args.cal_dir, "analysis")
    parameters = {  # 传给 analyze_one_file 的参数，同时记进运行清单
        "rfi_fft": args.rfi_fft, "rfi_channel_only": not args.rfi_pixel_mask,
        "rfi_channel_sigma": args.rfi_channel_sigma, "rfi_channel_window": args.rfi_channel_window, "rfi_channel_grow": args.rfi_channel_grow,
        "dm_range": args.dm_range, "dm_step": args.dm_step, "dm_snr_threshold": args.dm_snr_threshold,
        "rm_min": args.rm_min, "rm_max": args.rm_max, "rm_peak_fraction": args.rm_peak_fraction, "rm_min_time_snr": args.rm_min_time_snr,
        "rm_freq_min": args.rm_freq_min, "rm_freq_max": args.rm_freq_max, "strongest_burst_only": args.strongest_burst_only, "n_boot": args.n_boot,
        "target_down_time": args.target_down_time, "target_down_freq": args.target_down_freq, "baseline_smooth_fraction": args.baseline_smooth_fraction,
    }

    # 2. 开始新一轮分析：清单状态记为 running，旧的结果表换成只有表头的空表；之后失败或没有爆发，都由这一轮的清单说明
    os.makedirs(output_dir, exist_ok=True)
    csv_path      = Path(output_dir) / "burst_results.csv"
    manifest_path = Path(output_dir) / "analysis_manifest.json"
    manifest      = {
        "status"          : "running",
        "started_at"      : datetime.now(timezone.utc).isoformat(),
        "cal_dir"         : str(Path(args.cal_dir).resolve()),
        "output_dir"      : str(Path(output_dir).resolve()),
        "parameters"      : {**parameters, "seed": int(args.seed)},
        "files"           : [],
        "baseline_method" : "off_burst_gaussian_time" if args.baseline_smooth_fraction > 0 else "off_burst_channel_mean",
    }
    write_manifest(manifest_path, manifest)
    pd.DataFrame(columns=RESULT_COLUMNS).to_csv(str(csv_path) + ".tmp", index=False)
    os.replace(str(csv_path) + ".tmp", csv_path)

    # 3. 逐个文件分析，每完成一个文件更新一次清单；出错时把清单记为 failed 再报错
    all_results = []
    rng         = np.random.default_rng(args.seed)
    try:
        h5_files = sorted(glob.glob(os.path.join(args.cal_dir, "**", "*_cal.h5"), recursive=True))
        if not h5_files: raise FileNotFoundError(f"未找到 _cal.h5: {args.cal_dir}")
        for h5_path in h5_files:
            entry = {"path": str(Path(h5_path).expanduser().resolve())}
            manifest["files"].append(entry)
            file_results = analyze_one_file(h5_path, output_dir, **parameters, rng=rng)
            for row in file_results: row.update(bootstrap_seed=int(args.seed), n_boot=int(args.n_boot))
            all_results.extend(file_results)
            with h5py.File(h5_path, "r") as f:
                entry["accepted_regions"] = len(json.loads(f.attrs["bursts"]))
            entry["analysis_rows"] = len(file_results)
            write_manifest(manifest_path, manifest)

        # 4. 写结果表：固定的列在前，其余的记录列在后；全部文件都是空标注时只有表头，清单状态是 no_bursts
        df = pd.DataFrame(all_results) if all_results else pd.DataFrame(columns=RESULT_COLUMNS)
        df = df.reindex(columns=list(dict.fromkeys([*RESULT_COLUMNS, *df.columns])))
        df.to_csv(str(csv_path) + ".tmp", index=False)
        os.replace(str(csv_path) + ".tmp", csv_path)
        manifest.update(
            status                    = "completed" if all_results else "no_bursts",
            file_count                = len(h5_files),
            row_count                 = len(df),
            intentionally_empty_files = sum(entry["accepted_regions"] == 0 for entry in manifest["files"]),
            accepted_regions          = sum(entry["accepted_regions"] for entry in manifest["files"]),
            properties_status_counts  = df["properties_status"].value_counts().to_dict(),
            dm_status_counts          = df["dm_status"].value_counts().to_dict(),
            rm_status_counts          = df["rm_status"].value_counts().to_dict(),
            finished_at               = datetime.now(timezone.utc).isoformat(),
        )
        write_manifest(manifest_path, manifest)
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}", finished_at=datetime.now(timezone.utc).isoformat())
        write_manifest(manifest_path, manifest)
        raise

    print(f"\n[OK] 已保存 {len(df)} 个爆发结果: {csv_path}; status={manifest['status']}")
    if not df.empty:
        print("\n汇总:")
        print(f"  爆发总数: {len(df)}")
        print(f"  SNR 范围: {df['snr'].min():.1f} – {df['snr'].max():.1f}")
        print(f"  DM 范围: {df['dm'].min():.3f} – {df['dm'].max():.3f}")

# fmt: on
