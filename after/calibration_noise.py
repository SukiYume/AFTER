# fmt: off

# 噪声管折叠：把 FAST 噪声管 FITS 按周期折叠，得到定标用的 on − off，并画六联诊断图。
#   1. 由名义周期换算出每周期的采样点数，把数据折成 (周期, 相位, 偏振, 频率)。
#   2. 由频率平均后的折叠轮廓自动分出 On、Off 相位，逐通道计算 noise_on − noise_off。
#   3. 四路数据画六联诊断图：A、B 折叠方波，C 分时段稳定性，D 交叉项相位，E 带通，F 差分增益和偏振度。
# 四路偏振按 AABBCRCI 排列，即 AA、BB、Re(AB*)、Im(AB*)。Stokes 转换与 PSRCHIVE 一致：I = AA + BB，Q = AA − BB，U = 2 Re(AB*)，V = 2 Im(AB*)。
# 交叉项相位 phi = atan2(V, U)。这里只检查折叠和单轴定标量，不拟合完整的仪器偏振泄漏。两路 AABB 数据照常折叠 AA、BB 用于流量定标，不画诊断图。
# 折叠和诊断中的 ValueError 表示这个文件里没有可用的噪声管信号，批量定标据此改用同日其他分段的定标文件。
# 输出：fold_noise_cal 返回 (npol, nchan) 的 on − off；诊断图默认是 <FITS 名>_noise_cal_diagnostic.png。
# 运行：python -m after.calibration_noise 噪声管.fits [--output-dir 目录] [--noise-period-s 0.2]

import os, re, argparse, warnings
from pathlib import Path

import numpy as np
from astropy.io import fits

import matplotlib
matplotlib.use("Agg")  # 无界面后端要在导入 pyplot 之前选好
import matplotlib.pyplot as plt

NOISE_CLOCK_NS           = 4096 * 4096 * 12   # 名义 0.2 s 档的实际周期，ns；等于 4096 个 49.152 us 采样
NOISE_CLOCK_NOMINAL_S    = 0.2                # NOISE_CLOCK_NS 对应的名义档位，s；0.1、0.4、1 s 等档位按比例换算
DEFAULT_NOISE_PERIOD_S   = 0.2                # 默认的噪声管名义周期，s；填观测时提交的档位
DEFAULT_SCIENCE_BAND_MHZ = (1050.0, 1450.0)   # 诊断图使用的科学频段，MHz
DIAGNOSTIC_BLOCKS        = 31                 # 分时段稳定性图把全部周期分成的时间块数
CHANNEL_CHUNK            = 256                # 逐通道折叠时每次处理的通道数，避免读数 GB 的 FITS 时内存过高
SMOOTHING_CHANNELS       = 31                 # 频率方向滑动中值的窗口宽度，通道数
PHASE_REFERENCE_MHZ      = 1250.0             # 报告交叉项相位的参考频率，MHz
MIN_RESPONSE_FRACTION    = 0.05               # on − off 低于科学频段中值这个比例的通道不参与诊断
MIN_VALID_CHANNELS       = 4                  # 诊断至少需要的可用通道数

BLACK   = "#000000"
BLUE    = "#0072B2"
ORANGE  = "#D55E00"
GREEN   = "#009E73"
MAGENTA = "#CC79A7"


# 把最后一维是 AA、BB、Re(AB*)、Im(AB*) 的数组转成 Stokes I、Q、U、V
def native_to_stokes(native):

    aa, bb, re_ab, im_ab = np.moveaxis(np.asarray(native), -1, 0)

    return np.stack((aa + bb, aa - bb, 2.0 * re_ab, 2.0 * im_ab), axis=-1)


# 折叠一个噪声管 FITS，得到定标用的 on − off 和画诊断图用的折叠轮廓
#   cal_fits_path  : 噪声管 FITS 路径
#   noise_period_s : 噪声管的名义总周期，s；On、Off 的相位和占空比由折叠轮廓自动识别
#   return         : 字典，各项含义见函数末尾
def compute_noise_cal_fold(cal_fits_path, noise_period_s=DEFAULT_NOISE_PERIOD_S):

    path = Path(cal_fits_path).expanduser().resolve()
    with fits.open(path, memmap=True) as hdul:
        header                   = hdul[1].header
        nsub, nsblk, npol, nchan = int(header["NAXIS2"]), int(header["NSBLK"]), int(header["NPOL"]), int(header["NCHAN"])
        time_reso                = float(header["TBIN"])
        if npol not in (2, 4): raise ValueError(f"噪声管 FITS 的 NPOL 必须为 2 或 4，实际为 {npol}")
        raw           = np.asarray(hdul[1].data["DATA"]).reshape(nsub * nsblk, npol, nchan)
        frequency_mhz = np.asarray(hdul[1].data["DAT_FREQ"][0], dtype=float).reshape(-1)

        # 名义周期换成采样点数：实际周期由硬件时钟决定，0.2 s 档对应 4096 个 49.152 us 采样
        period_samples = round(NOISE_CLOCK_NS * (noise_period_s / NOISE_CLOCK_NOMINAL_S) / (time_reso * 1e9))
        if period_samples < 2: raise ValueError(f"由 noise_period_s={noise_period_s}、TBIN={time_reso} 得到的噪声管周期无效：{period_samples} 个采样点")
        n_periods = raw.shape[0] // period_samples
        if n_periods < 1: raise ValueError(f"{path.name} 只有 {raw.shape[0]} 个采样点，短于一个噪声管周期 ({period_samples} 个采样点)")
        periodic = raw[: n_periods * period_samples].reshape(n_periods, period_samples, npol, nchan)

        # 先沿频率平均得到方波轮廓，再由 AA、BB 的平均功率分出 On、Off；On 必须是圆周上连续的一段
        per_period_native = np.mean(periodic, axis=3, dtype=np.float64)           # (周期, 相位, 偏振)
        folded_native     = np.mean(per_period_native, axis=0, dtype=np.float64)  # (相位, 偏振)
        power             = np.mean(folded_native[:, :2], axis=1)
        on_mask           = power > np.mean(power)
        starts            = np.flatnonzero(on_mask & ~np.roll(on_mask, 1))
        stops             = np.flatnonzero(~on_mask & np.roll(on_mask, 1))
        if starts.size != 1 or stops.size != 1: raise ValueError("折叠后的噪声管 On 区间不是连续的一段；请检查 noise_period_s")

        # 把全部周期分成若干时间块各自折叠，诊断图用它检查方波是否随时间漂移
        nblocks      = min(DIAGNOSTIC_BLOCKS, n_periods)
        edges        = np.linspace(0, n_periods, nblocks + 1, dtype=int)
        block_native = np.empty((nblocks, period_samples, npol), dtype=np.float64)
        for iblock in range(nblocks):
            block_native[iblock] = np.mean(per_period_native[edges[iblock] : edges[iblock + 1]], axis=0, dtype=np.float64)

        # 按频率分块计算 noise_on − noise_off，不创建完整的折叠数据立方
        noise_cal = np.empty((npol, nchan), dtype=np.float64)
        for first in range(0, nchan, CHANNEL_CHUNK):
            last                     = min(first + CHANNEL_CHUNK, nchan)
            folded_chunk             = np.mean(periodic[:, :, :, first:last], axis=0, dtype=np.float64)
            noise_cal[:, first:last] = np.mean(folded_chunk[on_mask], axis=0, dtype=np.float64) - np.mean(folded_chunk[~on_mask], axis=0, dtype=np.float64)

    return {
        "source_path"    : path,
        "frequency_mhz"  : frequency_mhz,    # (nchan,)
        "noise_cal"      : noise_cal,        # (npol, nchan) 的 on − off，定标用
        "folded_native"  : folded_native,    # (相位, npol) 的折叠轮廓
        "block_native"   : block_native,     # (时间块, 相位, npol) 的分时段折叠轮廓
        "on_mask"        : on_mask,          # (相位,) 的 bool，True 表示噪声管打开
        "on_start_bin"   : int(starts[0]),   # On 区间的起始相位格
        "on_stop_bin"    : int(stops[0]),    # On 区间的结束相位格
        "period_samples" : period_samples,   # 每周期的采样点数
        "n_periods"      : n_periods,        # 参与折叠的完整周期数
    }


# 在圆周轮廓上找给定宽度的最大积分窗口，返回窗口起点
def best_circular_window_start(profile, width):

    profile    = np.asarray(profile, dtype=float)
    cumulative = np.concatenate(([0.0], np.cumsum(np.concatenate((profile, profile)))))
    starts     = np.arange(profile.size)

    return int(np.nanargmax(cumulative[starts + width] - cumulative[starts]))


# 忽略 NaN 的滑动中值，窗口宽度是 SMOOTHING_CHANNELS
def moving_nanmedian(values):

    half    = SMOOTHING_CHANNELS // 2
    padded  = np.pad(np.asarray(values, dtype=float), (half, half), constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, SMOOTHING_CHANNELS)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)  # 整窗都是 NaN 时 numpy 会告警，结果仍是 NaN
        return np.nanmedian(windows, axis=-1)


# 按分位数给出绘图范围，两端各留 padding 比例的空白
def robust_limits(values, lower, upper, padding):

    low, high = np.nanpercentile(np.asarray(values)[np.isfinite(values)], (lower, upper))
    pad       = max(abs(float(low)) * 0.1, 0.1) if np.isclose(low, high) else float(high - low) * padding

    return float(low - pad), float(high + pad)


# 计算折叠相位方向的诊断量，供 A、B、C 三幅图使用
#   fold   : compute_noise_cal_fold 的结果，四路数据
#   return : 字典，各项含义见函数末尾
def fold_diagnostic(fold):

    native  = fold["folded_native"]
    stokes  = native_to_stokes(native)
    on_mask = fold["on_mask"]

    # 整体折叠轮廓：减去 Off 电平，再用 Stokes I 的跳变量归一化
    stokes_off = np.nanmedian(stokes[~on_mask], axis=0)
    delta_i    = float(np.nanmedian(stokes[on_mask], axis=0)[0] - stokes_off[0])
    if not np.isfinite(delta_i) or delta_i <= 0: raise ValueError(f"折叠后的 Stokes I 跳变量不是正数：{delta_i}")
    normalized_stokes = (stokes - stokes_off) / delta_i
    normalized_native = (native - np.nanmedian(native[~on_mask], axis=0)) * np.asarray((1.0, 1.0, 2.0, 2.0)) / delta_i

    # 各时间块用同一组 On、Off 相位，比较方波的幅度和边沿是否随时间漂移
    block_profiles = native_to_stokes(fold["block_native"])[:, :, 0]  # (时间块, 相位) 的 Stokes I
    block_off      = np.nanmedian(block_profiles[:, ~on_mask], axis=1)
    block_steps    = np.nanmedian(block_profiles[:, on_mask], axis=1) - block_off
    if np.any(~np.isfinite(block_steps)) or np.any(block_steps <= 0): raise ValueError("至少一个诊断时间块的 Stokes I 跳变量不是正数")
    normalized_block_i = (block_profiles - block_off[:, None]) / block_steps[:, None]
    block_starts       = np.asarray([best_circular_window_start(profile, int(np.count_nonzero(on_mask))) for profile in block_profiles], dtype=int)
    template           = np.nanmedian(normalized_block_i, axis=0)
    correlations       = np.asarray([np.corrcoef(profile, template)[0, 1] for profile in normalized_block_i])

    return {
        "phase"               : np.arange(on_mask.size, dtype=float) / on_mask.size,  # (相位,) 的折叠相位，0 到 1
        "normalized_native"   : normalized_native,                                    # (相位, 4) 的 AA、BB、2Re、2Im
        "normalized_stokes"   : normalized_stokes,                                    # (相位, 4) 的 I、Q、U、V
        "normalized_block_i"  : normalized_block_i,                                   # (时间块, 相位) 的归一化 Stokes I
        "block_start_min"     : int(np.min(block_starts)),                            # 各时间块 On 起点的最小值，相位格
        "block_start_max"     : int(np.max(block_starts)),                            # 各时间块 On 起点的最大值，相位格
        "minimum_correlation" : float(np.nanmin(correlations)),                       # 各时间块与中值模板相关系数的最小值
        "step_cv_percent"     : float(100.0 * np.nanstd(block_steps, ddof=1) / np.nanmean(block_steps)) if block_steps.size > 1 else 0.0,  # 各时间块跳变量的变异系数，%
    }


# 计算频率方向的诊断量，供 D、E、F 三幅图使用
#   fold             : compute_noise_cal_fold 的结果，四路数据
#   science_band_mhz : 科学频段的上下界，MHz
#   return           : 字典，各项含义见函数末尾；数组的长度都是 nchan，不参与诊断的通道是 NaN
def band_diagnostic(fold, science_band_mhz):

    frequency = fold["frequency_mhz"]
    noise_cal = fold["noise_cal"]
    aa, bb    = noise_cal[:2]
    delta_i_channel, delta_q, delta_u, delta_v = np.moveaxis(native_to_stokes(noise_cal.T), -1, 0)

    # 科学频段：给定范围内不足 4 个通道时（非标准接收机），改用有限频率的中间 80%
    low, high = map(float, science_band_mhz)
    band_mask = (frequency >= low) & (frequency <= high)
    if np.count_nonzero(band_mask) < MIN_VALID_CHANNELS:
        finite_freq = frequency[np.isfinite(frequency)]
        if finite_freq.size < MIN_VALID_CHANNELS: raise ValueError("有效频率通道不足 4 个")
        low, high = (float(value) for value in np.nanpercentile(finite_freq, (10.0, 90.0)))
        band_mask = (frequency >= low) & (frequency <= high)

    # 可用通道：响应有限且为正，并且不低于频段中值的 MIN_RESPONSE_FRACTION
    initial = band_mask & np.isfinite(noise_cal).all(axis=0) & np.isfinite(frequency) & (aa > 0) & (bb > 0) & (delta_i_channel > 0)
    if np.count_nonzero(initial) < MIN_VALID_CHANNELS: raise ValueError("科学频段内的正响应通道不足 4 个")
    valid = initial & (delta_i_channel > MIN_RESPONSE_FRACTION * float(np.nanmedian(delta_i_channel[initial])))
    if np.count_nonzero(valid) < MIN_VALID_CHANNELS: raise ValueError("科学频段内可用于噪声管诊断的通道不足 4 个")

    # 带通、差分增益和偏振度
    nchan                         = frequency.size
    auto_raw                      = np.full((2, nchan), np.nan)
    auto_raw[0, valid]            = aa[valid] / np.nanmedian(aa[valid])
    auto_raw[1, valid]            = bb[valid] / np.nanmedian(bb[valid])
    gain_raw                      = np.full(nchan, np.nan)
    gain_raw[valid]               = 10.0 * np.log10(aa[valid] / bb[valid])
    polarized_fraction_raw        = np.full(nchan, np.nan)
    polarized_fraction_raw[valid] = np.sqrt(delta_q[valid] ** 2 + delta_u[valid] ** 2 + delta_v[valid] ** 2) / delta_i_channel[valid]

    # 交叉项相位：只有交叉项幅度非零的通道才有定义良好的 cos、sin 和相位
    cross_amplitude = np.hypot(delta_u, delta_v)
    phase_valid     = valid & np.isfinite(cross_amplitude) & (cross_amplitude > 0)
    if np.count_nonzero(phase_valid) < MIN_VALID_CHANNELS: raise ValueError("具有有效交叉项相位的通道不足 4 个")
    phase_components_raw                 = np.full((2, nchan), np.nan)
    phase_components_raw[0, phase_valid] = delta_u[phase_valid] / cross_amplitude[phase_valid]
    phase_components_raw[1, phase_valid] = delta_v[phase_valid] / cross_amplitude[phase_valid]
    phase_raw                            = np.full(nchan, np.nan)
    phase_raw[phase_valid]               = np.rad2deg(np.arctan2(delta_v[phase_valid], delta_u[phase_valid]))
    phase_components_smooth              = np.stack([moving_nanmedian(values) for values in phase_components_raw])
    phase_smooth                         = np.rad2deg(np.arctan2(phase_components_smooth[1], phase_components_smooth[0]))

    # 对平滑后的相位做线性拟合，斜率换成两路之间的等效时延
    phase_fit_mask = band_mask & np.isfinite(phase_smooth)
    if np.count_nonzero(phase_fit_mask) < 2: raise ValueError("可用于拟合交叉项相位的通道不足 2 个")
    slope, intercept = np.polyfit(frequency[phase_fit_mask], np.rad2deg(np.unwrap(np.deg2rad(phase_smooth[phase_fit_mask]))), 1)

    return {
        "valid"                     : valid,                                                                       # 参与诊断的通道
        "phase_valid"               : phase_valid,                                                                 # 交叉项相位有定义的通道
        "plotted_band"              : (low, high),                                                                 # 实际画出的频段，MHz
        "auto_raw"                  : auto_raw,                                                                    # (2, nchan) 的 AA、BB 归一化带通
        "auto_smooth"               : np.stack([moving_nanmedian(values) for values in auto_raw]),
        "phase_components_raw"      : phase_components_raw,                                                        # (2, nchan) 的 cos phi、sin phi
        "phase_components_smooth"   : phase_components_smooth,
        "phase_raw"                 : phase_raw,                                                                   # 交叉项相位，度
        "phase_smooth"              : phase_smooth,
        "gain_raw"                  : gain_raw,                                                                    # 差分增益 10 log10(AA/BB)，dB
        "gain_smooth"               : moving_nanmedian(gain_raw),
        "polarized_fraction_raw"    : polarized_fraction_raw,                                                      # 噪声管的偏振度
        "polarized_fraction_smooth" : moving_nanmedian(polarized_fraction_raw),
        "phase_at_reference_deg"    : float((slope * PHASE_REFERENCE_MHZ + intercept + 180.0) % 360.0 - 180.0),    # 参考频率处的相位，度
        "differential_delay_ns"     : float(slope * 1000.0 / 360.0),                                               # 相位斜率对应的差分时延，ns
    }


# 画一幅折叠方波图（A 图或 B 图），标出噪声管打开的相位区间和两个跳变位置
def plot_fold_profile(ax, fold_data, values, series, title, legend_columns, start_phase, stop_phase):

    for index, (label, color) in enumerate(series):
        ax.plot(fold_data["phase"], values[:, index], lw=1.25, color=color, label=label)
    if start_phase < stop_phase:
        ax.axvspan(start_phase, stop_phase, color="#F0E442", alpha=0.10, lw=0)
    else:
        ax.axvspan(0.0, stop_phase, color="#F0E442", alpha=0.10, lw=0)
        ax.axvspan(start_phase, 1.0, color="#F0E442", alpha=0.10, lw=0)
    for transition in (start_phase, stop_phase):
        ax.axvline(transition, color="#666666", lw=0.9, ls="--", alpha=0.8)
    ax.set(title=title, xlabel="Fold phase", ylabel="Off-subtracted / ΔI", xlim=(0, 1))
    ax.grid(alpha=0.18)
    ax.legend(ncol=legend_columns, frameon=False, loc="best")


# 画六联噪声管诊断图并保存成 PNG，返回各时间块跳变量的变异系数（%）
#   fold             : compute_noise_cal_fold 的结果，四路数据
#   output           : PNG 路径
#   science_band_mhz : 科学频段的上下界，MHz
def plot_noise_cal_diagnostic(fold, output, science_band_mhz=DEFAULT_SCIENCE_BAND_MHZ):

    # 1. 先算出两组诊断量，再按 A 到 F 的顺序画图
    fold_data   = fold_diagnostic(fold)
    band_data   = band_diagnostic(fold, science_band_mhz)
    frequency   = fold["frequency_mhz"]
    valid       = band_data["valid"]
    nbin        = fold_data["phase"].size
    start_phase = fold["on_start_bin"] / nbin
    stop_phase  = fold["on_stop_bin"] / nbin
    label       = re.search(r"[_-](\d{4})$", fold["source_path"].stem)  # 标题优先用文件名末尾的四位序号
    fig, axes   = plt.subplots(3, 2, figsize=(16, 14), dpi=150)
    fig.suptitle(f"FAST Noise-Cal Fold Diagnostic — {label.group(1) if label else fold['source_path'].stem}", fontsize=19, fontweight="bold", y=0.985)

    # 2. A、B：原始四路和 Stokes 的折叠方波
    plot_fold_profile(
        axes[0, 0], fold_data, fold_data["normalized_native"],
        (("AA", BLUE), ("BB", ORANGE), ("2 Re(AB*)", GREEN), ("2 Im(AB*)", MAGENTA)),
        "A  Native coherency square waves", 2, start_phase, stop_phase,
    )
    plot_fold_profile(
        axes[0, 1], fold_data, fold_data["normalized_stokes"],
        (("I", BLACK), ("Q", BLUE), ("U", ORANGE), ("V", GREEN)),
        "B  PSRCHIVE-equivalent Stokes fold", 4, start_phase, stop_phase,
    )

    # 3. C：各时间块的方波相位和幅度是否稳定
    ax     = axes[1, 0]
    nblock = fold_data["normalized_block_i"].shape[0]
    image  = ax.imshow(
        fold_data["normalized_block_i"], origin="lower", aspect="auto", extent=(0.0, 1.0, -0.5, nblock - 0.5),
        interpolation="nearest", cmap="cividis", vmin=-0.05, vmax=1.05,
    )
    for transition in (start_phase, stop_phase):
        ax.axvline(transition, color="white", lw=1.0, ls="--", alpha=0.9)
    ax.set(title=f"C  Phase alignment over {nblock} time blocks", xlabel="Fold phase", ylabel="Time block")
    ax.text(
        0.98, 0.05,
        f"start bins {fold_data['block_start_min']}–{fold_data['block_start_max']}\n"
        f"ΔI CV {fold_data['step_cv_percent']:.3f}%\n"
        f"min corr {fold_data['minimum_correlation']:.6f}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5, color="white",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "black", "alpha": 0.55, "edgecolor": "none"},
    )
    fig.colorbar(image, ax=ax, pad=0.015, label="Normalized Stokes I")

    # 4. D：交叉项的 cos、sin 和相位；纵轴上方多留的空白用来放图例
    ax                     = axes[1, 1]
    phase_valid            = band_data["phase_valid"]
    cos_raw, sin_raw       = band_data["phase_components_raw"]
    cos_smooth, sin_smooth = band_data["phase_components_smooth"]
    ax.scatter(frequency[phase_valid], cos_raw[phase_valid], s=3, alpha=0.06, color=ORANGE, rasterized=True)
    ax.scatter(frequency[phase_valid], sin_raw[phase_valid], s=3, alpha=0.06, color=GREEN, rasterized=True)
    line_cos = ax.plot(frequency, cos_smooth, color=ORANGE, lw=1.55, label="U/C = cos φ")[0]
    line_sin = ax.plot(frequency, sin_smooth, color=GREEN, lw=1.55, label="V/C = sin φ")[0]
    ax.set(
        title="D  Noise-cal cross-hand phase from Stokes U/V",
        xlabel="Frequency (MHz)", ylabel="Normalized cross-hand components",
        xlim=band_data["plotted_band"], ylim=(-1.08, 1.35),
    )
    ax.axhline(0.0, color="#777777", lw=0.8, ls="--")
    ax.grid(alpha=0.18)
    ax2 = ax.twinx()
    ax2.scatter(frequency[phase_valid], band_data["phase_raw"][phase_valid], s=3, alpha=0.04, color=BLACK, rasterized=True)
    line_phase = ax2.plot(frequency, band_data["phase_smooth"], color=BLACK, lw=1.25, label="φ = atan2(V, U)")[0]
    ax2.set_ylim(-185.0, 225.0)
    ax2.set_ylabel("Cross-hand phase φ (deg)")
    ax.legend(
        [line_cos, line_sin, line_phase],
        [str(line_cos.get_label()), str(line_sin.get_label()), str(line_phase.get_label())],
        ncol=3, frameon=False, loc="upper center",
    )
    ax.text(
        0.02, 0.05,
        f"φ({PHASE_REFERENCE_MHZ:.0f} MHz) = {band_data['phase_at_reference_deg']:.1f}°\nτdiff = {band_data['differential_delay_ns']:.2f} ns",
        transform=ax.transAxes, va="bottom", fontsize=9.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.86, "edgecolor": "#BBBBBB"},
    )

    # 5. E：AA、BB 的 on − off 归一化带通
    ax = axes[2, 0]
    for index, (name, color) in enumerate((("ΔAA", BLUE), ("ΔBB", ORANGE))):
        ax.scatter(frequency[valid], band_data["auto_raw"][index][valid], s=3, alpha=0.08, color=color, rasterized=True)
        ax.plot(frequency, band_data["auto_smooth"][index], lw=1.6, color=color, label=f"{name} ({SMOOTHING_CHANNELS}-ch median)")
    ax.set_ylim(*robust_limits(band_data["auto_raw"][:, valid], 0.5, 99.5, 0.08))
    ax.set(title="E  On−off auto-correlation bandpass", xlabel="Frequency (MHz)", ylabel="Normalized response", xlim=band_data["plotted_band"])
    ax.grid(alpha=0.18)
    ax.legend(frameon=False, loc="best")

    # 6. F：差分增益和噪声管偏振度
    ax = axes[2, 1]
    ax.scatter(frequency[valid], band_data["gain_raw"][valid], s=3, alpha=0.08, color=BLUE, rasterized=True)
    line_gain = ax.plot(frequency, band_data["gain_smooth"], color=BLUE, lw=1.6, label="Differential gain")[0]
    ax.set(
        title="F  Single-axis amplitude observables",
        xlabel="Frequency (MHz)", ylabel="10 log10(ΔAA/ΔBB) (dB)",
        xlim=band_data["plotted_band"], ylim=robust_limits(band_data["gain_raw"][valid], 0.5, 99.5, 0.10),
    )
    ax.grid(alpha=0.18)
    ax2 = ax.twinx()
    ax2.scatter(frequency[valid], band_data["polarized_fraction_raw"][valid], s=3, alpha=0.06, color=GREEN, rasterized=True)
    line_pol          = ax2.plot(frequency, band_data["polarized_fraction_smooth"], color=GREEN, lw=1.35, label="Polarized fraction")[0]
    pol_low, pol_high = robust_limits(band_data["polarized_fraction_raw"][valid], 0.5, 99.5, 0.10)
    ax2.set_ylim(min(pol_low, 0.98), max(pol_high, 1.02))
    ax2.set_ylabel("sqrt(Q²+U²+V²) / I", color=GREEN)
    ax2.tick_params(axis="y", colors=GREEN)
    ax.legend([line_gain, line_pol], [str(line_gain.get_label()), str(line_pol.get_label())], frameon=False, loc="best")

    # 7. 保存：临时文件名带进程号，多进程写同一目录不冲突；异常时清理图窗和临时文件
    output    = Path(output)
    temporary = output.with_name(f".{output.stem}.{os.getpid()}.tmp.png")
    fig.text(
        0.5, 0.012,
        "Input products: AABBCRCI.  D: C = sqrt(U²+V²), cos φ = U/C, sin φ = V/C, φ = atan2(V,U).  Leakage terms are outside this diagnostic.",
        ha="center", va="bottom", fontsize=9.3, color="#444444",
    )
    fig.tight_layout(rect=(0.025, 0.035, 0.985, 0.965), h_pad=2.0, w_pad=1.6)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(temporary, dpi=220, bbox_inches="tight", format="png")
        os.replace(temporary, output)
    finally:
        plt.close(fig)
        if temporary.exists(): temporary.unlink()

    return fold_data["step_cv_percent"]


# 折叠噪声管并按需画诊断图，返回定标用的 (npol, nchan) on − off
#   cal_fits_path    : 噪声管 FITS 路径
#   diagnostic_dir   : 诊断图的输出目录；与 diagnostic_path 都不给时放在 FITS 同目录
#   diagnostic_path  : 直接指定诊断图的 PNG 路径
#   make_diagnostic  : False 时只折叠不画图
#   science_band_mhz : 诊断图使用的科学频段，MHz
#   noise_period_s   : 噪声管的名义总周期，s
def fold_noise_cal(
    cal_fits_path, diagnostic_dir=None, diagnostic_path=None, make_diagnostic=True,
    science_band_mhz=DEFAULT_SCIENCE_BAND_MHZ, noise_period_s=DEFAULT_NOISE_PERIOD_S,
):

    fold = compute_noise_cal_fold(cal_fits_path, noise_period_s)
    if make_diagnostic and fold["noise_cal"].shape[0] == 4:
        source = fold["source_path"]
        if diagnostic_path is None:
            diagnostic_path = (Path(diagnostic_dir).expanduser() if diagnostic_dir is not None else source.parent) / f"{source.stem}_noise_cal_diagnostic.png"
        output  = Path(diagnostic_path).expanduser().resolve()
        if output.suffix.lower() != ".png": output = output.with_suffix(".png")
        step_cv = plot_noise_cal_diagnostic(fold, output, science_band_mhz)
        nbin    = fold["on_mask"].size
        print(
            f"  [noise-cal] diagnostic: {output} "
            f"(period={noise_period_s:g}s/{fold['period_samples']} samples, periods={fold['n_periods']}, "
            f"phase={fold['on_start_bin'] / nbin:.4f}/{fold['on_stop_bin'] / nbin:.4f}, "
            f"duty={100.0 * np.count_nonzero(fold['on_mask']) / nbin:.2f}%, ΔI CV={step_cv:.3f}%)"
        )
    elif make_diagnostic:
        print("  [noise-cal] diagnostic skipped: NPOL=2 只有 AA/BB，流量定标可用，但四路偏振诊断不可用")

    return fold["noise_cal"]


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="折叠 FAST 噪声管 FITS 并生成六联诊断图")
    parser.add_argument("cal_fits", help="FAST 噪声管 FITS，通常是 *_0001.fits")
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument("--output-dir", default=None, help="诊断图输出目录")
    output_group.add_argument("--output", default=None, help="诊断图 PNG 路径")
    parser.add_argument("--science-min", type=float, default=DEFAULT_SCIENCE_BAND_MHZ[0], help="科学频段下界，MHz")
    parser.add_argument("--science-max", type=float, default=DEFAULT_SCIENCE_BAND_MHZ[1], help="科学频段上界，MHz")
    parser.add_argument("--noise-period-s", type=float, default=DEFAULT_NOISE_PERIOD_S, help="噪声管名义总周期（秒）；On/Off 占空比由折叠轮廓自动识别")
    parser.add_argument("--no-diagnostic", action="store_true", help="只折叠，不画图")
    args = parser.parse_args()

    noise_cal = fold_noise_cal(args.cal_fits, args.output_dir, args.output, not args.no_diagnostic, (args.science_min, args.science_max), args.noise_period_s)
    print(f"noise_cal shape={noise_cal.shape}, dtype={noise_cal.dtype}")

# fmt: on
