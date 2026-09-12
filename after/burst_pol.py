# fmt: off

"""
偏振分析模块。

包括: RM 合成（numba 并行）、法拉第反旋转、偏振位置角 (PA) 轮廓、
线偏振 / 圆偏振分数计算，以及 analyze_pol 一体化编排。
"""

# Stokes I 是领域标准符号，保留其大写单字母写法。
# ruff: noqa: E741

import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns  # noqa: F401  # 导入后会向 Matplotlib 注册 ``mako`` 等颜色映射
from matplotlib import gridspec

try:
    from numba import njit, prange
except ImportError:
    # Numba 不可用时，RM 合成内核按相同公式在 Python/NumPy 路径执行。
    def njit(*decorator_args, **_decorator_kwargs):
        """在 Numba 不可用时提供不改变函数的 ``njit`` 兼容装饰器。"""
        if len(decorator_args) == 1 and callable(decorator_args[0]):
            return decorator_args[0]

        def decorator(function):
            """原样返回被装饰函数，使带参数的 ``@njit(...)`` 写法仍可运行。"""
            return function

        return decorator

    prange = range


C_M_S = 299_792_458.0


def profile_noise_statistics(profile, noise_mask):
    """从脉冲外有限采样估计均值基线和 MAD 噪声，供时间选样共用。"""
    finite_noise = profile[noise_mask & np.isfinite(profile)]
    if finite_noise.size:
        center = float(np.mean(finite_noise))
        median = float(np.median(finite_noise))
        sigma = float(1.4826 * np.median(np.abs(finite_noise - median)))
        if not np.isfinite(sigma) or sigma <= 0:
            sigma = float(np.nanstd(finite_noise))
    else:
        center = 0.0
        sigma = 0.0
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = np.finfo(np.float64).eps
    return center, sigma


# ============================================================
# RM 合成
# ============================================================

RM_GRID_OVERSAMPLE      = 8.0
MAX_AUTOMATIC_RM_POINTS = 2_000_001
RM_SIGNIFICANCE_THRESHOLD = 5.0


def _lambda2_span(lambda2_sets):
    """返回多组有效 λ² 覆盖中的最大跨度。"""
    if isinstance(lambda2_sets, np.ndarray):
        arrays = [lambda2_sets]
    else:
        raw_values = list(lambda2_sets)
        if raw_values and np.isscalar(raw_values[0]):
            arrays = [np.asarray(raw_values)]
        else:
            # 入口既接受单个一维数组，也接受多组 array-like。这里先统一成
            # ndarray 列表，避免后续循环同时承担容器类型分支。
            arrays = [np.asarray(value) for value in raw_values]

    spans = []
    for array in arrays:
        finite = np.asarray(array, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if finite.size >= 2:
            span = float(np.max(finite) - np.min(finite))
            if np.isfinite(span) and span > 0:
                spans.append(span)
    if not spans:
        raise ValueError("自动 RM 网格至少需要两个不同的有效 λ² 频道")
    return max(spans)


def build_automatic_rm_grid(
    rm_min, rm_max, lambda2_sets, oversample=RM_GRID_OVERSAMPLE
):
    """根据 RMSF FWHM 自动生成 RM 网格。

    使用 ``FWHM_RMSF = 2√3 / Δλ²``，并让一个 RMSF FWHM 至少包含
    ``oversample`` 个网格间隔。多组频率覆盖（例如多个 burst）取最大的
    Δλ²，也就是最窄的 RMSF，避免联合搜索欠采样。

    参数
    ----------
    rm_min, rm_max : float
        RM 搜索范围 (rad/m²)。
    lambda2_sets : ndarray or iterable of ndarray
        一组或多组有效频道的 λ² (m²)。
    oversample : float
        RMSF 每个 FWHM 的目标采样间隔数；这是内部算法参数，不暴露为 CLI。

    返回
    -------
    rm_grid : ndarray
        包含两个范围端点的自动 RM 网格。
    info : dict
        实际步长、点数、RMSF FWHM、Δλ² 和实际过采样数。
    """
    rm_min     = float(rm_min)
    rm_max     = float(rm_max)
    oversample = float(oversample)
    if not np.isfinite(rm_min) or not np.isfinite(rm_max):
        raise ValueError("RM 搜索范围必须是有限数值")
    if rm_max <= rm_min:
        raise ValueError("rm_max 必须大于 rm_min")
    if not np.isfinite(oversample) or oversample <= 0:
        raise ValueError("RM 网格 oversample 必须为正数")

    delta_lambda2 = _lambda2_span(lambda2_sets)
    fwhm_rmsf     = 2.0 * np.sqrt(3.0) / delta_lambda2
    target_step   = fwhm_rmsf / oversample
    rm_range      = rm_max - rm_min
    n_intervals   = max(2, int(np.ceil(rm_range / target_step)))
    n_points      = n_intervals + 1
    if n_points > MAX_AUTOMATIC_RM_POINTS:
        raise ValueError(
            f"自动 RM 网格需要 {n_points} 点，超过安全上限 "
            f"{MAX_AUTOMATIC_RM_POINTS}；请缩小 RM 范围"
        )

    rm_grid     = np.linspace(rm_min, rm_max, n_points, dtype=np.float64)
    actual_step = float(rm_grid[1] - rm_grid[0])
    info = {
        "rm_min": rm_min,
        "rm_max": rm_max,
        "n_rm": int(n_points),
        "rm_step": actual_step,
        "delta_lambda2": float(delta_lambda2),
        "rmsf_fwhm": float(fwhm_rmsf),
        "oversample_target": oversample,
        "samples_per_fwhm": float(fwhm_rmsf / actual_step),
    }
    return rm_grid, info


@njit(parallel=True)
def _rm_synthesis_on_grid(I, Q, U, wave, rm_list):
    """在给定 RM 网格上执行 Numba 并行合成。"""
    n_rm   = rm_list.size
    linear = np.zeros(n_rm)

    I_total = np.sum(I)
    if I_total == 0:
        I_total = 1.0  # 避免除零，全零数据 → 线偏振度 = 0

    for i in prange(n_rm):
        PA        = 2 * rm_list[i] * wave**2
        cos_PA    = np.cos(PA)
        sin_PA    = np.sin(PA)
        # 反旋转 Q, U
        Q_C       = cos_PA * Q + sin_PA * U
        U_C       = -sin_PA * Q + cos_PA * U
        # 频率求和后的线偏振幅
        Lsum      = np.sum(np.sqrt(np.sum(Q_C, axis=1) ** 2 + np.sum(U_C, axis=1) ** 2))
        linear[i] = Lsum / I_total

    return linear


def rm_synthesis(I, Q, U, wave, rm_min=-10000, rm_max=10000):
    """在根据有效 λ² 覆盖自动计算的 RM 网格上做合成。

    用户只指定 RM 范围；网格步长固定按 RMSF FWHM 的八分之一自动选择。
    """
    rm_list, info = build_automatic_rm_grid(
        rm_min, rm_max, np.asarray(wave, dtype=np.float64) ** 2
    )
    linear = _rm_synthesis_on_grid(I, Q, U, wave, rm_list)
    return rm_list, linear, info


# ============================================================
# RM 峰值定位
# ============================================================


def find_rm(rm_list, linear_pol, snr, wave=None, significance_threshold=RM_SIGNIFICANCE_THRESHOLD):
    """定位 RM 曲线峰值，评估显著性，计算误差。

    误差估计使用 RMSF 理论半高宽:
        σ_RM = FWHM_RMSF / (2 × SNR)     (Brentjens & de Bruijn 2005)
    其中 FWHM_RMSF ≈ 2√3 / Δ(λ²)。

    当峰值显著性低于阈值时，返回的 rm_err 为 NaN，提示结果不可靠。

    参数
    ----------
    rm_list : ndarray
        试验 RM 值。
    linear_pol : ndarray
        线偏振度曲线。
    snr : float
        偏振 SNR。
    wave : ndarray or None
        波长数组 (m)，用于计算理论 RMSF 宽度。
        若为 None，则从 RM 合成曲线实测半高宽。
    significance_threshold : float
        峰值显著性阈值（倍噪声），低于此值标记为不可靠。

    返回
    -------
    rm_best : float
        最优 RM (rad/m²)。
    rm_err : float
        RM 对称误差 (rad/m²)。峰值不显著时为 NaN。
    rm_significance : float
        RM 峰值显著性 (peak - baseline) / σ_noise。
    """
    peak_idx = np.argmax(linear_pol)
    rm_best  = float(rm_list[peak_idx])
    peak_val = linear_pol[peak_idx]

    # ---- 1. 评估峰值显著性 ----
    # 用 MAD 估计 RM 合成曲线的噪声水平（鲁棒，不受峰值影响）
    baseline    = np.median(linear_pol)
    noise_sigma = np.median(np.abs(linear_pol - baseline)) * 1.4826
    if noise_sigma > 0:
        rm_significance = float((peak_val - baseline) / noise_sigma)
    else:
        # 曲线完全平坦（如全零数据）
        rm_significance = 0.0

    # ---- 2. 计算 RMSF 半高宽 ----
    if wave is not None and len(wave) > 1:
        # 理论公式: FWHM_RMSF ≈ 2√3 / (λ_max² − λ_min²)
        lambda2       = wave**2
        delta_lambda2 = np.max(lambda2) - np.min(lambda2)
        if delta_lambda2 > 0:
            fwhm_rmsf = 2.0 * np.sqrt(3.0) / delta_lambda2
        else:
            fwhm_rmsf = _measure_fwhm(rm_list, linear_pol)
    else:
        fwhm_rmsf = _measure_fwhm(rm_list, linear_pol)

    # ---- 3. RM 误差 = FWHM / (2 × SNR) ----
    snr_safe = max(snr, 1.0)
    rm_err   = fwhm_rmsf / (2.0 * snr_safe)

    # 峰值不显著时标记为不可靠
    if rm_significance < significance_threshold:
        rm_err = np.nan

    return rm_best, float(rm_err), float(rm_significance)


def rm_measurement_status(rm, rm_err, significance, rm_min, rm_max, grid_step=0.0):
    """按搜索有效性、显著性和边界位置分类 RM 结果。"""
    if not np.isfinite(rm) or not np.isfinite(significance):
        return "invalid", "RM 或显著性为非有限值"
    if significance < RM_SIGNIFICANCE_THRESHOLD:
        return "not_detected", "在已记录的搜索范围和数据条件下未达到 RM 显著性阈值"
    tolerance = max(abs(float(grid_step)) / 2, 1e-10)
    if rm <= rm_min + tolerance or rm >= rm_max - tolerance:
        return "boundary_peak", "显著峰位于搜索边界，需要核查或扩大 RM 范围"
    if not np.isfinite(rm_err) or rm_err <= 0:
        return "invalid", "显著峰缺少有效 RM 误差"
    return "detected", ""


def _measure_fwhm(rm_list, linear_pol):
    """从 RM 合成曲线实测半高宽（无波长信息时的 fallback）。"""
    peak_idx = np.argmax(linear_pol)
    peak_val = linear_pol[peak_idx]
    baseline = np.median(linear_pol)
    half_max = (peak_val + baseline) / 2.0

    # 从峰值向左右搜索到半高点
    drm = np.abs(rm_list[1] - rm_list[0]) if len(rm_list) > 1 else 1.0

    # 左侧
    left = peak_idx
    while left > 0 and linear_pol[left] > half_max:
        left -= 1

    # 右侧
    right = peak_idx
    while right < len(linear_pol) - 1 and linear_pol[right] > half_max:
        right += 1

    fwhm = (right - left) * drm
    return max(fwhm, drm)  # 至少一个 RM 步长


# ============================================================
# 法拉第反旋转
# ============================================================


def correct_rm(Q, U, freq, rm):
    """按给定 RM 对 Q, U 做法拉第反旋转。

    参数
    ----------
    Q, U : ndarray (nsamp, nchan)
    freq : ndarray (nchan,) MHz
    rm : float (rad/m²)

    返回
    -------
    Q_corr, U_corr : ndarray (nsamp, nchan)
    """
    wave = C_M_S / (freq * 1e6)  # Hz → 波长 (m)
    PA   = 2 * rm * wave**2
    Q_C  = np.cos(PA) * Q + np.sin(PA) * U
    U_C  = -np.sin(PA) * Q + np.cos(PA) * U
    return Q_C, U_C


# ============================================================
# 偏振信噪比 & 中心频率
# ============================================================


def calc_pol_snr(I_burst, freq, noise_I):
    """计算偏振信噪比、噪声 rms、强度加权中心频率。

    参数
    ----------
    I_burst : ndarray (nsamp_burst, nchan)
        爆发区域的 Stokes I。
    freq : ndarray (nchan,)
        频率数组 (MHz)。
    noise_I : ndarray (nsamp_noise, nchan)
        噪声区域的 Stokes I。

    返回
    -------
    rms : float
        噪声区域频率平均轮廓的标准差。
    snr : float
        偏振信噪比。
    center_freq : float
        强度加权中心频率 (MHz)。
    """
    # 噪声 rms（保护空数组）
    if noise_I.size > 0 and noise_I.shape[0] > 1:
        noise_profile = np.nanmean(noise_I, axis=1)
        rms           = float(np.nanstd(noise_profile))
    else:
        rms = 0.0

    # 偏振 SNR（保护空爆发 / 零 rms）
    if I_burst.size > 0 and I_burst.shape[0] > 0 and rms > 0:
        burst_profile = np.nanmean(I_burst, axis=1)
        snr           = np.nansum(burst_profile) / np.sqrt(I_burst.shape[0]) / rms
    else:
        snr = 0.0

    # 强度加权中心频率
    if I_burst.size > 0:
        weights = np.nanmean(I_burst, axis=0)
        weights = np.clip(weights, 0, None)
    else:
        weights = np.zeros_like(freq)

    if np.sum(weights) > 0:
        center_freq = np.average(freq, weights=weights)
    else:
        center_freq = np.mean(freq)

    return rms, snr, center_freq


# ============================================================
# 偏振位置角 (PA) 轮廓
# ============================================================


def calc_pa_profile(I, Q, U, V, burst_mask, freq_mask, noise_mask):
    """计算 PA 轮廓和归一化 Stokes 轮廓。

    PA = 0.5 * arctan2(U, Q)，误差通过 Q/U 噪声传播计算。
    线偏振 L = sqrt(Q² + U²)，做 Wardle & Kronberg 去偏修正（阈值 1.57σ）。

    参数
    ----------
    I, Q, U, V : ndarray (nsamp, nchan)
        RM 校正后的 Stokes 参量。
    burst_mask : ndarray (nsamp,) bool
        True = 爆发采样点。
    freq_mask : ndarray (nchan,) bool
        True = 有效频率通道（未被 RFI 全部标记）。
    noise_mask : ndarray (nsamp,) bool
        True = 噪声采样点。

    返回
    -------
    PAT : ndarray (nsamp,)
        时间索引。
    PAV : ndarray (nsamp,)
        PA 值 (度)，爆发区域外为 NaN。
    PAE : ndarray (nsamp,)
        PA 误差 (度)。
    profile_I, profile_L, profile_V : ndarray (nsamp,)
        归一化（除以峰值）的 I / L / V 轮廓。
    rms_norm : float
        归一化后的噪声 rms。
    """
    nsamp        = I.shape[0]
    n_freq_valid = np.sum(freq_mask)

    # 无有效频率通道时返回全零/全 NaN
    if n_freq_valid == 0:
        nan_arr  = np.full(nsamp, np.nan)
        zero_arr = np.zeros(nsamp)
        return (
            np.arange(nsamp, dtype=np.float64),
            nan_arr.copy(),
            nan_arr.copy(),
            zero_arr.copy(),
            zero_arr.copy(),
            zero_arr.copy(),
            1.0,
        )

    # 在有效通道上取频率平均
    profile_I = np.nanmean(I[:, freq_mask], axis=1)
    profile_Q = np.nanmean(Q[:, freq_mask], axis=1)
    profile_U = np.nanmean(U[:, freq_mask], axis=1)
    profile_V = np.nanmean(V[:, freq_mask], axis=1)

    # 归一化因子（保护全 NaN / 全负值）
    peak_I     = np.nanmax(profile_I) if np.any(np.isfinite(profile_I)) else 0.0
    normfactor = peak_I if peak_I > 0 else 1.0

    # 噪声统计量（用 nanstd 处理残余 NaN）
    n_noise = np.sum(noise_mask)
    if n_noise > 1:
        rms     = np.nanstd(profile_I[noise_mask])
        sigma_Q = np.nanstd(profile_Q[noise_mask])
        sigma_U = np.nanstd(profile_U[noise_mask])
    else:
        rms = sigma_Q = sigma_U = 1.0

    # 如果噪声估计为 0（数据完全恒定），设为安全值
    if rms == 0:
        rms = 1.0
    if sigma_Q == 0:
        sigma_Q = rms
    if sigma_U == 0:
        sigma_U = rms

    # PA 及其误差
    PAV               = np.rad2deg(np.arctan2(profile_U, profile_Q) / 2)
    L2                = profile_Q**2 + profile_U**2
    denom             = 4 * L2**2
    denom[denom == 0] = 1.0
    PAE = np.rad2deg(
        np.sqrt((profile_Q**2 * sigma_U**2 + profile_U**2 * sigma_Q**2) / denom)
    )
    PAT = np.arange(nsamp, dtype=np.float64)

    # 爆发区域外置 NaN，高误差点也置 NaN
    PAV[~burst_mask] = np.nan
    PAE[~burst_mask] = np.nan

    # PA 误差阈值: 爆发区误差中心 + 2σ。仅用 2σ 会在误差近似常量时
    # 得到接近零的阈值，从而误删所有有效 PA 点。
    burst_PAE = PAE[burst_mask]
    if np.any(np.isfinite(burst_PAE)):
        pae_center = np.nanmedian(burst_PAE)
        pae_spread = np.nanstd(burst_PAE)
        thres      = pae_center + 2 * pae_spread
        bad        = PAE > thres
        PAV[bad]   = np.nan
        PAE[bad]   = np.nan

    # 线偏振: Wardle & Kronberg (1974) 去偏修正
    # 使用 Q/U 噪声的平均值作为偏振噪声 σ_p
    sigma_p   = np.sqrt((sigma_Q**2 + sigma_U**2) / 2)
    profile_L = np.sqrt(profile_Q**2 + profile_U**2)
    if sigma_p > 0:
        low_snr            = profile_L / sigma_p <= 1.57
        high_snr           = ~low_snr
        profile_L[low_snr] = 0
        profile_L[high_snr] = np.sqrt(
            np.clip(profile_L[high_snr] ** 2 - sigma_p**2, 0, None)
        )
    # sigma_p == 0 时跳过去偏修正，保留原始 L（无法估计偏差）

    # 归一化
    profile_I = profile_I / normfactor
    profile_L = profile_L / normfactor
    profile_V = profile_V / normfactor

    return PAT, PAV, PAE, profile_I, profile_L, profile_V, rms / normfactor


# ============================================================
# 偏振分数
# ============================================================


def calc_pol_fractions(profile_I, profile_L, profile_V, burst_mask, rms):
    """计算爆发区域的线偏振和圆偏振百分比。

    参数
    ----------
    profile_I, profile_L, profile_V : ndarray (nsamp,)
        归一化后的 Stokes 轮廓。
    burst_mask : ndarray (nsamp,) bool
        True = 爆发采样点。
    rms : float
        归一化后的噪声 rms。

    返回
    -------
    linear_frac, linear_err : float
        线偏振分数及误差 (%)。
    circular_frac, circular_err : float
        圆偏振分数及误差 (%)。
    """
    I_sum   = profile_I[burst_mask].sum()
    L_sum   = profile_L[burst_mask].sum()
    V_sum   = profile_V[burst_mask].sum()
    n_burst = np.count_nonzero(burst_mask)
    snr     = I_sum / np.sqrt(n_burst) / rms if (rms > 0 and n_burst > 0) else 1.0
    snr     = max(snr, 1.0)

    if I_sum > 0:
        linear_frac   = L_sum / I_sum * 100
        linear_err    = np.sqrt(1 + L_sum**2 / I_sum**2) / snr * 100
        circular_frac = V_sum / I_sum * 100
        circular_err  = np.sqrt(1 + V_sum**2 / I_sum**2) / snr * 100
    else:
        linear_frac = linear_err = circular_frac = circular_err = 0.0

    return linear_frac, linear_err, circular_frac, circular_err


# ============================================================
# 绘图
# ============================================================


def plot_polarization(
    PAT,
    PAV,
    PAE,
    profile_I,
    profile_L,
    profile_V,
    stokes_I_2d,
    freq,
    time_reso,
    save_path,
    fmt="png",
):
    """三面板偏振图: PA、Stokes 轮廓、动态谱。

    ``fmt='png'`` 输出单个爆发图；``fmt='pdf'`` 输出跨爆发合并图。
    合并时传入覆盖完整时段的 PAV / PAE 数组，面板布局保持一致。
    """
    nsamp, nchan = stokes_I_2d.shape

    fig = plt.figure(figsize=(4, 5))
    gs  = gridspec.GridSpec(11, 1)
    plt.subplots_adjust(hspace=0)

    ax0 = plt.subplot(gs[0:3, 0])
    ax0.errorbar(PAT, PAV, PAE, color="r", fmt=".", capsize=3, lw=1, ms=1)
    ax0.axhline(90, ls="--", color="gray", alpha=0.5, lw=0.5)
    ax0.axhline(-90, ls="--", color="gray", alpha=0.5, lw=0.5)
    ax0.set_xticks([])
    ax0.set_xlim(0, nsamp)
    ax0.set_ylim(-120, 120)
    ax0.set_ylabel("PA (deg)")

    ax1 = plt.subplot(gs[3:6, 0])
    ax1.step(PAT, profile_I, where="mid", color="gray", alpha=0.8, label="I")
    ax1.step(PAT, profile_L, where="mid", color="r", alpha=0.8, label="L")
    ax1.step(PAT, profile_V, where="mid", color="royalblue", alpha=0.8, label="V")
    ax1.set_xlim(0, nsamp)
    ax1.set_xticks([])
    ax1.set_ylabel("Intensity (abbr.)")

    ax2        = plt.subplot(gs[6:, 0])
    vmin, vmax = np.nanpercentile(stokes_I_2d, [5, 95])
    ax2.imshow(
        stokes_I_2d.T, cmap="mako", vmin=vmin, vmax=vmax, aspect="auto", origin="lower"
    )
    xticks = np.linspace(0, nsamp, 6)
    ax2.set_xticks(xticks)
    ax2.set_xticklabels((xticks * time_reso * 1e3).astype(int))
    yticks = np.linspace(0, nchan, 6)
    ax2.set_yticks(yticks)
    ax2.set_yticklabels(np.linspace(freq[0], freq[-1], 6).astype(int))
    ax2.set_xlabel("Time (ms)")
    ax2.set_ylabel("Frequency (MHz)")

    fig.align_labels()
    if fmt == "pdf":
        # 保存矢量 PDF (出版用), 并附带一张 PNG 供面板等位图场景直接嵌入,
        # 避免下游再依赖 PDF -> 位图转换 (如 pymupdf)。
        plt.savefig(save_path, format="pdf", bbox_inches="tight")
        plt.savefig(
            os.path.splitext(save_path)[0] + ".png",
            format      = "png",
            dpi         = 200,
            bbox_inches = "tight",
        )
    else:
        plt.savefig(save_path, format="png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_rm_synthesis(rm_list, linear_pol, rm_best, save_path):
    """RM 合成曲线。"""
    plt.figure(figsize=(5, 4))
    plt.plot(rm_list, linear_pol * 100, color="royalblue", alpha=0.7)
    plt.axvline(rm_best, color="red", ls="--", alpha=0.7, label=f"RM={rm_best:.1f}")
    plt.xlabel("RM (rad/m$^2$)")
    plt.ylabel("Degree of Linear Polarization (%)")
    plt.legend()
    plt.savefig(save_path, format="png", dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================
# 一体化编排: 单个爆发的偏振分析
# ============================================================


def analyze_pol(
    I,
    Q,
    U,
    V,
    freq,
    time_reso,
    burst_mask,
    freq_index,
    noise_mask,
    output_dir,
    burst_idx,
    rm_min=-50000,
    rm_max=50000,
):
    """对单个爆发做完整的偏振分析并画图。

    上游 (burst_analysis.py) 已经把 RFI 和基线处理好, 这里只关心偏振本身:
    RM 合成 → find_rm → 反旋转 → PA 轮廓 → 偏振分数 → 两张图。

    RM 搜索范围默认对称 ±50000 rad/m² — 部分源 RM 为负, 非对称默认会漏掉.

    参数
    ----------
    I, Q, U, V : ndarray (nsamp, nchan)
        已减基线、已屏蔽 RFI(置 NaN) 的 Stokes 参量。
    freq : ndarray (nchan,)  MHz
    time_reso : float        有效时间分辨率 (秒)
    burst_mask : ndarray (nsamp,) bool   True = 该爆发的时间范围
    freq_index : ndarray (nchan,) bool   True = 该爆发的有效频率通道(爆发频率范围 ∩ 非RFI)
    noise_mask : ndarray (nsamp,) bool   True = 噪声时段
    output_dir : str         图片保存目录
    burst_idx : int          爆发编号, 用于命名
    rm_min, rm_max           RM 搜索范围；步长由有效 λ² 覆盖自动计算

    返回
    -------
    scalars : dict
        CSV 一行用的标量: rm, rm_err, rm_significance, linear_frac,
        linear_frac_err, circular_frac, circular_frac_err, center_freq。
    pa_arrays : dict
        供跨爆发合并 PDF 的轮廓数组: PAT, PAV, PAE, profile_I,
        profile_L, profile_V (都是 nsamp 长度, 爆发窗口外为 NaN)。
    """
    wave = C_M_S / (freq * 1e6)  # 波长 (m)

    # 爆发强采样点 × 有效通道: 干净数据, NaN → 0 送入 numba。
    # burst_mask 可以是不连续的布尔门（例如多峰爆发中只保留超过半峰高的
    # 采样点），因此必须直接布尔索引；不能再用首尾切片把中间噪声带回来。
    if not np.any(burst_mask):
        raise ValueError("burst_mask 没有有效时间采样点")
    if not np.any(freq_index):
        raise ValueError("freq_index 没有有效频率通道")
    burst_I    = np.nan_to_num(I[burst_mask][:, freq_index], nan=0.0)
    burst_Q    = np.nan_to_num(Q[burst_mask][:, freq_index], nan=0.0)
    burst_U    = np.nan_to_num(U[burst_mask][:, freq_index], nan=0.0)
    burst_wave = wave[freq_index]

    # RM 合成
    rm_list_out, linear_pol, rm_grid_info = rm_synthesis(
        burst_I, burst_Q, burst_U, burst_wave, rm_min=rm_min, rm_max=rm_max
    )
    print(
        f"    自动 RM 网格: {rm_grid_info['n_rm']} 点, "
        f"步长={rm_grid_info['rm_step']:.3f} rad/m^2, "
        f"RMSF FWHM={rm_grid_info['rmsf_fwhm']:.3f} rad/m^2"
    )

    # 偏振 SNR / 中心频率
    noise_I                 = np.nan_to_num(I[noise_mask][:, freq_index], nan=0.0)
    _, snr_pol, center_freq = calc_pol_snr(burst_I, freq[freq_index], noise_I)

    rm_best, rm_err, rm_significance = find_rm(
        rm_list_out, linear_pol, snr_pol, wave=burst_wave
    )
    rm_status, rm_error_reason = rm_measurement_status(
        rm_best, rm_err, rm_significance, rm_min, rm_max, rm_grid_info["rm_step"]
    )

    if np.isnan(rm_err):
        print(f"    RM 峰值不显著 (significance={rm_significance:.1f}), 结果可能不可靠")

    plot_rm_synthesis(
        rm_list_out,
        linear_pol,
        rm_best,
        os.path.join(output_dir, f"burst{burst_idx}_rm.png"),
    )

    # RM 反旋转: 全频率做(NaN 通道不影响, 后面用 freq_index 过滤)
    Q_corr, U_corr = correct_rm(Q, U, freq, rm_best)

    # PA 轮廓 + 偏振分数
    PAT, PAV, PAE, prof_I, prof_L, prof_V, rms_norm = calc_pa_profile(
        I, Q_corr, U_corr, V, burst_mask, freq_index, noise_mask
    )

    lin_frac, lin_err, circ_frac, circ_err = calc_pol_fractions(
        prof_I, prof_L, prof_V, burst_mask, rms_norm
    )

    plot_polarization(
        PAT,
        PAV,
        PAE,
        prof_I,
        prof_L,
        prof_V,
        I,
        freq,
        time_reso,
        os.path.join(output_dir, f"burst{burst_idx}_pol.png"),
    )

    scalars = {
        "rm_status": rm_status,
        "rm_error_reason": rm_error_reason,
        "rm_search_min": float(rm_min),
        "rm_search_max": float(rm_max),
        "rm_significance_threshold": RM_SIGNIFICANCE_THRESHOLD,
        "rm": rm_best,
        "rm_err": rm_err,
        "rm_significance": rm_significance,
        "rm_grid_size": rm_grid_info["n_rm"],
        "rm_grid_step": rm_grid_info["rm_step"],
        "rm_rmsf_fwhm": rm_grid_info["rmsf_fwhm"],
        "rm_grid_samples_per_fwhm": rm_grid_info["samples_per_fwhm"],
        "linear_frac": lin_frac,
        "linear_frac_err": lin_err,
        "circular_frac": circ_frac,
        "circular_frac_err": circ_err,
        "center_freq": center_freq,
    }
    pa_arrays = {
        "PAT": PAT,
        "PAV": PAV,
        "PAE": PAE,
        "profile_I": prof_I,
        "profile_L": prof_L,
        "profile_V": prof_V,
    }
    return scalars, pa_arrays

# fmt: on
