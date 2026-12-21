# fmt: off

# 偏振分析：对一个爆发做 RM 合成、法拉第反旋转，给出偏振位置角轮廓和线、圆偏振度。
#   1. 在自动生成的粗网格上做 RM 合成，计算主峰相对三个最强竞争峰的对比度和相对曲线中位数的显著性。
#   2. 在主峰附近的细网格上再次合成，取线偏振度最大处为最优 RM。
#   3. 按最优 RM 反旋转，沿频率平均得到 I、Q、U、V 的时间轮廓，计算 PA 及误差，并对线偏振做去偏修正。
#   4. 由去偏线偏振轮廓的积分信噪比计算 RM 误差，给出线偏振度和圆偏振度。
# 输出：analyze_pol 返回一行结果用的标量和合并图用的轮廓数组，并保存 burst<编号>_rm.png、burst<编号>_pol.png。

import os

import numpy as np
from numba import njit, prange

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns  # noqa: F401  导入时注册 mako 色表
from matplotlib import gridspec

from . import C_M_S

RM_GRID_OVERSAMPLE        = 8.0        # 自动 RM 网格在一个 RMSF 半高宽内的间隔数
RM_REFINE_POINTS          = 201        # 局部细网格取奇数个点，保留粗网格主峰
MAX_AUTOMATIC_RM_POINTS   = 2_000_001  # 自动 RM 网格的点数上限，超过时要求缩小 RM 范围
RM_CONTRAST_THRESHOLD     = 1.8        # 单爆发 RM 竞争峰对比度阈值
MAD_TO_SIGMA              = 1.4826     # 正态分布下 MAD 到标准差的换算系数
DEBIAS_SNR                = 1.57       # 线偏振去偏修正的阈值：L / sigma 不超过它时记为 0（Wardle & Kronberg 1974）


# 从脉冲外的有限采样点估计时间轮廓的基线（均值）和噪声（MAD 换算的标准差），返回 (center, sigma)
def profile_noise_statistics(profile, noise_mask):

    finite_noise  = profile[noise_mask & np.isfinite(profile)]
    center, sigma = 0.0, 0.0
    if finite_noise.size:
        center = float(np.mean(finite_noise))
        sigma  = float(MAD_TO_SIGMA * np.median(np.abs(finite_noise - float(np.median(finite_noise)))))
        if not np.isfinite(sigma) or sigma <= 0: sigma = float(np.nanstd(finite_noise))  # MAD 为 0 时改用标准差
    if not np.isfinite(sigma) or sigma <= 0: sigma = np.finfo(np.float64).eps

    return center, sigma


# 按 RMSF 的宽度自动生成 RM 网格：RMSF 半高宽 = 2√3 / Δλ²，一个半高宽内至少 oversample 个间隔
#   rm_min, rm_max : RM 搜索范围，rad m^-2
#   lambda2_sets   : 一组或多组有效通道的 λ² (m²) 的列表；多组（如多个爆发）时取跨度最大的一组，即最窄的 RMSF
#   oversample     : 一个 RMSF 半高宽内的目标间隔数
#   return         : rm_grid 含两个端点的 RM 网格；info 是步长、点数、RMSF 半高宽、Δλ² 等的字典
def build_automatic_rm_grid(rm_min, rm_max, lambda2_sets, oversample=RM_GRID_OVERSAMPLE):

    rm_min, rm_max, oversample = float(rm_min), float(rm_max), float(oversample)
    if not np.isfinite(rm_min) or not np.isfinite(rm_max) or rm_max <= rm_min: raise ValueError("rm_min 和 rm_max 必须是有限数且 rm_max > rm_min")
    if not np.isfinite(oversample) or oversample <= 0: raise ValueError(f"oversample 必须是正的有限数，当前 {oversample}")
    spans = []
    for lambda2 in lambda2_sets:
        finite = np.asarray(lambda2, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if finite.size >= 2:
            span = float(np.max(finite) - np.min(finite))
            if span > 0: spans.append(span)
    if not spans: raise ValueError("自动 RM 网格至少需要两个不同的有效 λ² 频道")

    delta_lambda2 = max(spans)
    fwhm_rmsf     = 2.0 * np.sqrt(3.0) / delta_lambda2
    n_points      = max(2, int(np.ceil((rm_max - rm_min) / (fwhm_rmsf / oversample)))) + 1
    if n_points > MAX_AUTOMATIC_RM_POINTS: raise ValueError(f"自动 RM 网格需要 {n_points} 点，超过上限 {MAX_AUTOMATIC_RM_POINTS}；请缩小 RM 范围")
    rm_grid     = np.linspace(rm_min, rm_max, n_points, dtype=np.float64)
    actual_step = float(rm_grid[1] - rm_grid[0])

    return rm_grid, {
        "rm_min"            : rm_min,
        "rm_max"            : rm_max,
        "n_rm"              : int(n_points),
        "rm_step"           : actual_step,
        "delta_lambda2"     : float(delta_lambda2),
        "rmsf_fwhm"         : float(fwhm_rmsf),
        "oversample_target" : oversample,
        "samples_per_fwhm"  : float(fwhm_rmsf / actual_step),
    }


# RM 合成：对网格上的每个 RM 反旋转 Q、U，返回沿频率求和后的线偏振度曲线
#   I, Q, U : (时间, 频率)，爆发时段和有效通道内的数据，不含 NaN
#   wave    : (频率,) 的波长，m
#   rm_list : RM 网格
@njit(parallel=True)
def rm_synthesis_on_grid(I, Q, U, wave, rm_list):

    n_rm    = rm_list.size
    linear  = np.zeros(n_rm)
    I_total = np.sum(I)
    if I_total == 0: I_total = 1.0  # 全零数据的线偏振度记 0，避免除零
    for i in prange(n_rm):
        PA        = 2 * rm_list[i] * wave**2
        cos_PA    = np.cos(PA)
        sin_PA    = np.sin(PA)
        Q_C       = cos_PA * Q + sin_PA * U
        U_C       = -sin_PA * Q + cos_PA * U
        linear[i] = np.sum(np.sqrt(np.sum(Q_C, axis=1) ** 2 + np.sum(U_C, axis=1) ** 2)) / I_total

    return linear


# 按竞争峰对比度、峰位和误差给 RM 结果分类，返回 (状态, 原因)
def rm_measurement_status(rm, rm_err, contrast, rm_min, rm_max, grid_step=0.0):

    if not np.isfinite(rm) or not np.isfinite(contrast): return "invalid", "RM 或竞争峰对比度为非有限值"
    if contrast < RM_CONTRAST_THRESHOLD: return "not_detected", "主峰与竞争峰的对比度低于检出阈值"
    tolerance = max(abs(float(grid_step)) / 2, 1e-10)
    if rm <= rm_min + tolerance or rm >= rm_max - tolerance: return "boundary_peak", "主峰位于搜索边界，需要核查或扩大 RM 范围"
    if not np.isfinite(rm_err) or rm_err <= 0: return "invalid", "主峰缺少有效 RM 误差"

    return "detected", ""


# 用爆发时段内各通道的平均正强度加权，返回中心频率（MHz）
def intensity_center_freq(I_burst, freq):

    weights = np.clip(np.nanmean(I_burst, axis=0), 0, None)

    return np.average(freq, weights=weights) if np.sum(weights) > 0 else np.mean(freq)


# 计算 PA 轮廓和归一化的 Stokes 轮廓
#   I, Q, U, V : (时间, 频率)，Q、U 已按最优 RM 反旋转
#   burst_mask : (时间,) 的 bool，True 表示爆发采样点
#   freq_mask  : (频率,) 的 bool，True 表示有效通道
#   noise_mask : (时间,) 的 bool，True 表示噪声采样点
#   return     : PAT 时间序号；PAV、PAE 是 PA 及误差（度），爆发时段外和误差过大的点是 NaN；
#                profile_I、profile_L、profile_V 和 I、线偏振噪声 rms、sigma_p 均按 I 峰值归一化
def calc_pa_profile(I, Q, U, V, burst_mask, freq_mask, noise_mask):

    # 有效通道上的频率平均；归一化因子是 I 的峰值
    profile_I  = np.nanmean(I[:, freq_mask], axis=1)
    profile_Q  = np.nanmean(Q[:, freq_mask], axis=1)
    profile_U  = np.nanmean(U[:, freq_mask], axis=1)
    profile_V  = np.nanmean(V[:, freq_mask], axis=1)
    peak_I     = np.nanmax(profile_I) if np.any(np.isfinite(profile_I)) else 0.0
    normfactor = peak_I if peak_I > 0 else 1.0

    # 噪声：噪声采样点不足两个或数据完全恒定时取 1，避免后面除零
    if np.sum(noise_mask) > 1:
        rms     = np.nanstd(profile_I[noise_mask])
        sigma_Q = np.nanstd(profile_Q[noise_mask])
        sigma_U = np.nanstd(profile_U[noise_mask])
    else:
        rms = sigma_Q = sigma_U = 1.0
    if rms == 0: rms = 1.0
    if sigma_Q == 0: sigma_Q = rms
    if sigma_U == 0: sigma_U = rms

    # PA = arctan2(U, Q) / 2，误差由 Q、U 的噪声传播
    PAV               = np.rad2deg(np.arctan2(profile_U, profile_Q) / 2)
    denom             = 4 * (profile_Q**2 + profile_U**2) ** 2
    denom[denom == 0] = 1.0
    PAE               = np.rad2deg(np.sqrt((profile_Q**2 * sigma_U**2 + profile_U**2 * sigma_Q**2) / denom))
    PAV[~burst_mask]  = np.nan
    PAE[~burst_mask]  = np.nan

    # 去掉误差过大的 PA 点：阈值是爆发时段误差的中值加 2 倍标准差；只用 2 倍标准差时，误差近似恒定会把有效点全部删掉
    if np.any(np.isfinite(PAE[burst_mask])):
        bad      = PAE > np.nanmedian(PAE[burst_mask]) + 2 * np.nanstd(PAE[burst_mask])
        PAV[bad] = np.nan
        PAE[bad] = np.nan

    # 线偏振去偏修正：偏振噪声取 Q、U 噪声的方均根，低信噪比的点记 0，其余减去噪声的贡献
    sigma_p   = np.sqrt((sigma_Q**2 + sigma_U**2) / 2)
    profile_L = np.sqrt(profile_Q**2 + profile_U**2)
    if sigma_p > 0:
        low_snr             = profile_L / sigma_p <= DEBIAS_SNR
        profile_L[low_snr]  = 0
        profile_L[~low_snr] = np.sqrt(np.clip(profile_L[~low_snr] ** 2 - sigma_p**2, 0, None))

    return np.arange(I.shape[0], dtype=np.float64), PAV, PAE, profile_I / normfactor, profile_L / normfactor, profile_V / normfactor, rms / normfactor, sigma_p / normfactor


# 计算爆发时段内的线偏振度和圆偏振度，返回 (线偏振度, 误差, 圆偏振度, 误差)，单位 %
#   profile_I, profile_L, profile_V : 归一化的 Stokes 轮廓
#   burst_mask                      : (时间,) 的 bool，True 表示爆发采样点
#   rms                             : 归一化后的噪声 rms
def calc_pol_fractions(profile_I, profile_L, profile_V, burst_mask, rms):

    I_sum   = profile_I[burst_mask].sum()
    L_sum   = profile_L[burst_mask].sum()
    V_sum   = profile_V[burst_mask].sum()
    n_burst = np.count_nonzero(burst_mask)
    snr     = max(I_sum / np.sqrt(n_burst) / rms if (rms > 0 and n_burst > 0) else 1.0, 1.0)
    if I_sum <= 0: return 0.0, 0.0, 0.0, 0.0

    return L_sum / I_sum * 100, np.sqrt(1 + L_sum**2 / I_sum**2) / snr * 100, V_sum / I_sum * 100, np.sqrt(1 + V_sum**2 / I_sum**2) / snr * 100


# 画三面板偏振图：PA、Stokes 轮廓、动态谱
#   fmt : "png" 输出单个爆发的图；"pdf" 输出跨爆发的合并图（矢量 PDF，另存一张同名 PNG 供面板直接嵌入）
def plot_polarization(PAT, PAV, PAE, profile_I, profile_L, profile_V, stokes_I_2d, freq, time_reso, save_path, fmt="png"):

    nsamp, nchan = stokes_I_2d.shape
    fig          = plt.figure(figsize=(4, 5))
    gs           = gridspec.GridSpec(11, 1)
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
    ax1.set_ylabel("Intensity (a.u.)")

    ax2        = plt.subplot(gs[6:, 0])
    vmin, vmax = np.nanpercentile(stokes_I_2d, [5, 95])
    ax2.imshow(stokes_I_2d.T, cmap="mako", vmin=vmin, vmax=vmax, aspect="auto", origin="lower")
    xticks = np.linspace(0, nsamp, 6)
    ax2.set_xticks(xticks)
    ax2.set_xticklabels((xticks * time_reso * 1e3).astype(int))
    ax2.set_yticks(np.linspace(0, nchan, 6))
    ax2.set_yticklabels(np.linspace(freq[0], freq[-1], 6).astype(int))
    ax2.set_xlabel("Time (ms)")
    ax2.set_ylabel("Frequency (MHz)")

    fig.align_labels()
    if fmt == "pdf":
        plt.savefig(save_path, format="pdf", bbox_inches="tight")
        plt.savefig(os.path.splitext(save_path)[0] + ".png", format="png", dpi=200, bbox_inches="tight")
    else:
        plt.savefig(save_path, format="png", dpi=300, bbox_inches="tight")
    plt.close()


# 对一个爆发做完整的偏振分析并画图；RFI 和基线由调用方处理好
#   I, Q, U, V : (时间, 频率) 的 Stokes，已减基线，RFI 是 NaN
#   freq       : (频率,) 的频率轴，MHz
#   time_reso  : 采样间隔，s
#   burst_mask : (时间,) 的 bool，True 表示参与测量的爆发采样点；可以不连续（多峰爆发只留强的采样点）
#   freq_index : (频率,) 的 bool，True 表示该爆发的有效通道
#   noise_mask : (时间,) 的 bool，True 表示噪声采样点
#   output_dir : 图的保存目录
#   burst_idx  : 爆发编号，用于文件名
#   rm_min     : RM 搜索下界，rad m^-2；网格步长由有效通道的 λ² 覆盖自动计算
#   rm_max     : RM 搜索上界
#   make_plots : False 时只返回测量结果，不保存 burst<编号>_rm.png 和 burst<编号>_pol.png
#   return     : scalars 是结果表一行用的标量；pa_arrays 是合并图用的轮廓数组（长度都是时间采样点数，PAV、PAE 在爆发时段外是 NaN）
def analyze_pol(I, Q, U, V, freq, time_reso, burst_mask, freq_index, noise_mask, output_dir, burst_idx, rm_min=-50000, rm_max=50000, make_plots=True):

    # 1. 取出爆发采样点和有效通道，NaN 补 0 后送进 RM 合成；burst_mask 可以不连续，必须用布尔索引
    if not np.any(burst_mask): raise ValueError("burst_mask 没有有效时间采样点")
    if not np.any(freq_index): raise ValueError("freq_index 没有有效频率通道")
    wave        = C_M_S / (freq * 1e6)  # 波长，m
    burst_I     = np.nan_to_num(I[burst_mask][:, freq_index], nan=0.0)
    burst_Q     = np.nan_to_num(Q[burst_mask][:, freq_index], nan=0.0)
    burst_U     = np.nan_to_num(U[burst_mask][:, freq_index], nan=0.0)
    burst_wave  = wave[freq_index]
    center_freq = intensity_center_freq(burst_I, freq[freq_index])

    # 2. 在全搜索范围的粗网格上做 RM 合成
    rm_list, rm_grid_info = build_automatic_rm_grid(rm_min, rm_max, [burst_wave**2])
    linear_pol            = rm_synthesis_on_grid(burst_I, burst_Q, burst_U, burst_wave, rm_list)
    print(f"    自动 RM 网格: {rm_grid_info['n_rm']} 点, 步长={rm_grid_info['rm_step']:.3f} rad/m^2, RMSF FWHM={rm_grid_info['rmsf_fwhm']:.3f} rad/m^2")

    # 3. 主峰相对曲线中位数的显著性和相对竞争峰的对比度共用全曲线的 MAD 噪声
    peak_index      = np.argmax(linear_pol)
    peak            = linear_pol[peak_index]
    rm_best         = float(rm_list[peak_index])
    baseline        = np.median(linear_pol)
    noise_sigma     = np.median(np.abs(linear_pol - baseline)) * MAD_TO_SIGMA
    rm_significance = float((peak - baseline) / noise_sigma) if noise_sigma > 0 else 0.0

    # 只排除距主峰不足一个 RMSF 半高宽的局部峰，端点只比一侧，平顶取最左点
    competing       = np.abs(rm_list - rm_best) >= rm_grid_info["rmsf_fwhm"]
    competing[1:]  &= linear_pol[1:] > linear_pol[:-1]
    competing[:-1] &= linear_pol[:-1] >= linear_pol[1:]
    peaks           = linear_pol[competing]
    rm_contrast     = np.nan
    if peaks.size >= 3 and noise_sigma > 0:
        rm_contrast = float((peak - np.partition(peaks, -3)[-3:].mean()) / noise_sigma)

    # 在粗网格主峰两侧各一个步长内细化峰位，显著性和对比度沿用粗网格结果
    fine_min    = max(float(rm_min), rm_best - rm_grid_info["rm_step"])
    fine_max    = min(float(rm_max), rm_best + rm_grid_info["rm_step"])
    fine_rm     = np.linspace(fine_min, fine_max, RM_REFINE_POINTS)
    fine_linear = rm_synthesis_on_grid(burst_I, burst_Q, burst_U, burst_wave, fine_rm)
    rm_best     = float(fine_rm[np.argmax(fine_linear)])

    if make_plots:
        plt.figure(figsize=(5, 4))
        plt.plot(rm_list, linear_pol * 100, color="royalblue", alpha=0.7)
        plt.axvline(rm_best, color="red", ls="--", alpha=0.7, label=f"RM={rm_best:.1f}")
        plt.xlabel("RM (rad/m$^2$)")
        plt.ylabel("Degree of Linear Polarization (%)")
        plt.legend()
        plt.savefig(os.path.join(output_dir, f"burst{burst_idx}_rm.png"), format="png", dpi=300, bbox_inches="tight")
        plt.close()

    # 4. 按最优 RM 对全部通道做法拉第反旋转，再算 PA 轮廓和偏振度
    PA     = 2 * rm_best * wave**2
    Q_corr = np.cos(PA) * Q + np.sin(PA) * U
    U_corr = -np.sin(PA) * Q + np.cos(PA) * U

    PAT, PAV, PAE, prof_I, prof_L, prof_V, rms_norm, sigma_p = calc_pa_profile(I, Q_corr, U_corr, V, burst_mask, freq_index, noise_mask)
    lin_frac, lin_err, circ_frac, circ_err                   = calc_pol_fractions(prof_I, prof_L, prof_V, burst_mask, rms_norm)
    if make_plots: plot_polarization(PAT, PAV, PAE, prof_I, prof_L, prof_V, I, freq, time_reso, os.path.join(output_dir, f"burst{burst_idx}_pol.png"))

    # 5. 去偏 L 在时间门内求和，独立采样的 Q、U 噪声按方差累加
    rm_err = np.nan
    if np.isfinite(rm_contrast) and rm_contrast >= RM_CONTRAST_THRESHOLD and sigma_p > 0:
        snr_l = prof_L[burst_mask].sum() / (sigma_p * np.sqrt(np.count_nonzero(burst_mask)))
        if snr_l > 0: rm_err = float(rm_grid_info["rmsf_fwhm"] / (2.0 * snr_l))
    rm_status, rm_error_reason = rm_measurement_status(rm_best, rm_err, rm_contrast, rm_min, rm_max, rm_grid_info["rm_step"])
    if rm_error_reason: print(f"    {rm_error_reason} (rm_contrast={rm_contrast:.2f})")

    scalars = {
        "rm_status"                 : rm_status,
        "rm_error_reason"           : rm_error_reason,
        "rm_search_min"             : float(rm_min),
        "rm_search_max"             : float(rm_max),
        "rm_contrast_threshold"     : RM_CONTRAST_THRESHOLD,
        "rm"                        : rm_best,
        "rm_err"                    : rm_err,
        "rm_contrast"               : rm_contrast,
        "rm_significance"           : rm_significance,
        "rm_grid_size"              : rm_grid_info["n_rm"],
        "rm_grid_step"              : rm_grid_info["rm_step"],
        "rm_rmsf_fwhm"              : rm_grid_info["rmsf_fwhm"],
        "rm_grid_samples_per_fwhm"  : rm_grid_info["samples_per_fwhm"],
        "linear_frac"               : lin_frac,
        "linear_frac_err"           : lin_err,
        "circular_frac"             : circ_frac,
        "circular_frac_err"         : circ_err,
        "center_freq"               : center_freq,
    }

    return scalars, {"PAT": PAT, "PAV": PAV, "PAE": PAE, "profile_I": prof_I, "profile_L": prof_L, "profile_V": prof_V}

# fmt: on
