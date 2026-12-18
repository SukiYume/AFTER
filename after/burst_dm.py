# fmt: off

# DM 精化搜索：用相干功率谱方法在切片 DM 附近找出让脉冲结构最锐利的 DM。算法来自 DM_phase。
#   1. 数据已在切片阶段按 dm_zero 消过色散，这里以它为零点，在 ±dm_range 内逐个试验 DM 做差分消色散。
#   2. 每个试验 DM 计算相干功率谱：各通道 FFT 后只留相位，沿频率求和取模平方；脉冲对齐得越好，高涨落频率处的相干功率越大。
#   3. 按涨落频率的平方加权求和得到 DM 曲线，用解析的噪声期望和方差换成信噪比曲线。
#   4. 在 DM 曲线峰值附近做加权多项式拟合，极大值位置是最优 DM，曲率给出误差。
# 输出：analyze_dm 返回 dm、dm_err 和状态，并保存 burst<编号>_dm.png。

import os

import numpy as np
import scipy.signal
from numpy.fft import fft

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import DISPERSION_CONSTANT

POLY_ORDER = 6  # DM 曲线峰值拟合的多项式阶数；数据点少于 7 个时自动降阶


# 按给定 DM 对 (频率, 时间) 的 waterfall 做消色散：每个通道循环移位，以最后一个通道的频率为参考
#   wfall : (频率, 时间)
#   dm    : 色散量，pc cm^-3，可以为负
#   freq  : (频率,) 的频率轴，MHz
#   dt    : 采样间隔，s
def dedisperse_waterfall(wfall, dm, freq, dt):

    shift  = (DISPERSION_CONSTANT * dm * (freq[-1] ** -2 - freq**-2) / dt).round().astype(int)
    dedisp = np.zeros_like(wfall)
    for i, row in enumerate(wfall):
        dedisp[i] = np.roll(row, shift[i])

    return dedisp


# 计算相干功率谱：各通道 FFT 后除以幅值只留相位，沿频率求和取模平方；返回前一半涨落频率，(时间 // 2,)
def coherent_power_spectrum(waterfall):

    ft            = fft(waterfall, axis=-1)
    amp           = np.abs(ft)
    amp[amp == 0] = 1  # 幅值为 0 的分量不贡献相位，除数取 1 避免除零

    return (np.abs(np.sum(ft / amp, axis=0)) ** 2)[: waterfall.shape[1] // 2]


# 由各试验 DM 的相干功率谱计算 DM 曲线及其信噪比
#   power_spectra  : (涨落频率, 试验 DM) 的相干功率谱
#   dpower_spectra : 按涨落频率序号的平方加权后的功率谱，形状相同
#   nchan          : 频率通道数
#   return         : dm_curve 加权功率曲线、dm_c_err 它的误差、snr_curve 信噪比曲线，长度都是试验 DM 的个数
def get_dm_curve(power_spectra, dpower_spectra, nchan):

    n, m   = power_spectra.shape
    _, Y   = np.meshgrid(np.arange(m), np.arange(n))  # Y 是每个元素的涨落频率序号
    num_el = (n - Y).astype(float)

    # 每个试验 DM 各自选截断频率：截断以上的功率方差最小处，再沿 DM 方向平滑
    S                 = np.divide(np.sum(power_spectra, axis=0).T - np.cumsum(power_spectra, axis=0), num_el)
    S2                = np.divide(np.sum(power_spectra**2, axis=0).T - np.cumsum(power_spectra**2, axis=0), num_el)
    var_sm            = scipy.signal.convolve2d(np.divide((S2 - S**2), num_el), np.ones([9, 3]) / 27, mode="same", boundary="wrap")
    idx_c             = np.convolve(np.argmin(var_sm[:-10, :], axis=0), np.ones(3) / 3.0, mode="same").astype(int)
    idx_c[idx_c == 0] = 1

    # 截断以下的加权功率求和，并减去噪声期望、除以噪声标准差。I4_sum 沿用 DM_phase 的写法，不是四次幂和的标准闭式
    cutoff      = np.ones([n, 1]) * idx_c
    I2_sum      = np.multiply(np.multiply(idx_c, idx_c + 1), 2 * idx_c + 1) / 6
    I4_sum      = np.multiply(np.multiply(np.multiply(idx_c, idx_c + 1), 2 * idx_c + 1), 3 * idx_c + 3 * idx_c - 1) / 30
    dm_curve    = np.multiply(Y <= cutoff, dpower_spectra).sum(axis=0)
    dn_term     = np.multiply(Y <= cutoff, np.multiply(power_spectra, dpower_spectra)).sum(axis=0)
    Noise_curve = np.multiply(2.0 * nchan * np.ones(np.shape(idx_c)), I2_sum)
    dm_c_err    = (2.0 * nchan**2 * I4_sum + 1.0 * dn_term) ** 0.5
    Dem         = (2.0 * nchan**2 * (I4_sum + 2.0 * I2_sum)) ** 0.5
    snr_curve   = np.divide((dm_curve - 1.0 * Noise_curve), Dem)

    snr_curve[np.isnan(snr_curve)] = 0.0  # 分母为 0 得到的 NaN 记为 0

    return dm_curve, dm_c_err, snr_curve


# 对 DM 曲线的峰值附近做加权多项式拟合，返回极大值的位置和它的误差；范围内没有极大值时返回 (x 的均值, 0)
#   x, y : 试验 DM 和对应的曲线值
#   err  : 残差的下限
#   w    : 拟合权重
def poly_max(x, y, err, w):

    n   = np.linalg.matrix_rank(np.vander(y)) if np.shape(x)[0] < POLY_ORDER + 1 else POLY_ORDER
    dx  = x - x.mean()
    p   = np.polyfit(dx, y, n, w=w)
    err = max((np.sum(np.multiply(w, (y - np.polyval(p, dx)) ** 2.0)) / np.sum(w)) ** 0.5, err)

    # 导数的根里取实数、在数据范围内、二阶导为负的，其中多项式值最大的是峰值；误差由峰值处的曲率给出
    ddp       = np.polyder(np.polyder(p))
    cands     = np.roots(np.polyder(p))
    first_cut = cands[(cands.imag == 0) & (cands.real >= min(dx)) & (cands.real <= max(dx)) & (np.polyval(ddp, cands) < 0)]
    if first_cut.size == 0: return float(x.mean()), 0.0
    best = np.real(first_cut[np.polyval(p, first_cut).argmax()])

    return float(best + x.mean()), np.sqrt(np.abs(2.0 * err / np.polyval(ddp, best)))


# 用相干相位法搜索最优 DM
#   stokes_I_2d   : (时间, 频率) 的 Stokes I，已在 dm_zero 处消过色散
#   freq          : (频率,) 的频率轴，MHz
#   time_reso     : 采样间隔，s
#   dm_zero       : 切片阶段使用的 DM，pc cm^-3
#   dm_range      : 搜索范围是 dm_zero ± dm_range
#   dm_step       : 搜索步长
#   snr_threshold : 信噪比低于这个值的试验 DM 在拟合中被压低
#   return        : dm_best、dm_err、试验 DM 列表、用于画图的 DM 曲线
def dm_phase_search(stokes_I_2d, freq, time_reso, dm_zero, dm_range=10.0, dm_step=0.1, snr_threshold=5.0):

    # 1. 每个试验 DM 的相干功率谱；DM 增量的网格左闭右开
    waterfall     = stokes_I_2d.T.copy()
    nchan         = waterfall.shape[0]
    nbin          = waterfall.shape[1] // 2
    delta_list    = np.arange(-dm_range, dm_range, dm_step)
    dm_list       = dm_zero + delta_list
    power_spectra = np.zeros([nbin, len(delta_list)])
    for i, ddm in enumerate(delta_list):
        power_spectra[:, i] = coherent_power_spectrum(dedisperse_waterfall(waterfall, ddm, freq, time_reso))

    # 2. DM 曲线和拟合权重：信噪比不够的试验 DM，曲线值和权重都压低一百万倍
    dm_curve, dm_c_err, snr_curve = get_dm_curve(power_spectra, power_spectra * np.arange(0, nbin)[:, np.newaxis] ** 2, nchan)
    low_snr                       = snr_curve < snr_threshold
    dm_curve[low_snr]             = dm_curve[low_snr] / 1e6
    weight                        = snr_curve.copy()
    weight[low_snr]               = 1 / 1e6

    # 3. 拟合范围：曲线高于峰值一半的点，不足 5 个时依次放宽到四分之一、十分之一；以这些点的中心向两侧各取一个跨度
    heavy = np.flatnonzero(dm_curve > 0.5 * dm_curve.max())
    if len(heavy) < 5: heavy = np.flatnonzero(dm_curve > 0.25 * dm_curve.max())
    if len(heavy) < 5: heavy = np.flatnonzero(dm_curve > 0.1 * dm_curve.max())
    center = np.mean(heavy)
    width  = np.max(heavy) - np.min(heavy)
    start  = max(int(heavy[np.argmin(np.absolute((center - width) - heavy))]), 0)
    stop   = min(int(heavy[np.argmin(np.absolute((center + width) - heavy))]), dm_curve.size)
    fit    = np.arange(start, stop)

    dm_best, dm_err = poly_max(dm_list[fit], dm_curve[fit], np.max(dm_c_err), weight[fit] / np.sum(weight[fit]))

    return dm_best, dm_err, dm_list, dm_curve


# 对一个爆发做 DM 精化搜索并画图；搜索失败时返回 NaN 和失败状态，不把名义 DM 当作测量结果
#   stokes_I     : (时间, 频率) 的 Stokes I，已减基线，RFI 是 NaN
#   freq         : (频率,) 的频率轴，MHz
#   time_reso    : 采样间隔，s
#   dm_zero      : 切片阶段使用的 DM
#   burst_region : 爆发区域字典，用它的 time_start、time_end
#   output_dir   : 图的保存目录
#   burst_idx    : 爆发编号，用于文件名
#   return       : 字典：dm、dm_err、dm_status（ok 或 failed）、dm_error_reason
def analyze_dm(stokes_I, freq, time_reso, dm_zero, burst_region, output_dir, burst_idx, dm_range=10.0, dm_step=0.1, snr_threshold=5.0):

    # 爆发区间向两侧各外扩半个宽度，至少 50 个采样点；NaN 补 0
    ts, te  = burst_region["time_start"], burst_region["time_end"]
    pad     = max((te - ts) // 2, 50)
    dm_data = np.nan_to_num(stokes_I[max(0, ts - pad) : min(stokes_I.shape[0], te + pad)].copy(), nan=0.0)
    try:
        dm_best, dm_err, dm_list, dm_curve = dm_phase_search(dm_data, freq, time_reso, dm_zero, dm_range=dm_range, dm_step=dm_step, snr_threshold=snr_threshold)
        if not (np.isfinite(dm_best) and np.isfinite(dm_err)):
            raise ValueError(f"DM search returned non-finite values: dm={dm_best}, dm_err={dm_err}")  # 这条信息会写进结果表的 dm_error_reason 列
        plt.figure(figsize=(5, 4))
        plt.plot(dm_list, dm_curve, color="royalblue", alpha=0.7)
        plt.axvline(dm_best, color="red", ls="--", alpha=0.7, label=f"DM={dm_best:.3f}$\\pm${dm_err:.3f}")
        plt.axvspan(dm_best - dm_err, dm_best + dm_err, alpha=0.1, color="red")
        plt.xlim(dm_list[0], dm_list[-1])  # 窄带爆发的 dm_err 可能远大于搜索范围，锁定横轴以免曲线被压成一条竖线
        plt.xlabel("DM (pc cm$^{-3}$)")
        plt.ylabel("Coherent Power (a.u.)")
        plt.legend()
        plt.savefig(os.path.join(output_dir, f"burst{burst_idx}_dm.png"), format="png", dpi=300, bbox_inches="tight")
        plt.close()
    except Exception as e:  # 数值算法在弱信号上有多种失败方式，统一记为这个爆发的 DM 测量失败，分析继续
        print(f"    DM 搜索失败: {e}")
        return {"dm": np.nan, "dm_err": np.nan, "dm_status": "failed", "dm_error_reason": f"{type(e).__name__}: {e}"}

    return {"dm": float(dm_best), "dm_err": float(dm_err), "dm_status": "ok", "dm_error_reason": ""}

# fmt: on
