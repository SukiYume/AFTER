# fmt: off

# 爆发的流量性质：由 Stokes I 计算到达时间、峰值流量、fluence、等效宽度、信噪比、频率范围和带宽。
#   1. 检测框内的有效通道取频率平均，得到时间轮廓；框外的噪声采样点给出背景均值和标准差。
#   2. 峰值、到达时间、信噪比和 fluence 直接由时间轮廓得到，统计误差用噪声采样点的 bootstrap 估计，系统误差来自增益误差。
#   3. 时间轮廓和频谱各拟合一个高斯，独立给出宽度和带宽。
# 数据不满足测量条件时不报错，返回 properties_status = "invalid" 的结果并写明原因，测量值是 NaN。

import numpy as np
from scipy.optimize import curve_fit

FWHM_PER_SIGMA  = 2.3548200  # 高斯的 FWHM 与 sigma 之比，2√(2 ln 2)
PROPERTY_FIELDS = (          # 测量字段；数据无效时这些字段都是 NaN
    "toa_mjd", "flux_peak", "flux_err", "flux_err_sys", "fluence", "fluence_err", "fluence_err_sys", "width", "width_err",
    "width_gauss", "width_gauss_err", "snr", "freq_low", "freq_high", "bandwidth", "bandwidth_gauss", "bandwidth_gauss_err",
)


# 一维高斯加常数：amp * exp(-(x - mu)^2 / (2 sigma^2)) + offset
def gaussian(x, amp, mu, sigma, offset):

    return amp * np.exp(-((x - mu) ** 2) / (2 * sigma**2)) + offset


# 对一条轮廓拟合一维高斯，返回 FWHM 及其 1σ 误差，单位与 x 相同；有限点少于 4 个或拟合失败时返回 (NaN, NaN)
#   x : 自变量，时间 (ms) 或频率 (MHz)
#   y : 已减去背景的强度轮廓
def fit_gaussian(x, y):

    finite = np.isfinite(y) & np.isfinite(x)
    if np.sum(finite) < 4: return np.nan, np.nan
    order  = np.argsort(x[finite])
    xf, yf = x[finite][order], y[finite][order]

    # 初值：幅度取峰值减中值，中心取峰值位置，sigma 由半高以上的范围估计，至少一个步长
    med      = np.median(yf)
    peak_val = np.max(yf)
    amp0     = peak_val - med
    above    = np.where(yf > (peak_val + med) / 2)[0]
    sigma0   = (xf[above[-1]] - xf[above[0]]) / 2.355 if above.size >= 2 else (xf[-1] - xf[0]) / 4
    sigma0   = max(sigma0, np.abs(xf[1] - xf[0]))

    # 参数边界：中心可以超出数据范围半个跨度，sigma 在十分之一步长和整个跨度之间
    dx        = xf[-1] - xf[0]
    bounds_lo = [0, xf[0] - 0.5 * dx, np.abs(xf[1] - xf[0]) * 0.1, med - 3 * np.ptp(yf)]
    bounds_hi = [amp0 * 5, xf[-1] + 0.5 * dx, dx, med + 3 * np.ptp(yf)]
    try:
        popt, pcov = curve_fit(gaussian, xf, yf, p0=[amp0, xf[np.argmax(yf)], sigma0, med], bounds=(bounds_lo, bounds_hi), maxfev=5000)
    except (RuntimeError, ValueError):  # 不收敛，或初值落在边界之外
        return np.nan, np.nan
    if not np.all(np.isfinite(popt)) or popt[0] <= 0 or popt[2] <= 0: return np.nan, np.nan

    return float(FWHM_PER_SIGMA * popt[2]), float(FWHM_PER_SIGMA * np.sqrt(np.diag(pcov))[2])


# 数据无效时的结果：测量字段都是 NaN，保留原因和有效样本数
def invalid_properties(reason, valid_channel_count=0, noise_sample_count=0):

    return {
        **dict.fromkeys(PROPERTY_FIELDS, np.nan),
        "properties_status"       : "invalid",
        "properties_error_reason" : reason,
        "valid_channel_count"     : int(valid_channel_count),
        "noise_sample_count"      : int(noise_sample_count),
    }


# 只对有限值求平均，整条都没有有限值时结果是 NaN
def finite_mean(data, axis):

    finite = np.isfinite(data)
    count  = np.sum(finite, axis=axis)
    total  = np.sum(np.where(finite, data, 0.0), axis=axis)

    return np.divide(total, count, out=np.full_like(total, np.nan, dtype=float), where=count > 0)


# 计算一个爆发的流量性质
#   stokes_I     : (时间, 频率) 的 Stokes I，Jy，可以含 NaN
#   freq         : (频率,) 的频率轴，MHz
#   time_reso    : 采样间隔，s
#   file_mjd     : 文件第 0 个采样的 MJD
#   burst_region : 爆发区域字典，含 time_start、time_end、freq_start、freq_end
#   noise_mask   : (时间,) 的 bool，True 表示噪声采样点
#   rfi_mask     : (时间, 频率) 的 bool，True 表示 RFI 像素
#   freq_index   : (频率,) 的 bool，True 表示可以参与频率积分的通道
#   gain         : (频率,) 的增益，K/Jy；与 gain_err 一起用来算系统误差，为 None 时系统误差记 0
#   gain_err     : (频率,) 的增益系统误差，K/Jy
#   n_boot       : bootstrap 重采样次数
#   rng          : 随机数发生器；None 时新建一个
#   return       : 结果字典：properties_status、原因、有效通道数、噪声采样点数，以及 PROPERTY_FIELDS 中的各个测量值
def calc_burst_properties(stokes_I, freq, time_reso, file_mjd, burst_region, noise_mask, rfi_mask, freq_index, gain=None, gain_err=None, n_boot=200, rng=None):

    stokes_I     = np.asarray(stokes_I, dtype=float)
    freq         = np.asarray(freq, dtype=float)
    noise_mask   = np.asarray(noise_mask, dtype=bool)
    rfi_mask     = np.asarray(rfi_mask, dtype=bool)
    nsamp, nchan = stokes_I.shape
    ts, te       = burst_region["time_start"], burst_region["time_end"]
    fs, fe       = burst_region["freq_start"], burst_region["freq_end"]
    if not (0 <= ts < te <= nsamp and 0 <= fs < fe <= nchan): return invalid_properties("检测区域为空或越出数据范围")
    if not np.isfinite(time_reso) or time_reso <= 0 or not np.isfinite(file_mjd): return invalid_properties("时间分辨率或文件起始 MJD 无效")

    # 1. 有效通道：检测框内、调用方允许、频率有效，并且在爆发时段里有有限数据
    data                     = stokes_I.copy()
    data[rfi_mask]           = np.nan
    data[~np.isfinite(data)] = np.nan
    selected                 = np.zeros(nchan, dtype=bool)
    selected[fs:fe]          = True
    selected                &= np.asarray(freq_index, dtype=bool)
    selected                &= np.isfinite(freq) & (freq > 0)
    selected                &= np.any(np.isfinite(data[ts:te]), axis=0)
    valid_channel_count      = int(np.count_nonzero(selected))
    if not valid_channel_count: return invalid_properties("标注频带内没有有效通道")

    # 2. 时间轮廓（有效通道的平均，Jy）和背景统计
    mean_profile       = finite_mean(data[:, selected], axis=1)
    noise_profile      = mean_profile[noise_mask & np.isfinite(mean_profile)]
    noise_sample_count = int(noise_profile.size)
    if noise_sample_count < 2: return invalid_properties("有效背景采样点少于 2", valid_channel_count, noise_sample_count)
    noise_mean = np.mean(noise_profile)
    noise_std  = np.std(noise_profile)
    if not np.isfinite(noise_std) or noise_std <= 0: return invalid_properties("背景标准差无效或为零", valid_channel_count, noise_sample_count)
    burst_profile = mean_profile[ts:te]
    if not np.all(np.isfinite(burst_profile)): return invalid_properties("爆发时间轮廓含缺测采样", valid_channel_count, noise_sample_count)

    # 3. 峰值流量、到达时间、信噪比和 fluence；各采样点的净流量密度求和后乘采样间隔 (ms)，得到 Jy ms
    peak_idx  = np.nanargmax(burst_profile)
    flux_peak = burst_profile[peak_idx] - noise_mean
    toa_mjd   = file_mjd + (ts + peak_idx) * time_reso / 86400.0
    snr       = flux_peak / noise_std
    fluence   = np.nansum(burst_profile - noise_mean) * (time_reso * 1e3)

    # 4. 统计误差：从噪声采样点里有放回地抽出与爆发等长的一段，重复 n_boot 次，取峰值和 fluence 的标准差
    n_burst = te - ts
    rng     = np.random.default_rng() if rng is None else rng
    if n_burst <= noise_profile.size:
        boot_peaks    = np.zeros(n_boot)
        boot_fluences = np.zeros(n_boot)
        for b in range(n_boot):
            boot_prof        = noise_profile[rng.integers(0, noise_profile.size, n_burst)]
            boot_peaks[b]    = np.max(boot_prof)
            boot_fluences[b] = np.sum(boot_prof - noise_mean) * (time_reso * 1e3)
        flux_err    = np.std(boot_peaks)
        fluence_err = np.std(boot_fluences)
    else:  # 噪声采样点比爆发还短时，直接用背景标准差
        flux_err    = noise_std
        fluence_err = noise_std * np.sqrt(n_burst) * (time_reso * 1e3)

    # 5. 系统误差：有效通道的平均增益和增益误差给出相对误差因子 gain × (1/gain − 1/(gain + gain_err))
    flux_err_sys = fluence_err_sys = 0.0
    if gain is not None and gain_err is not None:
        mean_gain       = float(np.mean(gain[selected]))
        mean_gain_err   = float(np.mean(gain_err[selected]))
        sys_factor      = mean_gain * (1.0 / mean_gain - 1.0 / (mean_gain + mean_gain_err)) if mean_gain > 0 and (mean_gain + mean_gain_err) > 0 else 0.0
        flux_err_sys    = abs(flux_peak * sys_factor)
        fluence_err_sys = abs(fluence * sys_factor)

    # 6. 等效宽度 (ms) = fluence / 峰值流量；统计误差与系统误差线性相加后再传播
    width     = fluence / flux_peak if flux_peak > 0 else 0.0
    width_err = (
        width * np.sqrt(((fluence_err + fluence_err_sys) / fluence) ** 2 + ((flux_err + flux_err_sys) / flux_peak) ** 2)
        if flux_peak > 0 and fluence > 0
        else 0.0
    )

    # 7. 高斯拟合：框内每个通道减去自己的背景均值，沿频率积分得到时间轮廓，沿时间积分得到频谱
    background        = finite_mean(data[noise_mask], axis=0)
    gaussian_selected = selected & np.isfinite(background) & np.all(np.isfinite(data[ts:te]), axis=0)
    component         = data[ts:te, gaussian_selected] - background[gaussian_selected]
    width_gauss       = width_gauss_err = bandwidth_gauss = bandwidth_gauss_err = np.nan
    if np.any(gaussian_selected):
        channel_width                        = np.abs(np.gradient(freq)) if freq.size > 1 else np.ones_like(freq)
        width_gauss, width_gauss_err         = fit_gaussian(
            np.arange(te - ts, dtype=float) * time_reso * 1e3,
            np.sum(component * channel_width[gaussian_selected], axis=1),
        )
        bandwidth_gauss, bandwidth_gauss_err = fit_gaussian(freq[gaussian_selected], np.sum(component, axis=0) * time_reso * 1e3)

    return {
        "properties_status"       : "ok",
        "properties_error_reason" : "",
        "valid_channel_count"     : valid_channel_count,
        "noise_sample_count"      : noise_sample_count,
        "toa_mjd"                 : float(toa_mjd),
        "flux_peak"               : float(flux_peak),
        "flux_err"                : float(flux_err),
        "flux_err_sys"            : float(flux_err_sys),
        "fluence"                 : float(fluence),
        "fluence_err"             : float(fluence_err),
        "fluence_err_sys"         : float(fluence_err_sys),
        "width"                   : float(width),
        "width_err"               : float(width_err),
        "width_gauss"             : float(width_gauss),
        "width_gauss_err"         : float(width_gauss_err),
        "snr"                     : float(snr),
        "freq_low"                : float(min(freq[fs], freq[fe - 1])),
        "freq_high"               : float(max(freq[fs], freq[fe - 1])),
        "bandwidth"               : float(max(freq[fs], freq[fe - 1]) - min(freq[fs], freq[fe - 1])),
        "bandwidth_gauss"         : float(bandwidth_gauss),
        "bandwidth_gauss_err"     : float(bandwidth_gauss_err),
    }

# fmt: on
