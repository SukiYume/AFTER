# fmt: off

# RFI 标记：找出持续污染的频率通道和孤立的异常像素，定标、检测、分析三个阶段共用。
#   1. cal_rfi：像素级用中值和 MAD 找孤立异常点；通道级在噪声时段上用熵或 FFT 找持续污染的通道。
#   2. robust_channel_mask：在噪声时段上按三种稳健时间统计量，找相对邻近通道偏高的窄带污染。
# 各阶段的差别只在传入的 noise_mask：定标时信号位置未知，整段数据都当作噪声；检测和分析时传非 burst 时段。

import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import entropy, median_abs_deviation

PIXEL_SIGMA          = 50      # 像素偏离中值超过这么多倍 MAD 记为孤立异常点
CHANNEL_SIGMA        = 20      # 通道的熵或均值偏离中值超过这么多倍 MAD 记为 RFI 通道
FFT_PERCENTILE       = 99      # FFT 方法：最大幅度高于这个百分位的通道记为 RFI 通道
NOISE_BLOCK_FRACTION = 0.5     # 时间下采样后，块内噪声采样点超过这个比例才算噪声块
MIN_NOISE_SAMPLES    = 3       # 噪声采样点少于这个数时不做通道级判断
MAD_TO_SIGMA         = 1.4826  # 正态分布下 MAD 到标准差的换算系数
TAIL_PERCENTILE      = 99      # robust_channel_mask 的第三种统计量：绝对残差的这个百分位
METRIC_FLOOR         = 1e-6    # 取对数前的下限，相对各通道统计量的中值


# 用中值和 MAD 标记异常点，返回与 data 同形的 bool；MAD 对少量离群点比标准差稳健
def z_score_flagger(data, sigma):

    med = np.nanmedian(data)
    mad = median_abs_deviation(np.ravel(data), nan_policy="omit")

    return np.abs(data - med) > sigma * mad


# 通用 RFI 标记：像素级找孤立异常点，通道级在噪声时段上找持续污染的通道
#   data       : (时间, 频率) 的 Stokes I 或定标后功率；函数内先复制，不改原数组
#   noise_mask : (时间,) 的 bool，True 表示噪声采样点
#   down_time  : 通道级判断前的时间下采样倍率，加速并平滑随机涨落
#   down_freq  : 通道级判断前的频率下采样倍率
#   fft        : False 用熵方法；True 用 FFT 最大幅度法，适合明显的周期性 RFI
#   return     : rfi_channel 是 (频率,) 的 bool，rfi_pixel 是 (时间, 频率) 的 bool
def cal_rfi(data, noise_mask, down_time=1, down_freq=1, fft=False):

    work = np.array(data, dtype=np.float32, copy=True)

    # 像素级：在原始分辨率上找孤立异常点，并换成全局中值，不让它影响通道级统计
    centered        = work - np.nanmean(work, axis=0, keepdims=True)
    rfi_pixel       = z_score_flagger(centered, sigma=PIXEL_SIGMA)
    work[rfi_pixel] = np.nanmedian(work)

    # 下采样：截断到 down_time、down_freq 的整数倍后取块均值
    nsamp, nchan = work.shape
    nt, nf       = nsamp // down_time, nchan // down_freq
    if nt == 0 or nf == 0: return np.zeros(nchan, dtype=bool), rfi_pixel
    work_ds  = work[: nt * down_time, : nf * down_freq].reshape(nt, down_time, nf, down_freq).mean(axis=(1, 3))
    noise_ds = noise_mask[: nt * down_time].reshape(nt, down_time).mean(axis=1) > NOISE_BLOCK_FRACTION
    if noise_ds.sum() < MIN_NOISE_SAMPLES: return np.zeros(nchan, dtype=bool), rfi_pixel

    # 通道级：在噪声块上用熵或 FFT 找持续污染的通道
    ds_noise = work_ds[noise_ds]
    if fft:
        mag      = np.max(np.abs(np.fft.fft(ds_noise, axis=0)[1:]), axis=0)
        chan_bad = mag > np.nanpercentile(mag, FFT_PERCENTILE)
    else:
        ent            = entropy(np.exp(-ds_noise), axis=0)
        chan_bad       = z_score_flagger(ent, sigma=CHANNEL_SIGMA)
        base           = np.mean(ds_noise, axis=0)
        base[chan_bad] = np.nanmedian(base)
        chan_bad       = chan_bad | z_score_flagger(base, sigma=CHANNEL_SIGMA)

    rfi_channel                   = np.zeros(nchan, dtype=bool)
    rfi_channel[: nf * down_freq] = np.repeat(chan_bad, down_freq)

    return rfi_channel, rfi_pixel


# 标记持续的窄带 RFI，只返回通道级掩码，用于 RM 和偏振测量前的清理
# cal_rfi 的熵方法擅长抓很强的坏通道；只在 Q/U 中明显、或只比邻近通道略高的窄带污染由本函数补上
#   data         : (时间, 频率) 或 (Stokes, 时间, 频率)，已按通道减去非 burst 基线
#   noise_mask   : (时间,) 的 bool，True 表示用于估计 RFI 的非 burst 采样点
#   sigma        : 去掉局部趋势后的离群阈值，越小屏蔽越多；不是正的有限数时不屏蔽任何通道
#   local_window : 频率方向局部中值的窗口宽度，修正为不小于 3 的奇数
#   grow         : 每个坏通道向两侧扩展的通道数，用来覆盖泄漏
#   return       : (频率,) 的 bool，True 表示后续分析应整通道屏蔽
def robust_channel_mask(data, noise_mask, sigma=6.0, local_window=31, grow=1):

    planes = np.asarray(data, dtype=np.float64)
    if planes.ndim == 2: planes = planes[np.newaxis, ...]
    noise_mask = np.asarray(noise_mask, dtype=bool)
    if np.count_nonzero(noise_mask) < MIN_NOISE_SAMPLES: return np.zeros(planes.shape[2], dtype=bool)

    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0: return np.zeros(planes.shape[2], dtype=bool)
    local_window = max(3, int(local_window))
    if local_window % 2 == 0: local_window += 1
    grow = max(0, int(grow))

    # 每个 Stokes 各算三种时间统计量：MAD、相邻时间差的 MAD、绝对残差的高百分位
    combined = np.zeros(planes.shape[2], dtype=bool)
    for plane in planes:
        noise    = plane[noise_mask]
        residual = noise - np.nanmedian(noise, axis=0, keepdims=True)
        diff     = np.diff(residual, axis=0)
        metrics  = (
            MAD_TO_SIGMA * np.nanmedian(np.abs(residual), axis=0),
            MAD_TO_SIGMA * np.nanmedian(np.abs(diff - np.nanmedian(diff, axis=0, keepdims=True)), axis=0),
            np.nanpercentile(np.abs(residual), TAIL_PERCENTILE, axis=0),
        )

        # 每种统计量先除去频率方向的局部中值趋势，再用全带宽 MAD 找正向离群的通道
        for metric in metrics:
            positive = metric[np.isfinite(metric) & (metric > 0)]
            if positive.size == 0: continue
            floor         = max(float(np.nanmedian(positive)) * METRIC_FLOOR, np.finfo(np.float64).tiny)
            log_metric    = np.log10(np.maximum(metric, floor))
            excess        = log_metric - median_filter(log_metric, size=local_window, mode="nearest")
            center_excess = np.nanmedian(excess)
            scale         = MAD_TO_SIGMA * np.nanmedian(np.abs(excess - center_excess))
            if not np.isfinite(scale) or scale <= 0: continue
            combined |= excess > center_excess + sigma * scale

    if grow > 0 and np.any(combined):
        combined = np.convolve(combined.astype(np.int16), np.ones(2 * grow + 1, dtype=np.int16), mode="same") > 0

    return combined

# fmt: on
