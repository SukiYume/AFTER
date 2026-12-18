# fmt: off

# 流量与偏振定标：把切片 H5 定标成 Jy 单位的 Stokes I/Q/U/V，下采样、标记 RFI 后保存为 _cal.h5。
#   1. 读 BURST_DIR 中的切片 H5，按文件名里的波束编号分组。
#   2. 每个波束用目录中的 _0001.fits 折叠噪声管得到 noise_cal，并从 npz 读出该波束的噪声管温度 t_cal (K)。
#   3. 每个切片用 noise_cal 做偏振定标，乘 t_cal / (2 × 增益) 换成 Jy；两路 AA/BB 数据只有 Stokes I 可用于科学分析。
#   4. 可选的中心裁剪和时间、频率下采样；把整段数据当作噪声标记 RFI；画一张快视图；写 _cal.h5。
# 保存的 data 没有减基线，也没有抹掉 RFI；rfi_mask 和 rfi_channel 作为辅助信息一并保存，分析阶段会用真正的噪声时段重新标记 RFI 并减基线。
# 下采样规则：
#   - 画图倍率自动计算：频率向 512 通道看齐，时间向 49.152 us × 8 看齐；例如 49.152 us、4096 通道的数据是 (8, 8)。
#   - 保存倍率 down_time、down_freq 默认等于画图倍率。保存分辨率更高时，画图再做整数倍下采样；已经更低时，画图直接用保存分辨率。
#   - target_time_reso 按每个文件的原始采样间隔自动选 down_time，目标必须是原始采样间隔的整数倍，与 down_time 不能同时给。
#   - time_crop_samples 在下采样之前，从原始时间轴中心裁出这么多采样点；这时 down_time 默认为 1，画图直接用保存分辨率。
#   - output_time_samples 在定标和下采样之后，从时间轴中心保留这么多点，与 time_crop_samples 不能同时给。
# 输出：OUTPUT_DIR 下每个切片一个 _cal.h5 和一张 .jpg 快视图，外加噪声管诊断图；_cal.h5 已存在时跳过。
# 运行：python calibration.py；路径、坐标、分辨率和进程数在底部配置。批量处理用 batch_processing/batch_calibration.py。

import os, re
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import h5py
from astropy.io import fits
from astropy.utils import iers
iers.conf.auto_download = False  # 计算节点通常不联网，不去下载 IERS 表
iers.conf.auto_max_age  = None   # 允许现有的 IERS 表用于较新的观测日期

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns  # noqa: F401  导入时注册 mako 色表
from matplotlib import gridspec

from . import DEFAULT_CAL_NPZ
from .calibration_noise import DEFAULT_NOISE_PERIOD_S, fold_noise_cal
from .rfi import cal_rfi
from .zenith_angle import get_gain, get_za

PLOT_TARGET_TIME_RESO = 49.152e-6 * 8  # 画图的目标时间分辨率，s
PLOT_TARGET_NCHAN     = 512            # 画图的目标频率通道数
MIN_NOISE_CAL         = 0.05           # noise_cal 不高于这个值的通道视为没有噪声管响应，定标系数置 0


# 找出目录中指定波束的定标 FITS（文件名以 _0001.fits 结尾并含 Mxx），找不到返回 None
def find_cal_fits(directory, beam):

    for fname in sorted(os.listdir(directory)):
        if fname.endswith("_0001.fits") and f"M{beam:02d}" in fname: return os.path.join(directory, fname)

    return None


# 从 npz 读出一个波束的噪声管温度，并按整数倍合并或展开到 nchan 个通道，返回 (2, nchan)，单位 K
def load_t_cal(cal_npz_path, beam, nchan):

    t_cal = np.load(cal_npz_path)["tcal"][:, :, beam - 1]  # (参考通道数, 2)
    n_ref = t_cal.shape[0]
    if nchan <= n_ref: return np.mean(t_cal.reshape(nchan, n_ref // nchan, 2), axis=1).T

    return np.repeat(t_cal, nchan // n_ref, axis=0).T


# 偏振定标加流量缩放，一步得到 Jy 单位的四个 Stokes 平面
#   data      : (时间, npol, 频率) 的切片数据，npol 是 2 或 4
#   noise_cal : (npol, 频率) 的噪声管 on − off
#   t_cal     : (2, 频率) 的噪声管温度，K
#   gain      : 标量或 (频率,) 的增益，K/Jy
#   return    : (4, 时间, 频率) 的 float32。npol=4 时四个 Stokes 都可用；npol=2 时只有 I 可用，Q 是两路功率差，U、V 是占位的 0
def calibrate_to_iquv(data, noise_cal, t_cal, gain):

    nsamp, npol, nchan = data.shape
    if npol not in (2, 4): raise ValueError(f"data 的 npol 必须为 2 或 4，实际为 {npol}")

    # 两路各自用 noise_cal 归一化增益，再乘 t_cal / (2 × 增益) 换成 Jy
    noise_a12 = np.divide(1.0, noise_cal[0], out=np.zeros_like(noise_cal[0], dtype=np.float64), where=noise_cal[0] > MIN_NOISE_CAL)
    noise_a22 = np.divide(1.0, noise_cal[1], out=np.zeros_like(noise_cal[1], dtype=np.float64), where=noise_cal[1] > MIN_NOISE_CAL)
    scale_0   = t_cal[0] / (2.0 * gain)
    scale_1   = t_cal[1] / (2.0 * gain)
    I         = scale_0 * noise_a12 * data[:, 0, :] + scale_1 * noise_a22 * data[:, 1, :]
    Q         = -(scale_0 * noise_a12 * data[:, 0, :] - scale_1 * noise_a22 * data[:, 1, :])

    # 交叉项用噪声管的相位差校正相位，尺度取两路的几何平均
    if npol == 4:
        scale_cross = np.sqrt(scale_0 * scale_1)
        noise_dphi  = np.arctan2(noise_cal[3], noise_cal[2])
        noise_a1a2  = np.sqrt(noise_a12 * noise_a22)
        noise_cos   = np.cos(noise_dphi) * noise_a1a2
        noise_sin   = np.sin(noise_dphi) * noise_a1a2
        U           = 2.0 * scale_cross * (noise_cos * data[:, 2, :] + noise_sin * data[:, 3, :])
        V           = 2.0 * scale_cross * (-noise_sin * data[:, 2, :] + noise_cos * data[:, 3, :])
    else:
        U = np.zeros((nsamp, nchan), dtype=np.float32)
        V = np.zeros((nsamp, nchan), dtype=np.float32)

    return np.array([I, Q, U, V], dtype=np.float32)


# 定标一个切片：读 H5 → 定标 → 裁剪和下采样 → 标记 RFI → 画快视图 → 写 _cal.h5
#   h5_input_path       : 切片 H5 路径
#   output_dir          : 输出目录
#   noise_cal           : (npol, 频率) 的噪声管 on − off
#   t_cal               : (2, 频率) 的噪声管温度，K
#   ra, dec             : 源坐标，Astropy 能识别的字符串
#   beam                : 波束编号
#   cal_fits_path       : 实际使用的定标 FITS，只记录进输出属性
#   cal_npz_path        : 实际使用的噪声管温度表，只记录进输出属性
#   down_time           : 保存的时间下采样倍率；None 时取画图倍率，有 time_crop_samples 时取 1
#   down_freq           : 保存的频率下采样倍率；None 时取画图倍率
#   rfi_fft             : True 用 FFT 方法标记 RFI 通道，False 用熵方法
#   time_crop_samples   : 下采样之前从时间轴中心裁出的原始采样点数；None 表示不裁
#   target_time_reso    : 保存数据的目标时间分辨率，s；与 down_time 不能同时给
#   output_time_samples : 下采样之后从时间轴中心保留的采样点数；与 time_crop_samples 不能同时给
#   noise_period_s      : 折叠噪声管用的名义周期，只记录进输出属性
#   overwrite           : True 时覆盖已有的 _cal.h5；覆盖后原有的 burst 标注随之清空
def process_one_burst(
    h5_input_path, output_dir, noise_cal, t_cal,
    ra, dec, beam,
    cal_fits_path, cal_npz_path,
    down_time=None, down_freq=None, rfi_fft=True,
    time_crop_samples=None, target_time_reso=None, output_time_samples=None,
    noise_period_s=DEFAULT_NOISE_PERIOD_S, overwrite=False,
):

    # 1. 参数互斥关系；已有输出时跳过
    if target_time_reso is not None and down_time is not None: raise ValueError("target_time_reso 与 down_time 不能同时指定")
    if output_time_samples is not None and time_crop_samples is not None: raise ValueError("output_time_samples 与 time_crop_samples 不能同时指定")
    output_samples = None if output_time_samples is None else int(output_time_samples)
    if output_samples is not None and output_samples <= 0: raise ValueError("output_time_samples 必须是正整数")
    basename = os.path.splitext(os.path.basename(h5_input_path))[0]
    out_h5   = os.path.join(output_dir, basename + "_cal.h5")
    if os.path.exists(out_h5) and not overwrite:
        print(f"  [跳过] {out_h5} 已存在")
        return

    # 2. 读切片
    with h5py.File(h5_input_path, "r") as f:
        raw_data = f["data"][...]  # (时间, 偏振, 频率)
        freq     = f["freq"][...]
        attrs    = dict(f.attrs)
    source_file_mjd     = float(attrs["file_mjd"])
    source_start_sample = int(attrs["start_sample"])
    time_reso_raw       = float(attrs["time_reso"])
    nchan_raw           = int(attrs["nchan"])
    source_nsamp        = raw_data.shape[0]

    # 3. time_crop_samples：在原始时间轴上做中心裁剪，差值为奇数时多出的一个点留在右侧；第 0 点的时间和采样号同步平移
    crop_start_raw = 0
    crop_samples   = source_nsamp
    if time_crop_samples is not None:
        crop_samples = int(time_crop_samples)
        if crop_samples <= 0: raise ValueError("time_crop_samples 必须是正整数")
        if crop_samples > source_nsamp: raise ValueError(f"time_crop_samples={crop_samples} 超过输入时间长度 {source_nsamp}")
        crop_start_raw = (source_nsamp - crop_samples) // 2
        raw_data       = raw_data[crop_start_raw : crop_start_raw + crop_samples]
    file_mjd     = source_file_mjd + crop_start_raw * time_reso_raw / 86400.0
    start_sample = source_start_sample + crop_start_raw

    # 4. 保存倍率 (save_dt, save_df) 和画图倍率 (plot_dt, plot_df)；extra 是画图在保存分辨率上再做的整数倍下采样
    auto_plot_dt = max(1, int(round(PLOT_TARGET_TIME_RESO / time_reso_raw)))
    auto_plot_df = max(1, int(round(nchan_raw / PLOT_TARGET_NCHAN)))
    if target_time_reso is not None:
        save_dt = int(round(target_time_reso / time_reso_raw))
        if save_dt <= 0 or not np.isclose(save_dt * time_reso_raw, target_time_reso, rtol=1e-9, atol=1e-12):
            raise ValueError(f"target_time_reso={target_time_reso:.12g}s 不是原始时间分辨率 {time_reso_raw:.12g}s 的整数倍")
    elif down_time is not None:
        save_dt = int(down_time)
    else:
        save_dt = 1 if time_crop_samples is not None else auto_plot_dt
    save_df = auto_plot_df if down_freq is None else int(down_freq)
    if save_dt <= 0 or save_df <= 0: raise ValueError("down_time 和 down_freq 必须是正整数")
    if save_dt > raw_data.shape[0]: raise ValueError(f"down_time={save_dt} 超过当前时间长度 {raw_data.shape[0]}")
    if save_df > raw_data.shape[2]: raise ValueError(f"down_freq={save_df} 超过当前频率通道数 {raw_data.shape[2]}")
    if time_crop_samples is not None:
        extra_dt = extra_df = 1
    else:
        extra_dt = max(1, auto_plot_dt // save_dt)
        extra_df = max(1, auto_plot_df // save_df)
    plot_dt, plot_df = extra_dt * save_dt, extra_df * save_df

    # 5. 定标：天顶角 → 增益 → Jy 单位的 Stokes
    za             = get_za(file_mjd, ra, dec)
    gain, gain_err = get_gain(za, beam, nchan_raw)
    iquv           = calibrate_to_iquv(raw_data, noise_cal, t_cal, gain)

    # 6. 按保存倍率下采样，频率轴和增益同步合并
    _, nsamp, nchan = iquv.shape
    if save_dt > 1:
        nsamp = nsamp // save_dt
        iquv  = np.nanmean(iquv[:, : nsamp * save_dt].reshape(4, nsamp, save_dt, nchan), axis=2)
    if save_df > 1:
        nchan    = nchan // save_df
        iquv     = np.nanmean(iquv[:, :, : nchan * save_df].reshape(4, nsamp, nchan, save_df), axis=3)
        freq     = freq[: nchan * save_df].reshape(nchan, save_df).mean(axis=1)
        gain     = gain[: nchan * save_df].reshape(nchan, save_df).mean(axis=1)
        gain_err = gain_err[: nchan * save_df].reshape(nchan, save_df).mean(axis=1)
    time_reso_save = time_reso_raw * save_dt

    # 7. output_time_samples：下采样之后做中心裁剪，第 0 点的时间和采样号同步平移
    nsamp_before_output_crop = nsamp
    output_crop_start        = 0
    if output_samples is not None:
        if output_samples > nsamp: raise ValueError(f"output_time_samples={output_samples} 超过下采样后时间长度 {nsamp}")
        output_crop_start = (nsamp - output_samples) // 2
        nsamp             = output_samples
        iquv              = iquv[:, output_crop_start : output_crop_start + nsamp]
        file_mjd         += output_crop_start * save_dt * time_reso_raw / 86400.0
        start_sample     += output_crop_start * save_dt

    # 8. 标记 RFI：信号位置未知，整段数据都当作噪声；通道级判断在画图分辨率上做
    rfi_channel, rfi_pixel   = cal_rfi(iquv[0], np.ones(nsamp, dtype=bool), down_time=extra_dt, down_freq=extra_df, fft=rfi_fft)
    rfi_mask                 = rfi_pixel.copy()
    rfi_mask[:, rfi_channel] = True
    rfi_frac                 = np.sum(rfi_mask) / rfi_mask.size

    # 9. 快视图：只用于画图的副本抹掉 RFI、减去通道中值，再下采样到画图分辨率
    plot_I           = iquv[0].copy()
    plot_freq        = freq
    plot_I[rfi_mask] = np.nan
    valid_ch         = np.any(np.isfinite(plot_I), axis=0)
    if np.any(valid_ch): plot_I[:, valid_ch] -= np.nanmedian(plot_I[:, valid_ch], axis=0)
    nsamp_plot, nchan_plot = plot_I.shape
    if extra_dt > 1:
        nsamp_plot = nsamp_plot // extra_dt
        plot_I     = np.nanmean(plot_I[: nsamp_plot * extra_dt].reshape(nsamp_plot, extra_dt, nchan_plot), axis=1)
    if extra_df > 1:
        nchan_plot = nchan_plot // extra_df
        plot_I     = np.nanmean(plot_I[:, : nchan_plot * extra_df].reshape(nsamp_plot, nchan_plot, extra_df), axis=2)
        plot_freq  = freq[: nchan_plot * extra_df].reshape(nchan_plot, extra_df).mean(axis=1)
    time_reso_plot = time_reso_save * extra_dt          # 快视图的采样间隔，s
    duration_ms    = nsamp_plot * time_reso_plot * 1e3  # 快视图横轴的总时长，ms
    os.makedirs(output_dir, exist_ok=True)
    fig = plt.figure(figsize=(5, 5))
    gs  = gridspec.GridSpec(4, 1, hspace=0)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.step(np.arange(nsamp_plot) * time_reso_plot * 1e3, np.nanmean(plot_I, axis=1), where="mid", color="royalblue", lw=0.8)
    ax0.set_xlim(0, duration_ms)
    ax0.set_xticks([])
    ax0.set_ylabel("Flux (Jy)")
    ax1        = fig.add_subplot(gs[1:, 0])
    vmin, vmax = np.nanpercentile(plot_I, [5, 95])
    ax1.imshow(
        plot_I.T, aspect="auto", origin="lower", cmap="mako", vmin=vmin, vmax=vmax,
        extent=(0.0, float(duration_ms), float(plot_freq[0]), float(plot_freq[-1])),
    )
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Frequency (MHz)")
    fig.align_labels()
    plt.savefig(os.path.join(output_dir, basename + ".jpg"), dpi=200, bbox_inches="tight", format="jpg", pil_kwargs={"quality": 95})
    plt.close()

    # 10. 写 _cal.h5：先写临时文件再改名
    out_attrs = {
        "file_mjd"       : file_mjd,                       # 本文件第 0 个采样的 MJD
        "obs_start_mjd"  : attrs["obs_start_mjd"],
        "start_sample"   : start_sample,                   # 本文件第 0 个采样在观测中的原始采样号
        "toa_sec"        : attrs["toa_sec"],
        "time_reso_raw"  : time_reso_raw,                  # 原始采样间隔，s
        "time_reso"      : time_reso_save,                 # 保存数据的采样间隔，s；下游用它算流量和能量
        "down_time"      : save_dt,
        "down_freq"      : save_df,
        "plot_down_time" : plot_dt,                        # 快视图相对原始数据的下采样倍率
        "plot_down_freq" : plot_df,
        "nchan_raw"      : nchan_raw,
        "nsamp_raw"      : source_nsamp,
        "nchan"          : nchan,
        "nsamp"          : nsamp,
        "dm"             : attrs["dm"],
        "beam"           : beam,
        "npol"           : raw_data.shape[1],              # 原始观测的偏振路数；data 始终保存四个平面
        "ra"             : ra,
        "dec"            : dec,
        "rfi_fraction"   : rfi_frac,
        "rfi_fft"        : bool(rfi_fft),
        "cal_fits"       : os.path.abspath(cal_fits_path),
        "cal_npz"        : os.path.abspath(cal_npz_path),
        "noise_period_s" : float(noise_period_s),
    }
    if time_crop_samples is not None:  # 保留裁剪前的坐标便于追溯；file_mjd、start_sample 描述的是当前文件
        out_attrs.update({
            "source_file_mjd": source_file_mjd, "source_start_sample": source_start_sample,
            "time_crop_start_raw": crop_start_raw, "time_crop_samples": crop_samples,
        })
    if output_time_samples is not None:
        out_attrs.update({
            "source_file_mjd"             : source_file_mjd,
            "source_start_sample"         : source_start_sample,
            "target_time_reso"            : time_reso_save,
            "time_crop_stage"             : "post_downsample",
            "nsamp_before_output_crop"    : nsamp_before_output_crop,
            "output_time_samples"         : nsamp,
            "time_crop_start_downsampled" : output_crop_start,
            "time_crop_start_raw"         : output_crop_start * save_dt,
        })
    with h5py.File(out_h5 + ".tmp", "w") as f:
        f.create_dataset("data", data=iquv.astype(np.float32), compression="gzip", compression_opts=4)
        f.create_dataset("freq", data=freq.astype(np.float64))
        f.create_dataset("rfi_mask", data=rfi_mask)
        f.create_dataset("rfi_channel", data=rfi_channel)
        f.create_dataset("gain", data=gain.astype(np.float32))          # 增益，K/Jy
        f.create_dataset("gain_err", data=gain_err.astype(np.float32))  # 增益的系统误差，K/Jy；下游用来算流量的系统误差
        f.attrs.update(out_attrs)
    os.replace(out_h5 + ".tmp", out_h5)
    print(f"  [完成] {out_h5}  (RFI {rfi_frac * 100:.1f}%)")


if __name__ == "__main__":

    # 1. 配置
    BURST_DIR           = "/path/to/after_data/FRB20201124A/20210526/"      # 切片 H5 和定标 FITS 所在目录
    OUTPUT_DIR          = "/path/to/after_data/FRB20201124A/20210526/cal/"  # 输出目录
    CAL_NPZ             = str(DEFAULT_CAL_NPZ)                              # 噪声管温度表
    RA                  = "05h08m03.51s"                                    # 源的赤经
    DEC                 = "26d03m38.5s"                                     # 源的赤纬
    DOWN_TIME           = None                                              # 保存的时间下采样倍率；None 时自动取画图倍率
    DOWN_FREQ           = None                                              # 保存的频率下采样倍率；None 时自动取画图倍率
    TIME_CROP_SAMPLES   = None                                              # 下采样前从中心裁出的原始采样点数；None 表示不裁
    TARGET_TIME_RESO    = None                                              # 目标时间分辨率，s；与 DOWN_TIME 不能同时给
    OUTPUT_TIME_SAMPLES = None                                              # 下采样后从中心保留的采样点数；与 TIME_CROP_SAMPLES 不能同时给
    RFI_FFT             = True                                              # True 用 FFT 方法标记 RFI，False 用熵方法
    NOISE_PERIOD_S      = DEFAULT_NOISE_PERIOD_S                            # 噪声管名义周期，s；填观测时提交的档位
    OVERWRITE           = False                                             # True 时覆盖已有的 _cal.h5
    NUM_WORKERS         = 8                                                 # 并行进程数

    # 2. 按文件名里的 Mxx 把切片分到各波束
    burst_h5_list = sorted(f for f in os.listdir(BURST_DIR) if f.endswith(".h5") and not f.endswith("_cal.h5"))
    if not burst_h5_list: raise SystemExit(f"{BURST_DIR} 下没有切片 H5")
    print(f"找到 {len(burst_h5_list)} 个 burst 文件")
    beam_groups = defaultdict(list)
    for fname in burst_h5_list:
        m = re.search(r"(?:^|[-_])M(\d{2})(?=[-_.]|$)", fname)
        if m is None: raise ValueError(f"文件名缺少波束编号 Mxx: {fname}")
        beam_groups[int(m.group(1))].append(os.path.join(BURST_DIR, fname))

    # 3. 每个波束折叠噪声管、读 t_cal，组装任务
    all_args = []
    for beam, h5_list in sorted(beam_groups.items()):
        cal_fits_path = find_cal_fits(BURST_DIR, beam)
        if cal_fits_path is None: raise FileNotFoundError(f"波束 M{beam:02d}: 未找到同波束定标文件，不能定标 {len(h5_list)} 个 burst")
        noise_cal = fold_noise_cal(cal_fits_path, diagnostic_dir=OUTPUT_DIR, noise_period_s=NOISE_PERIOD_S)
        t_cal     = load_t_cal(CAL_NPZ, beam, int(fits.getheader(cal_fits_path, 1)["NCHAN"]))
        print(f"  波束 M{beam:02d}: {len(h5_list)} 个 burst, 定标文件: {os.path.basename(cal_fits_path)}")
        all_args += [
            (
                h5_path, OUTPUT_DIR, noise_cal, t_cal,
                RA, DEC, beam,
                cal_fits_path, CAL_NPZ,
                DOWN_TIME, DOWN_FREQ, RFI_FFT,
                TIME_CROP_SAMPLES, TARGET_TIME_RESO, OUTPUT_TIME_SAMPLES,
                NOISE_PERIOD_S, OVERWRITE,
            )
            for h5_path in h5_list
        ]

    # 4. 并行定标
    if NUM_WORKERS > 1 and len(all_args) > 1:
        with Pool(NUM_WORKERS) as pool:
            pool.starmap(process_one_burst, all_args)
    else:
        for args in all_args: process_one_burst(*args)
    print("全部完成")

# fmt: on
