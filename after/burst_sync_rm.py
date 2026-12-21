# fmt: off

# 共同 RM 搜索：叠加多个已标注定标 H5 中的强时间采样点，盲搜它们共同的旋转量 (RM)。
#   1. 读入每个 *_cal.h5 和 attrs["bursts"]，每个区域是一个爆发分量；逐通道减去脉冲外中位数，RFI 只按整通道屏蔽。
#   2. 时间采样点只看 Stokes I：与单爆发分析共用 select_strong_time_samples，保留检测框内平滑轮廓 S/N ≥ min_time_snr 的采样点；
#      峰值 S/N 低于 min_peak_snr 的分量不参与。
#   3. time_pa_power：每个入选时间点的法拉第功率 |F(RM)|² 除以所在分量单个时间点的脉冲外 Q/U 噪声方差，跨时间点和爆发直接相加，
#      各时间点的 PA 可以不同。
#   4. 经验零分布：每次试验让每个分量从脉冲外不放回地抽取与入选点同样多的采样点，合成同样的曲线并取全 RM 范围内的最大稳健 z，
#      搜索范围的试验因子由此计入；p = (超过次数 + 1) / (试验次数 + 1)。
#   5. p ≤ 0.05 且峰不在搜索边界为 detected，在边界为 boundary_peak，否则为 not_detected；--n-null 0 时为 null_not_run。
# 使用：命令行入口如下；其他脚本可以自己整理分量后调用 load_file_components、stack_search 和 write_plot。
# 输出：--output-dir（必须是新目录）下的 burst_sync_rm.png、summary.json、curves.npz 和 selected_bursts.csv；
#       没有合格分量时只写状态为 no_eligible_components 的 summary.json。
# 运行：python -m after.burst_sync_rm --cal-dir 定标目录 --output-dir 新目录 [--rm-min -1000 --rm-max 1000] [--n-null 1000]

import re, json, argparse, multiprocessing
from pathlib import Path
from functools import partial
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import h5py

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import C_M_S
from .burst_analysis import select_strong_time_samples
from .burst_pol import MAD_TO_SIGMA, build_automatic_rm_grid
from .rfi import cal_rfi, robust_channel_mask

P_THRESHOLD     = 0.05  # 经验 p 值不超过它算检出
MIN_TIME_SNR    = 7.0   # 入选时间采样点的平滑 Stokes I 信噪比下限；低信噪比点等权叠加会稀释偏振信号
MIN_PEAK_SNR    = 7.0   # 分量的 Stokes I 峰值信噪比下限，与 MIN_TIME_SNR 相同，避免峰值不过线的分量只留一个弱点
NULL_OVERSAMPLE = 4.0   # 零分布 RM 网格在一个 RMSF 半高宽内的间隔数，比正式网格粗以减少计算
RFI_SIGMA       = 6.0   # 重算 RFI 时局部稳健通道统计的阈值
RFI_WINDOW      = 31    # 局部通道统计的频率窗口宽度，通道数
RFI_GROW        = 1     # 坏通道向两侧扩展的通道数
CHUNK           = 256   # 法拉第变换每块处理的试验 RM 个数，限制内存


# 找出要处理的 *_cal.h5：给了文件清单时按清单读（每行一个绝对路径或相对 cal_dir 的路径，空行和 # 开头的行忽略），否则在 cal_dir 里查找
def discover_h5_files(cal_dir, file_list, recursive):

    if file_list is not None:
        lines = [line.strip() for line in file_list.read_text(encoding="utf-8").splitlines()]
        files = [(cal_dir / line).resolve() for line in lines if line and not line.startswith("#")]
    else:
        files = [path.resolve() for path in (cal_dir.rglob("*_cal.h5") if recursive else cal_dir.glob("*_cal.h5"))]
    files   = sorted(set(files))
    missing = [str(path) for path in files if not path.is_file()]
    if missing: raise FileNotFoundError(f"列出的定标 H5 不存在: {missing[:10]}")
    if not files: raise FileNotFoundError(f"{cal_dir} 下没有 *_cal.h5")

    return files


# 一条曲线的稳健 z：减去中位数，除以 MAD 换算的标准差；MAD 为 0 时改用标准差
def standardized_curve(curve):

    center = np.median(curve)
    scale  = MAD_TO_SIGMA * np.median(np.abs(curve - center))
    if scale <= 0: scale = np.std(curve)

    return (curve - center) / scale if scale > 0 else np.zeros_like(curve)


# 法拉第功率：每个时间采样点的 |Σ_通道 (Q+iU) exp[-2i RM (λ² - mean λ²)]|²，返回 (时间, RM) 的 float32
# 减去平均 λ² 只改变相位参考点，不改变功率；RM 网格分块做矩阵乘法以限制内存
#   p_data   : (时间, 通道) 的复数 Q+iU
#   wave2_m2 : (通道,) 的波长平方，m^2
#   rm_grid  : (RM,) 的试验 RM，rad/m^2
def faraday_power(p_data, wave2_m2, rm_grid):

    p_data = p_data.astype(np.complex64)
    wave2  = wave2_m2 - wave2_m2.mean()
    power  = np.empty((p_data.shape[0], rm_grid.size), dtype=np.float32)
    for first in range(0, rm_grid.size, CHUNK):
        phase                         = np.exp(-2j * wave2[:, None] * rm_grid[None, first:first + CHUNK]).astype(np.complex64)
        power[:, first:first + CHUNK] = np.abs(p_data @ phase) ** 2

    return power


# 读一个定标 H5，整理出其中每个合格的爆发分量；用不了的文件或区域记一条警告后跳过
#   path              : *_cal.h5 的路径
#   freq_min/freq_max : 使用的频率范围，MHz；None 表示不限
#   min_time_snr      : 入选时间采样点的平滑 Stokes I 信噪比下限
#   min_peak_snr      : 分量的 Stokes I 峰值信噪比下限
#   min_channels      : 分量至少需要的可用通道数
#   stored_masks_only : True 时只用 H5 里保存的通道掩码，不用脉冲外数据重新标记 RFI
#   rfi_fft           : 重新标记 RFI 时用 FFT 方法，否则用熵方法
#   return            : (分量字典的列表, 警告文字的列表)
def load_file_components(path, freq_min, freq_max, min_time_snr, min_peak_snr, min_channels, stored_masks_only, rfi_fft):

    # 1. 读数据、频率轴和标注；两路偏振和没有标注的文件跳过
    with h5py.File(path, "r") as handle:
        if int(handle.attrs["npol"]) != 4: return [], [f"{path.name}: npol={int(handle.attrs['npol'])}，共同 RM 需要四路偏振，跳过"]
        if "bursts" not in handle.attrs: return [], [f"{path.name}: 缺少 attrs['bursts']，先运行 after.burst_detect，跳过"]
        iquv    = handle["data"][...].astype(np.float64)
        freq    = handle["freq"][...].astype(np.float64)
        regions = json.loads(handle.attrs["bursts"])
        stored  = np.zeros(freq.size, dtype=bool)
        for name in ("rfi_channel", "burst_rfi_channel"):
            if name in handle: stored |= handle[name][...].astype(bool)
    if not regions: return [], [f"{path.name}: attrs['bursts'] 为空，跳过"]

    # 2. 全部区域之外是脉冲外噪声；逐 Stokes、逐通道减去脉冲外中位数
    noise = np.ones(iquv.shape[1], dtype=bool)
    for region in regions: noise[region["time_start"]:region["time_end"]] = False
    if np.count_nonzero(noise) < 3: raise ValueError(f"{path}: 脉冲外的时间采样不足三个")
    iquv -= np.nanmedian(iquv[:, noise, :], axis=1, keepdims=True)

    # 3. 通道掩码：保存的定标和检测掩码、I/Q/U 含非有限值的通道，以及需要时用脉冲外数据重算的两套
    bad = stored | ~np.isfinite(iquv[:3]).all(axis=(0, 1))
    if not stored_masks_only:
        work = np.nan_to_num(iquv)
        for plane in work: bad |= cal_rfi(plane, noise, fft=rfi_fft)[0]
        bad |= robust_channel_mask(work, noise, sigma=RFI_SIGMA, local_window=RFI_WINDOW, grow=RFI_GROW)

    # 4. 逐个区域选通道和时间采样点，存下入选点和脉冲外的 Q+iU 及单个时间点的 Q/U 噪声方差
    components = []
    warnings   = []
    channel    = np.arange(freq.size)
    for burst_idx, region in enumerate(regions):
        good = (channel >= region["freq_start"]) & (channel < region["freq_end"]) & ~bad
        if freq_min is not None: good &= freq >= freq_min
        if freq_max is not None: good &= freq <= freq_max
        if np.count_nonzero(good) < min_channels:
            warnings.append(f"{path.name} burst {burst_idx}: 只有 {np.count_nonzero(good)} 个可用通道，跳过")
            continue
        gate, info = select_strong_time_samples(iquv[0], good, noise, region, peak_fraction=0.0, min_snr=min_time_snr)
        if info["peak_snr"] < min_peak_snr:
            warnings.append(f"{path.name} burst {burst_idx}: Stokes I 峰值 S/N={info['peak_snr']:.1f} 低于 {min_peak_snr:g}，跳过")
            continue
        p_on     = iquv[1][gate][:, good] + 1j * iquv[2][gate][:, good]
        p_noise  = iquv[1][noise][:, good] + 1j * iquv[2][noise][:, good]
        variance = sum(np.square(MAD_TO_SIGMA * np.median(np.abs(part - np.median(part, axis=0)), axis=0)) for part in (p_noise.real, p_noise.imag))
        components.append({
            "file_name"    : path.name,
            "burst_idx"    : burst_idx,
            "peak_snr"     : float(info["peak_snr"]),
            "time_indices" : np.flatnonzero(gate),
            "freq_mhz"     : freq[good],
            "wave2_m2"     : (C_M_S / (freq[good] * 1e6)) ** 2,
            "p_on"         : p_on,
            "p_noise"      : p_noise,
            "variance"     : float(np.sum(variance)),  # 单个时间点、全部可用通道的 Q/U 噪声方差之和
        })

    return components, warnings


# 分量编号：文件名中 -Mxx- 后的四位编号加 b 和文件内序号（如 0003b0）；编号重复时改用去掉 _cal 的完整文件名
def assign_component_ids(bursts):

    for burst in bursts:
        match       = re.search(r"-M\d{2}-(\d{4})-", burst["file_name"])
        burst["id"] = f"{match.group(1) if match else Path(burst['file_name']).stem}b{burst['burst_idx']}"
    ids = [burst["id"] for burst in bursts]
    for burst in bursts:
        if ids.count(burst["id"]) > 1: burst["id"] = f"{Path(burst['file_name']).stem.removesuffix('_cal')}b{burst['burst_idx']}"


# 经验零分布：每次试验各分量从脉冲外不放回地抽取与入选点同样多的采样点，合成 time_pa_power，记下全网格最大稳健 z
#   bursts  : 分量列表
#   rm_grid : 零分布用的 RM 网格
#   n_null  : 试验次数
#   seed    : 随机种子
#   return  : (试验次数,) 的最大稳健 z
def null_maxima(bursts, rm_grid, n_null, seed):

    pools = []
    for burst in bursts:
        if burst["p_noise"].shape[0] < burst["time_indices"].size:
            raise ValueError(f"{burst['id']}: 脉冲外只有 {burst['p_noise'].shape[0]} 个采样点，不够抽取 {burst['time_indices'].size} 个")
        pools.append(faraday_power(burst["p_noise"], burst["wave2_m2"], rm_grid) / burst["variance"])

    rng    = np.random.default_rng(seed)
    maxima = np.empty(n_null)
    for trial in range(n_null):
        curve         = sum(pool[rng.choice(pool.shape[0], burst["time_indices"].size, replace=False)].sum(axis=0) for pool, burst in zip(pools, bursts))
        maxima[trial] = standardized_curve(curve.astype(np.float64)).max()
        if (trial + 1) % max(1, n_null // 10) == 0: print(f"  零分布 {trial + 1}/{n_null}", flush=True)

    return maxima


# 共同 RM 盲搜：给分量编号，在精细网格上合成 time_pa_power 并找全范围最高峰，再用零分布给出 p 值和状态
#   bursts         : load_file_components 给出的分量列表，至少一个；编号写回每个分量的 id
#   rm_min, rm_max : RM 搜索范围，rad/m^2
#   n_null         : 零分布试验次数，0 表示不做
#   seed           : 零分布的随机种子
#   return         : (fields, curves)。fields 是写进 summary.json 的分量、峰值、第二峰、p 值和状态；
#                    curves 是 rm_grid、逐分量的 sample_power、合成的 time_pa_power 与其稳健 z，以及 null_maxima（不做零分布时为 None）
def stack_search(bursts, rm_min, rm_max, n_null, seed):

    # 1. 精细网格上合成，第二峰取与主峰相距超过一个 RMSF 半高全宽的最高点
    assign_component_ids(bursts)
    wave2              = [burst["wave2_m2"] for burst in bursts]
    rm_grid, grid_info = build_automatic_rm_grid(rm_min, rm_max, wave2)
    print(f"RM 网格 {rm_grid.size} 点，步长 {grid_info['rm_step']:.3f}，RMSF FWHM {grid_info['rmsf_fwhm']:.3f} rad/m^2", flush=True)
    sample_power = [faraday_power(burst["p_on"], burst["wave2_m2"], rm_grid) / burst["variance"] for burst in bursts]
    combined     = np.sum([power.sum(axis=0) for power in sample_power], axis=0, dtype=np.float64)
    combined_z   = standardized_curve(combined)
    peak         = int(np.argmax(combined_z))
    second       = int(np.argmax(np.where(np.abs(rm_grid - rm_grid[peak]) > grid_info["rmsf_fwhm"], combined_z, -np.inf)))
    fields       = {
        "components"        : [burst["id"] for burst in bursts],
        "n_components"      : len(bursts),
        "n_time_samples"    : int(sum(burst["time_indices"].size for burst in bursts)),
        "freq_min_mhz"      : min(float(burst["freq_mhz"].min()) for burst in bursts),
        "freq_max_mhz"      : max(float(burst["freq_mhz"].max()) for burst in bursts),
        "rm_grid_step"      : grid_info["rm_step"],
        "rmsf_fwhm_rad_m2"  : grid_info["rmsf_fwhm"],
        "peak_rm_rad_m2"    : float(rm_grid[peak]),
        "peak_robust_z"     : float(combined_z[peak]),
        "second_rm_rad_m2"  : float(rm_grid[second]),
        "second_robust_z"   : float(combined_z[second]),
        "status"            : "null_not_run",
    }
    curves = {"rm_grid": rm_grid, "sample_power": sample_power, "time_pa_power": combined, "time_pa_z": combined_z, "null_maxima": None}
    if n_null == 0: return fields, curves

    # 2. 实测曲线和每次试验都在同一个零分布网格上取全范围最大稳健 z
    null_grid, _ = build_automatic_rm_grid(rm_min, rm_max, wave2, oversample=NULL_OVERSAMPLE)
    observed     = sum(faraday_power(burst["p_on"], burst["wave2_m2"], null_grid).sum(axis=0) / burst["variance"] for burst in bursts)
    observed_z   = float(standardized_curve(observed.astype(np.float64)).max())
    print(f"零分布：{null_grid.size} 个 RM 点，{n_null} 次试验", flush=True)
    maxima       = null_maxima(bursts, null_grid, n_null, seed)
    exceed       = int(np.count_nonzero(maxima >= observed_z))
    p_value      = (exceed + 1) / (n_null + 1)
    boundary     = peak in (0, rm_grid.size - 1)
    fields.update({
        "null_grid_robust_z" : observed_z,
        "null_exceedances"   : exceed,
        "empirical_p"        : p_value,
        "status"             : "not_detected" if p_value > P_THRESHOLD else ("boundary_peak" if boundary else "detected"),
    })
    curves["null_maxima"] = maxima

    return fields, curves


# 画总图：上排是逐时间采样点各自标准化的 time_pa_power，下排是合成曲线的全范围稳健 z 和零分布最大值的直方图
#   bursts  : 分量列表
#   curves  : stack_search 返回的曲线
#   summary : stack_search 返回的 fields，用到峰值、p 值和状态
def write_plot(path, bursts, curves, summary):

    rm_grid = curves["rm_grid"]
    maxima  = curves["null_maxima"]
    fig     = plt.figure(figsize=(13, 9), constrained_layout=True)
    grid    = fig.add_gridspec(2, 2, height_ratios=(1.1, 1.0))
    heat    = fig.add_subplot(grid[0, :])
    full    = fig.add_subplot(grid[1, 0])
    hist    = fig.add_subplot(grid[1, 1])
    peak    = summary["peak_rm_rad_m2"]
    fig.suptitle(
        f"{summary['n_components']} components · {summary['n_time_samples']} time samples · "
        f"{summary['freq_min_mhz']:.1f}–{summary['freq_max_mhz']:.1f} MHz · RMSF FWHM={summary['rmsf_fwhm_rad_m2']:.1f} rad m$^{{-2}}$ · {summary['status']}",
    )

    # 逐采样点的响应按分量分组，组间画分隔线
    rows   = np.vstack([standardized_curve(row) for power in curves["sample_power"] for row in power.astype(np.float64)])
    bounds = np.cumsum([burst["time_indices"].size for burst in bursts])
    image  = heat.imshow(
        rows, aspect="auto", cmap="RdBu_r", vmin=-6, vmax=6, interpolation="nearest",
        extent=(rm_grid[0], rm_grid[-1], rows.shape[0] - 0.5, -0.5),
    )
    for bound in bounds[:-1]: heat.axhline(bound - 0.5, color="black", lw=0.8)
    heat.set_yticks(bounds - 0.5 - np.diff(np.r_[0, bounds]) / 2, [burst["id"] for burst in bursts], fontsize=7)
    heat.axvline(peak, color="#E9C46A", ls="--", lw=1.2)
    heat.set_xlabel(r"RM (rad m$^{-2}$)")
    heat.set_ylabel("Selected time samples")
    fig.colorbar(image, ax=heat, pad=0.01, label="Per-sample robust z")

    full.plot(rm_grid, curves["time_pa_z"], color="#11845B", lw=1.2)
    full.axvline(peak, color="#C53030", ls=":", lw=1.2, label=f"peak RM={peak:.1f}, z={summary['peak_robust_z']:.2f}")
    full.set_xlabel(r"RM (rad m$^{-2}$)")
    full.set_ylabel("time_pa_power robust z")
    full.legend(loc="upper right", fontsize=8)

    if maxima is None:
        hist.text(0.5, 0.5, "Empirical null disabled (--n-null 0)", ha="center", va="center", transform=hist.transAxes)
        hist.set_axis_off()
    else:
        hist.hist(maxima, bins=40, color="#11845B", alpha=0.7)
        hist.axvline(np.percentile(maxima, 100 * (1 - P_THRESHOLD)), color="#B7791F", ls="--", label=f"null p{100 * (1 - P_THRESHOLD):.0f}")
        hist.axvline(summary["null_grid_robust_z"], color="#C53030", lw=2, label=f"observed, p={summary['empirical_p']:.4g}")
        hist.set_xlabel("Maximum robust z over the RM search range")
        hist.set_ylabel("Null trials")
        hist.legend(loc="upper right", fontsize=8)

    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":

    # 1. 命令行参数与输入文件
    parser = argparse.ArgumentParser(description="叠加多个爆发的强时间采样点，盲搜共同的 RM")
    parser.add_argument("--cal-dir", type=Path, required=True, help="定标目录，里面是已写入 attrs['bursts'] 的 *_cal.h5")
    parser.add_argument("--output-dir", type=Path, required=True, help="输出目录，必须是还不存在的新目录")
    parser.add_argument("--file-list", type=Path, default=None, help="文件清单：每行一个 H5 的绝对路径或相对 --cal-dir 的路径")
    parser.add_argument("--recursive", action="store_true", help="在 --cal-dir 下递归查找 *_cal.h5")
    parser.add_argument("--rm-min", type=float, default=-50_000.0, help="RM 下限；网格步长由有效 lambda^2 覆盖自动计算")
    parser.add_argument("--rm-max", type=float, default=50_000.0, help="RM 上限")
    parser.add_argument("--n-null", type=int, default=1_000, help="经验零分布的试验次数；0 表示不做")
    parser.add_argument("--seed", type=int, default=12_110_200, help="零分布抽样的随机种子")
    parser.add_argument("--min-time-snr", type=float, default=MIN_TIME_SNR, help="入选时间采样点的平滑 Stokes I 信噪比下限")
    parser.add_argument("--min-peak-snr", type=float, default=MIN_PEAK_SNR, help="Stokes I 峰值信噪比低于这个值的分量不参与")
    parser.add_argument("--freq-min", type=float, default=None, help="使用的最低频率，MHz")
    parser.add_argument("--freq-max", type=float, default=None, help="使用的最高频率，MHz")
    parser.add_argument("--min-channels", type=int, default=32, help="每个分量至少需要的可用通道数")
    parser.add_argument("--stored-masks-only", action="store_true", help="只用 H5 里保存的通道掩码；默认还用脉冲外数据重新标记 RFI 通道")
    parser.add_argument("--rfi-fft", action="store_true", help="重新标记 RFI 通道时用 FFT 方法；默认用熵方法")
    parser.add_argument("--load-workers", type=int, default=1, help="读 H5 和重新标记 RFI 的进程数")
    args = parser.parse_args()

    errors = []
    if not args.rm_max > args.rm_min: errors.append(f"--rm-max 必须大于 --rm-min，当前 {args.rm_min:g}、{args.rm_max:g}")
    if args.n_null < 0: errors.append(f"--n-null 不能为负，当前 {args.n_null}")
    if args.min_channels < 2: errors.append(f"--min-channels 至少为 2，当前 {args.min_channels}")
    if args.load_workers < 1: errors.append(f"--load-workers 至少为 1，当前 {args.load_workers}")
    if args.output_dir.exists(): errors.append(f"输出目录已经存在，请换一个新目录: {args.output_dir}")
    if errors: raise ValueError("；".join(errors))
    files = discover_h5_files(args.cal_dir.resolve(), args.file_list, args.recursive)
    args.output_dir.mkdir(parents=True)
    print(f"找到 {len(files)} 个定标 H5", flush=True)

    # 2. 读入各文件的合格分量；多进程只做互相独立的逐文件读取，结果顺序与输入一致
    load = partial(
        load_file_components,
        freq_min=args.freq_min, freq_max=args.freq_max, min_time_snr=args.min_time_snr, min_peak_snr=args.min_peak_snr,
        min_channels=args.min_channels, stored_masks_only=args.stored_masks_only, rfi_fft=args.rfi_fft,
    )
    if args.load_workers == 1:
        loaded = [load(path) for path in files]
    else:
        with ProcessPoolExecutor(args.load_workers, mp_context=multiprocessing.get_context("spawn")) as pool: loaded = list(pool.map(load, files))
    bursts   = [burst for components, _ in loaded for burst in components]
    warnings = [warning for _, file_warnings in loaded for warning in file_warnings]
    for warning in warnings: print(f"WARNING: {warning}", flush=True)
    summary  = {
        "cal_dir"      : str(args.cal_dir.resolve()),
        "n_input_h5"   : len(files),
        "rm_min"       : args.rm_min,
        "rm_max"       : args.rm_max,
        "min_time_snr" : args.min_time_snr,
        "min_peak_snr" : args.min_peak_snr,
        "n_null"       : args.n_null,
        "seed"         : args.seed,
        "p_threshold"  : P_THRESHOLD,
        "warnings"     : warnings,
    }
    if not bursts:
        summary["status"] = "no_eligible_components"
        (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"没有合格的爆发分量，已写出 {args.output_dir / 'summary.json'}", flush=True)
        raise SystemExit(0)  # 没有合格分量也是有效结果

    # 3. 合成 time_pa_power，找峰，做零分布并给出状态
    fields, curves = stack_search(bursts, args.rm_min, args.rm_max, args.n_null, args.seed)
    summary.update(fields)

    # 4. 写四个结果文件
    pd.DataFrame([{
        "component_id"     : burst["id"],
        "file_name"        : burst["file_name"],
        "burst_idx"        : burst["burst_idx"],
        "i_peak_snr"       : burst["peak_snr"],
        "n_time_samples"   : burst["time_indices"].size,
        "time_indices"     : ";".join(map(str, burst["time_indices"])),
        "n_channels"       : burst["freq_mhz"].size,
        "freq_min_mhz"     : float(burst["freq_mhz"].min()),
        "freq_max_mhz"     : float(burst["freq_mhz"].max()),
        "offpulse_samples" : burst["p_noise"].shape[0],
    } for burst in bursts]).to_csv(args.output_dir / "selected_bursts.csv", index=False)
    maxima = np.array([]) if curves["null_maxima"] is None else curves["null_maxima"]
    np.savez_compressed(args.output_dir / "curves.npz", rm_grid=curves["rm_grid"], time_pa_power=curves["time_pa_power"], null_maxima=maxima)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_plot(args.output_dir / "burst_sync_rm.png", bursts, curves, summary)
    print(f"完成：status={summary['status']}，peak RM={summary['peak_rm_rad_m2']:.2f}，输出 {args.output_dir}", flush=True)

# fmt: on
