# fmt: off

# 共同 RM 搜索：把多个已标注的定标 H5 里的强时间采样点叠加起来，搜索它们共同的旋转量 (RM)。
#   1. 读入每个 *_cal.h5 和 attrs["bursts"] 中的区域，每个区域是一个爆发分量；RFI 只按整通道屏蔽，不使用逐像素掩码。
#   2. 只用 Stokes I 选时间采样点：各分量超过信噪比下限的采样点放在一起排序，保留使 sum(S/N²) / sqrt(n) 最大的前缀。
#      选样不看 Q、U 和 RM 曲线，避免用待检验的偏振信号反过来调节选样；入选的采样点可以只来自一个特别亮的爆发。
#   3. 在自动生成的 RM 网格上计算两种共同 RM 统计量：
#      time_pa_power：每个入选时间点的法拉第功率按噪声归一化后，跨时间点和爆发求和；各时间点的 PA 可以不同。这是主要统计量。
#      linear_degree_stack：每个爆发的 RM—线偏振度曲线各自稳健标准化，再按固定权重叠加。它是独立的交叉验证。
#   4. 经验零分布：从脉冲外的时间点抽样，沿用真实信号的时间点数量和通道掩码，在各搜索窗口内取最大值，把搜索了多少 RM 的试验因子算进显著性。
#   5. 逐个去掉一个爆发重新合成，检查峰值是否稳定。
# 输入文件可以来自不同的源、日期和分辨率。结果状态里的 both_methods 指两种统计量一致，不表示每个爆发都独立检出。
# 输出：--output-dir（必须是新目录）下的汇总表、曲线 npz、零分布、逐爆发影响表、运行记录和一张总图。
# 运行：python -m after.burst_sync_rm --cal-dir 定标目录 --output-dir 新目录 [--rm-min -1000 --rm-max 1000] [--test-window 名称:下限:上限]

import re, json, math, argparse, multiprocessing
import warnings as py_warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import h5py

import matplotlib
matplotlib.use("Agg")  # 无界面后端，服务器和批处理环境也能出图
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from . import C_M_S
from .burst_pol import build_automatic_rm_grid, profile_noise_statistics
from .rfi import cal_rfi, robust_channel_mask

NULL_RM_GRID_OVERSAMPLE = 4.0  # 零分布用的 RM 网格在一个 RMSF 半高宽内的间隔数；比正式网格粗，降低重复抽样的开销
PRIMARY_METHODS         = ("time_pa_power", "linear_degree_stack")  # 两种共同 RM 统计量


# 把 --test-window 的取值解析成搜索窗口；没有给时返回覆盖整个 RM 范围的 full 窗口
#   values : 取值列表，每项写成 名称:下限:上限；None 或空表示没有给
#   rm_min : RM 搜索范围的下限，rad/m^2
#   rm_max : RM 搜索范围的上限，rad/m^2
#   return : 窗口列表，每项是 {"name", "low", "high"}；名字不能重复，上下限要落在搜索范围内
def parse_search_windows(values, rm_min, rm_max):

    if not values: return [{"name": "full", "low": float(rm_min), "high": float(rm_max)}]

    windows = []
    names   = set()
    for value in values:
        parts = value.split(":")
        if len(parts) != 3: raise ValueError(f"--test-window 的写法是 NAME:LOW:HIGH，当前是 {value!r}")
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", parts[0].strip())
        if not name: raise ValueError(f"--test-window {value!r} 的名字是空的")
        if name in names: raise ValueError(f"--test-window 的名字重复: {name}")
        low  = float(parts[1])
        high = float(parts[2])
        if not np.isfinite(low) or not np.isfinite(high) or high <= low: raise ValueError(f"--test-window {value!r} 的上下限需要是有限数，且上限大于下限")
        if low < rm_min or high > rm_max: raise ValueError(f"检验窗口 {name}={low:g}:{high:g} 超出了 RM 搜索范围 {rm_min:g}:{rm_max:g}")
        names.add(name)
        windows.append({"name": name, "low": low, "high": high})

    return windows


# 选出主图和逐个剔除检查用的搜索窗口：优先取覆盖整个 RM 网格的窗口，没有时取与网格重叠最宽的；结果与窗口在命令行里的先后无关
#   windows : parse_search_windows 返回的窗口列表；除了完整的搜索范围，用户可能还给了 RM≈0 附近检查泄漏的窄窗口
#   rm_grid : RM 网格，rad/m^2
#   return  : 选中的窗口
def select_primary_plot_window(windows, rm_grid):

    if not windows: raise ValueError("画图至少需要一个搜索窗口")
    grid = np.asarray(rm_grid, dtype=np.float64)
    if grid.ndim != 1 or grid.size < 2: raise ValueError("RM 网格至少要有两个点")

    grid_low  = float(grid[0])
    grid_high = float(grid[-1])
    tolerance = 0.51 * abs(float(np.median(np.diff(grid))))
    covering  = [window for window in windows if window["low"] <= grid_low + tolerance and window["high"] >= grid_high - tolerance]
    if covering: return min(covering, key=lambda window: (abs(window["low"] - grid_low) + abs(window["high"] - grid_high), window["name"]))

    # 没有窗口覆盖整个网格时，取与网格重叠最宽的窗口
    return max(windows, key=lambda window: (
        max(0.0, min(window["high"], grid_high) - max(window["low"], grid_low)),
        window["high"] - window["low"], window["name"],
    ))


# 找出要处理的 *_cal.h5，返回去重并排序的绝对路径列表
#   cal_dir   : 定标目录
#   file_list : 文件清单的路径；每行一个绝对路径或相对 cal_dir 的路径，空行和 # 开头的行忽略。None 时在 cal_dir 里查找
#   recursive : 在 cal_dir 里查找时是否进入子目录
def discover_h5_files(cal_dir, file_list=None, recursive=False):

    cal_dir = cal_dir.resolve()
    if file_list is not None:
        lines = file_list.read_text(encoding="utf-8").splitlines()
        files = []
        for line in lines:
            value = line.strip()
            if not value or value.startswith("#"): continue
            path = Path(value)
            if not path.is_absolute(): path = cal_dir / path
            files.append(path.resolve())
    else:
        iterator = cal_dir.rglob("*_cal.h5") if recursive else cal_dir.glob("*_cal.h5")
        files    = [path.resolve() for path in iterator]

    unique  = sorted(set(files), key=str)
    missing = [path for path in unique if not path.is_file()]
    if missing:
        preview = "\n".join(f"  {path}" for path in missing[:10])
        raise FileNotFoundError(f"列出的定标 H5 不存在:\n{preview}")
    if not unique: raise FileNotFoundError(f"{cal_dir} 下没有 *_cal.h5")

    return unique


# 把 H5 的 attrs['bursts'] 解码成区域列表；属性可以是 JSON 字符串、字节串或已经解码的序列，每个区域要有时间和频率的起止索引
def decode_regions(value):

    if isinstance(value, bytes): value = value.decode("utf-8")
    if isinstance(value, str):
        decoded = json.loads(value)
    elif isinstance(value, (list, tuple)):
        decoded = list(value)
    else:
        raise TypeError(f"attrs['bursts'] 的类型不支持: {type(value).__name__}")
    if not isinstance(decoded, list): raise ValueError("attrs['bursts'] 解码后需要是列表")
    required  = {"time_start", "time_end", "freq_start", "freq_end"}
    validated = []
    for index, region in enumerate(decoded):
        if not isinstance(region, dict): raise TypeError(f"attrs['bursts'][{index}] 需要是字典，当前是 {type(region).__name__}")
        missing = sorted(required - set(region))
        if missing: raise ValueError(f"attrs['bursts'][{index}] 缺少 burst_detect 写入的字段: {', '.join(missing)}")
        validated.append(region)

    return validated


# 从打开的 H5 里读名为 name 的整通道掩码，返回 (n_channel,) 的 bool；没有这个数据集时返回全 False
def channel_mask(handle, name, n_channel):

    if name not in handle: return np.zeros(n_channel, dtype=bool)
    dataset = handle[name]
    if not isinstance(dataset, h5py.Dataset): raise TypeError(f"{handle.filename}: {name} 不是数据集")
    mask = np.asarray(dataset[...], dtype=bool)
    if mask.shape != (n_channel,): raise ValueError(f"{handle.filename}: 数据集 {name} 的形状是 {mask.shape}，应为 {(n_channel,)}")

    return mask


# 逐通道估计脉冲外噪声的方差
#   noise  : (时间, 通道) 的脉冲外数据
#   return : (通道,) 的方差
def robust_channel_variance(noise):

    values   = np.asarray(noise, dtype=np.float64)
    center   = np.nanmedian(values, axis=0, keepdims=True)
    sigma    = 1.4826 * np.nanmedian(np.abs(values - center), axis=0)  # 由中位数绝对偏差换算的 sigma
    fallback = np.nanstd(values, axis=0)

    # 得不到正值的通道先改用标准差；仍然不行的，用其余通道 sigma 的中位数
    bad        = ~np.isfinite(sigma) | (sigma <= 0)
    sigma[bad] = fallback[bad]
    positive   = sigma[np.isfinite(sigma) & (sigma > 0)]

    sigma[~np.isfinite(sigma) | (sigma <= 0)] = float(np.median(positive)) if positive.size else 1.0

    return sigma**2


# 一组数的稳健中心和尺度：中位数，以及由中位数绝对偏差换算的标准差（得不到正值时改用普通标准差）；没有有限值时返回两个 NaN
def robust_location_scale(values):

    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0: return math.nan, math.nan
    center = float(np.median(finite))
    scale  = float(1.4826 * np.median(np.abs(finite - center)))
    if not np.isfinite(scale) or scale <= 0: scale = float(np.std(finite))

    return center, scale


# 把一条曲线减去稳健中心、除以稳健尺度，得到无量纲的对比度（稳健 z）；尺度无效时返回全 0
def standardized_curve(values):

    center, scale = robust_location_scale(values)
    if not np.isfinite(scale) or scale <= 0: return np.zeros_like(values, dtype=np.float64)

    return (np.asarray(values, dtype=np.float64) - center) / scale


# 只用 Stokes I，在一个爆发区域里选出信噪比达到下限的候选时间采样点
# 时间轮廓是所用通道的平均，用脉冲外的中位数和 MAD 估计基线和噪声，再用 [0.25, 0.5, 0.25] 平滑，与单爆发分析的做法相同
#   stokes_i       : (时间, 通道) 的 Stokes I，已减去脉冲外基线
#   frequency_mask : (通道,) 的 bool，True 表示这个分量使用的通道
#   noise_mask     : (时间,) 的 bool，True 表示脉冲外的采样点
#   burst_region   : 爆发区域，用到 time_start 和 time_end
#   min_snr        : 信噪比下限；只用这个绝对下限，不用相对本爆发峰值的比例
#   return         : (选中采样点的 (时间,) bool, 摘要字典 {peak_sample, peak_snr, noise_sigma, sample_count}, (时间,) 的信噪比轮廓)
def i_only_time_candidates(stokes_i, frequency_mask, noise_mask, burst_region, *, min_snr):

    values      = np.asarray(stokes_i, dtype=np.float64)
    good        = np.asarray(frequency_mask, dtype=bool)
    noise       = np.asarray(noise_mask, dtype=bool)
    nsamp       = values.shape[0]
    selected    = np.zeros(nsamp, dtype=bool)
    snr_profile = np.full(nsamp, np.nan, dtype=np.float64)
    ts          = max(0, min(nsamp, int(burst_region["time_start"])))
    te          = max(0, min(nsamp, int(burst_region["time_end"])))
    if te <= ts or not np.any(good): return (selected, {"peak_sample": ts, "peak_snr": 0.0, "noise_sigma": math.nan, "sample_count": 0}, snr_profile)

    with py_warnings.catch_warnings():
        py_warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        profile = np.nanmean(values[:, good], axis=1)
    noise_center, noise_sigma = profile_noise_statistics(profile, noise)

    net             = np.nan_to_num(profile - noise_center, nan=0.0, posinf=0.0, neginf=0.0)
    smooth          = np.convolve(net, np.array([0.25, 0.5, 0.25], dtype=np.float64), mode="same")
    snr_profile     = np.asarray(smooth / noise_sigma, dtype=np.float64)
    region_snr      = snr_profile[ts:te]
    peak_offset     = int(np.argmax(region_snr))
    peak_sample     = ts + peak_offset
    peak_snr        = float(region_snr[peak_offset])
    selected[ts:te] = region_snr >= float(min_snr)

    return (
        selected,
        {
            "peak_sample": peak_sample, "peak_snr": peak_snr,
            "noise_sigma": float(noise_sigma), "sample_count": int(np.count_nonzero(selected)),
        },
        snr_profile,
    )


# 把所有分量的候选时间采样点放在一起，只按 Stokes I 信噪比选出一个统一的前缀
# 候选点按信噪比从高到低排序，对每个长度 k 的前缀计算 sum(S/N²) / sqrt(k)，保留第一次达到最大值的前缀；选样不看 Q、U 和 RM 曲线
#   bursts : load_file_components 给出的分量列表
#   return : (只保留入选采样点的分量列表, 选样摘要字典, 含全部候选点和是否入选的表)
def select_global_time_samples(bursts):

    if not bursts: raise ValueError("全局时间采样选择至少需要一个爆发")

    records = []
    for burst in bursts:
        if burst["time_snr"].shape != burst["time_indices"].shape:
            raise ValueError(f"{burst['component_id']}: time_snr 的形状 {burst['time_snr'].shape} 与 time_indices 的 {burst['time_indices'].shape} 不一致")
        if burst["i_time_total"].shape != burst["time_indices"].shape:
            raise ValueError(f"{burst['component_id']}: i_time_total 的形状 {burst['i_time_total'].shape} 与 time_indices 的 {burst['time_indices'].shape} 不一致")
        if burst["p_on"].shape[0] != burst["time_indices"].size: raise ValueError(f"{burst['component_id']}: p_on 的时间轴长度与 time_indices 不一致")
        for sample_offset, (time_index, sample_snr) in enumerate(zip(burst["time_indices"], burst["time_snr"])):
            value = float(sample_snr)
            if not np.isfinite(value) or value <= 0: continue
            records.append({
                "component_id": burst["component_id"], "file_name": burst["file_name"], "burst_idx": int(burst["burst_idx"]),
                "component_sample_offset": int(sample_offset), "time_index": int(time_index),
                "i_sample_snr": value, "i_snr_squared": value**2,
            })
    if not records: raise RuntimeError("没有 Stokes I 为有限正值的候选采样")

    table = pd.DataFrame(records)
    table = table.sort_values(["i_sample_snr", "component_id", "time_index"], ascending=[False, True, True], kind="mergesort").reset_index(drop=True)
    table.insert(0, "global_rank", np.arange(1, len(table) + 1, dtype=int))
    cumulative = np.cumsum(table["i_snr_squared"].to_numpy(dtype=np.float64))
    ranks      = table["global_rank"].to_numpy(dtype=np.float64)
    objective  = cumulative / np.sqrt(ranks)        # 每个前缀的 sum(S/N²) / sqrt(k)
    best_k     = int(np.argmax(objective)) + 1      # 入选的前缀长度

    table["cumulative_i_snr_squared"] = cumulative
    table["selection_objective"]      = objective
    table["selected"]                 = table["global_rank"] <= best_k

    selected_bursts = []
    for burst in bursts:
        component_rows = table[(table["component_id"] == burst["component_id"]) & table["selected"]]
        if component_rows.empty: continue
        offsets      = np.sort(component_rows["component_sample_offset"].to_numpy(dtype=int))
        i_time_total = burst["i_time_total"][offsets]
        selected_bursts.append(dict(
            burst, time_indices=burst["time_indices"][offsets], time_snr=burst["time_snr"][offsets], p_on=burst["p_on"][offsets],
            i_time_total=i_time_total, i_total=float(np.sum(i_time_total)),
        ))

    selected_values = table.loc[table["selected"], "i_sample_snr"].to_numpy(dtype=np.float64)
    total_snr2      = float(cumulative[-1])
    selected_snr2   = float(cumulative[best_k - 1])
    info            = {
        "strategy"                        : "global_i_snr2_over_sqrt_n",
        "candidate_component_count"       : int(len(bursts)),
        "selected_component_count"        : int(len(selected_bursts)),
        "candidate_sample_count"          : int(len(table)),
        "selected_sample_count"           : best_k,
        "objective"                       : "sum(i_sample_snr^2) / sqrt(n_selected)",
        "objective_max"                   : float(objective[best_k - 1]),
        "selected_snr_min"                : float(np.min(selected_values)),
        "selected_snr_median"             : float(np.median(selected_values)),
        "selected_snr_max"                : float(np.max(selected_values)),
        "candidate_i_snr_squared_sum"     : total_snr2,
        "selected_i_snr_squared_sum"      : selected_snr2,
        "selected_i_snr_squared_fraction" : (selected_snr2 / total_snr2 if total_snr2 > 0 else math.nan),
    }

    return selected_bursts, info, table


# 从文件名里取四位的文件编号（-Mxx- 后面的那一段）；匹配不到时用去掉扩展名的文件名
def short_file_id(file_name):

    match = re.search(r"-M\d{2}-(\d{4})-", file_name)

    return match.group(1) if match else Path(file_name).stem


# 分量编号：文件编号加 b 再加文件内的爆发序号，例如 0003b0
def component_id(file_name, burst_idx):

    return f"{short_file_id(file_name)}b{int(burst_idx)}"


# 去掉扩展名和末尾 _cal 的完整文件名
def unique_file_id(file_name):

    stem = Path(file_name).stem

    return stem[:-4] if stem.lower().endswith("_cal") else stem


# 分量编号有重复时，把重复的改成用完整文件名的编号，改完仍有重复就报错；直接修改 bursts 里的字典
def disambiguate_component_ids(bursts):

    counts = {}
    for burst in bursts: counts[burst["component_id"]] = counts.get(burst["component_id"], 0) + 1
    for burst in bursts:
        if counts[burst["component_id"]] > 1: burst["component_id"] = f"{unique_file_id(burst['file_name'])}b{int(burst['burst_idx'])}"
    resolved = [burst["component_id"] for burst in bursts]
    if len(resolved) != len(set(resolved)): raise ValueError("加上区分后缀之后，分量编号仍有重复")


# 法拉第变换：对每个时间采样点计算 F(RM) = Σ_通道 (Q+iU) exp[-2i RM (λ² - mean(λ²))]
# 减去平均 λ² 只改变相位的参考点，不改变功率峰的位置；RM 网格分块做矩阵乘法，控制内存占用
#   p_data       : (时间, 通道) 的复数 Q+iU
#   wave2_m2     : (通道,) 的波长平方，m^2
#   rm_grid      : (RM,) 的试验 RM，rad/m^2
#   chunk_size   : 每块处理的 RM 个数
#   output_dtype : 输出的复数类型
#   return       : (时间, RM) 的复数数组
def complex_faraday_transform(p_data, wave2_m2, rm_grid, chunk_size=256, output_dtype=np.complex128):

    dtype          = np.dtype(output_dtype)
    p_work         = np.asarray(p_data, dtype=dtype)
    wave2          = np.asarray(wave2_m2, dtype=np.float64)
    rm_values      = np.asarray(rm_grid, dtype=np.float64)
    wave2_centered = wave2 - float(np.mean(wave2))
    output         = np.empty((p_work.shape[0], rm_values.size), dtype=dtype)
    for first in range(0, rm_values.size, chunk_size):
        last                  = min(first + chunk_size, rm_values.size)
        phase                 = np.exp(-2j * wave2_centered[:, None] * rm_values[None, first:last]).astype(dtype, copy=False)
        output[:, first:last] = p_work @ phase

    return output


# 用脉冲外的数据重新标记 RFI 通道，返回两套 (通道,) 的 bool 掩码
#   iquv         : (Stokes, 时间, 通道) 的数据
#   noise_mask   : (时间,) 的 bool，True 表示脉冲外的采样点
#   fft          : True 用 FFT 方法，False 用熵方法
#   sigma        : 局部稳健通道统计的阈值
#   local_window : 局部统计的频率窗口宽度，通道数
#   grow         : 坏通道向两侧扩展的通道数
#   return       : (各 Stokes 平面分别检测后的并集, 跨 Stokes 的局部稳健检测结果)
def recompute_channel_rfi(iquv, noise_mask, *, fft, sigma, local_window, grow):

    recalculated = []
    for plane in iquv:
        channel, _ = cal_rfi(plane, noise_mask, down_time=1, down_freq=1, fft=fft)
        recalculated.append(channel)
    entropy_or_fft = np.logical_or.reduce(recalculated)
    robust         = robust_channel_mask(iquv, noise_mask, sigma=sigma, local_window=local_window, grow=grow)

    return entropy_or_fft, robust


# 读一个定标 H5，整理出其中每个可用的爆发分量
#   path               : *_cal.h5 的路径
#   freq_min           : 使用的最低频率，MHz；None 表示不限
#   freq_max           : 使用的最高频率，MHz；None 表示不限
#   min_time_snr       : 候选时间采样点的 Stokes I 信噪比下限
#   min_channels       : 一个分量至少需要的可用通道数
#   stored_masks_only  : True 时只用 H5 里保存的通道掩码，不重新标记 RFI
#   rfi_fft            : 重新标记 RFI 时是否用 FFT 方法
#   rfi_channel_sigma  : 局部稳健通道统计的阈值
#   rfi_channel_window : 局部统计的频率窗口宽度，通道数
#   rfi_channel_grow   : 坏通道向两侧扩展的通道数
#   return             : (分量字典的列表, 警告文字的列表)；用不了的区域记一条警告后跳过，文件结构不对时直接报错
def load_file_components(
    path, *,
    freq_min, freq_max, min_time_snr, min_channels, stored_masks_only,
    rfi_fft, rfi_channel_sigma, rfi_channel_window, rfi_channel_grow,
):

    # 1. 读数据和频率轴，检查形状；两路偏振的文件和没有标注的文件各记一条警告后跳过
    warnings = []
    with h5py.File(path, "r") as handle:
        if "data" not in handle or "freq" not in handle: raise KeyError(f"{path}: 定标 H5 需要有 data 和 freq")
        data_dataset = handle["data"]
        freq_dataset = handle["freq"]
        if not isinstance(data_dataset, h5py.Dataset): raise TypeError(f"{path}: data 不是数据集")
        if not isinstance(freq_dataset, h5py.Dataset): raise TypeError(f"{path}: freq 不是数据集")
        iquv = np.asarray(data_dataset[...], dtype=np.float64)
        freq = np.asarray(freq_dataset[...], dtype=np.float64)
        if iquv.ndim != 3 or iquv.shape[0] < 3: raise ValueError(f"{path}: data 的形状应为 (>=3, nsamp, nchan)，当前是 {iquv.shape}")
        if freq.shape != (iquv.shape[2],): raise ValueError(f"{path}: freq 的形状 {freq.shape} 与 data 的 {iquv.shape} 不一致")
        npol = int(handle.attrs["npol"])
        if npol not in (2, 4): raise ValueError(f"{path}: npol 需要是 2 或 4，当前是 {npol}")
        if npol == 2:
            warnings.append(f"{path.name}: npol={npol}; synchronized RM requires four products and was skipped")
            return [], warnings
        if "bursts" not in handle.attrs:
            warnings.append(f"{path.name}: missing attrs['bursts']; run after.burst_detect on this calibrated H5 before burst_sync_rm; skipped")
            return [], warnings
        regions      = decode_regions(handle.attrs["bursts"])
        stored_cal   = channel_mask(handle, "rfi_channel", freq.size)
        stored_burst = channel_mask(handle, "burst_rfi_channel", freq.size)

    if not regions:
        warnings.append(f"{path.name}: attrs['bursts'] is empty; skipped")
        return [], warnings

    # 2. 把区域的边界限制在数据范围内，去掉空的区域
    nsamp         = iquv.shape[1]
    valid_regions = []
    for burst_idx, region in enumerate(regions):
        ts = max(0, min(nsamp, int(region["time_start"])))
        te = max(0, min(nsamp, int(region["time_end"])))
        fs = max(0, min(freq.size, int(region["freq_start"])))
        fe = max(0, min(freq.size, int(region["freq_end"])))
        if te <= ts or fe <= fs:
            warnings.append(f"{path.name} burst {burst_idx}: empty/clipped region; skipped")
            continue
        clean_region = dict(region)
        clean_region.update({"time_start": ts, "time_end": te, "freq_start": fs, "freq_end": fe})
        valid_regions.append((burst_idx, clean_region))

    if not valid_regions: return [], warnings

    # 3. 所有区域之外的采样点是脉冲外噪声；逐 Stokes、逐通道减去脉冲外的中位数基线
    noise_mask = np.ones(nsamp, dtype=bool)
    for _, region in valid_regions: noise_mask[int(region["time_start"]) : int(region["time_end"])] = False
    if np.count_nonzero(noise_mask) < 3: raise ValueError(f"{path}: 脉冲外的时间采样不足三个")

    # I、Q、U 里任何一个采样点是 NaN 或 inf 的通道整个不用（只做整通道屏蔽）；否则 inf 会在 nan_to_num 里变成极大的数，污染法拉第变换
    required_stokes    = iquv[:3]
    finite_noise_count = np.sum(np.isfinite(required_stokes[:, noise_mask, :]), axis=1)
    nonfinite_channel  = np.any(finite_noise_count < 3, axis=0) | np.any(~np.isfinite(required_stokes), axis=(0, 1))
    with py_warnings.catch_warnings():
        py_warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        baseline = np.nanmedian(iquv[:, noise_mask, :], axis=1, keepdims=True)
    iquv = iquv - baseline

    # 4. 合并通道掩码：定标阶段的、检测阶段的、重新标记的两套，以及含非有限值的通道
    if stored_masks_only:
        recalculated = np.zeros(freq.size, dtype=bool)
        robust       = np.zeros(freq.size, dtype=bool)
    else:
        rfi_work             = np.nan_to_num(iquv, nan=0.0, posinf=0.0, neginf=0.0)
        recalculated, robust = recompute_channel_rfi(
            rfi_work, noise_mask,
            fft=rfi_fft, sigma=rfi_channel_sigma, local_window=rfi_channel_window, grow=rfi_channel_grow,
        )
    final_rfi = stored_cal | stored_burst | recalculated | robust | nonfinite_channel

    # 5. 逐个区域：确定可用通道，选候选时间采样点，存下爆发内和脉冲外的 Q+iU、I 强度和 Q/U 噪声方差
    components = []
    for burst_idx, region in valid_regions:
        channel_index = np.arange(freq.size)
        good          = (channel_index >= int(region["freq_start"])) & (channel_index < int(region["freq_end"])) & ~final_rfi  # 这个分量的可用通道
        if freq_min is not None: good &= freq >= freq_min
        if freq_max is not None: good &= freq <= freq_max
        if np.count_nonzero(good) < min_channels:
            warnings.append(f"{path.name} burst {burst_idx}: only {np.count_nonzero(good)} good channels; skipped")
            continue

        time_mask, time_info, time_snr_profile = i_only_time_candidates(iquv[0], good, noise_mask, region, min_snr=min_time_snr)
        times = np.flatnonzero(time_mask)
        if times.size == 0:
            warnings.append(f"{path.name} burst {burst_idx}: empty I-only time gate; skipped")
            continue

        # 可用通道里已经没有非有限值；nan_to_num 留着，保证传给法拉第变换的数组一定有限
        i_on              = np.nan_to_num(iquv[0, times][:, good], nan=0.0, posinf=0.0, neginf=0.0)
        q_on              = np.nan_to_num(iquv[1, times][:, good], nan=0.0, posinf=0.0, neginf=0.0)
        u_on              = np.nan_to_num(iquv[2, times][:, good], nan=0.0, posinf=0.0, neginf=0.0)
        q_noise           = np.nan_to_num(iquv[1, noise_mask][:, good], nan=0.0, posinf=0.0, neginf=0.0)
        u_noise           = np.nan_to_num(iquv[2, noise_mask][:, good], nan=0.0, posinf=0.0, neginf=0.0)
        variance_channel  = robust_channel_variance(q_noise) + robust_channel_variance(u_noise)
        variance_one_time = float(np.sum(variance_channel))
        if not np.isfinite(variance_one_time) or variance_one_time <= 0:
            warnings.append(f"{path.name} burst {burst_idx}: invalid Q/U noise variance; skipped")
            continue

        freq_good = freq[good]
        wave2     = (C_M_S / (freq_good * 1e6)) ** 2
        components.append(
            dict(
                component_id            = component_id(path.name, burst_idx),
                file_name               = path.name,
                file_path               = path,
                burst_idx               = burst_idx,
                peak_snr                = float(time_info["peak_snr"]),
                time_indices            = times,
                time_snr                = time_snr_profile[times],
                freq_mhz                = freq_good,
                wave2_m2                = wave2,
                p_on                    = q_on + 1j * u_on,
                p_noise                 = q_noise + 1j * u_noise,
                i_time_total            = np.sum(i_on, axis=1),
                i_total                 = float(np.sum(i_on)),
                noise_variance_one_time = variance_one_time,
                stored_cal_rfi_count    = int(np.count_nonzero(stored_cal)),
                stored_burst_rfi_count  = int(np.count_nonzero(stored_burst)),
                recalculated_rfi_count  = int(np.count_nonzero(recalculated)),
                robust_rfi_count        = int(np.count_nonzero(robust)),
                nonfinite_rfi_count     = int(np.count_nonzero(nonfinite_channel)),
                final_rfi_count         = int(np.count_nonzero(final_rfi)),
            )
        )

    return components, warnings


# 多进程读文件用的入口；payload 是 (路径, load_file_components 的关键字参数字典)
def load_file_components_worker(payload):

    path, options = payload

    return load_file_components(path, **options)


# linear_degree_stack 叠加各分量时用的固定权重，返回 (分量数,) 的数组
#   bursts           : 分量列表
#   mode             : "equal" 时全是 1；"peak-snr" 时是分量的 Stokes I 峰值信噪比除以它们的中位数
#   max_weight_ratio : peak-snr 的权重限制在中位数的 1/max_weight_ratio 到 max_weight_ratio 倍之间，避免一个特别亮的爆发主导叠加
def curve_weights(bursts, mode, max_weight_ratio):

    if mode == "equal": return np.ones(len(bursts), dtype=np.float64)
    if mode != "peak-snr": raise ValueError(f"未知的曲线加权方式: {mode}")
    raw    = np.asarray([max(burst["peak_snr"], np.finfo(float).tiny) for burst in bursts])
    median = float(np.median(raw))
    low    = median / max_weight_ratio
    high   = median * max_weight_ratio

    return np.clip(raw, low, high) / median


# 计算一个分量的 RM 曲线
#   burst      : 分量字典
#   rm_grid    : (RM,) 的试验 RM，rad/m^2
#   chunk_size : 法拉第变换每块处理的 RM 个数
#   return     : 字典。linear_degree (RM,) 是 Σ_时间 |F| / |Σ I|；time_pa_power_samples (时间, RM) 是每个采样点的 |F|² 除以单个采样点的 Q/U 噪声方差；
#                time_pa_power (RM,) 是后者沿时间求和，各采样点的 PA 可以不同，不需要先对齐相位
def individual_rm_curves(burst, rm_grid, chunk_size):

    faraday               = complex_faraday_transform(burst["p_on"], burst["wave2_m2"], rm_grid, chunk_size=chunk_size, output_dtype=np.complex128)
    variance              = max(burst["noise_variance_one_time"], np.finfo(float).tiny)
    linear_degree         = np.sum(np.abs(faraday), axis=0) / max(abs(burst["i_total"]), np.finfo(float).tiny)
    time_pa_power_samples = np.abs(faraday) ** 2 / variance
    time_pa_power         = np.sum(time_pa_power_samples, axis=0)

    return {"linear_degree": linear_degree, "time_pa_power": time_pa_power, "time_pa_power_samples": time_pa_power_samples}


# 把各分量的曲线合成两种共同 RM 统计量
#   bursts  : 参与合成的分量列表
#   curves  : {分量编号: individual_rm_curves 的结果}
#   weights : (分量数,) 的固定权重
#   return  : 字典。time_pa_power 是各分量已按噪声归一化的功率直接相加；linear_degree_stack 是各分量的线偏振度曲线各自稳健标准化后加权求和，
#             再除以 sqrt(Σ 权重²)，使分量个数不同时尺度大致可比
def combine_curves(bursts, curves, weights):

    time_pa_power       = sum(curves[burst["component_id"]]["time_pa_power"] for burst in bursts)
    denominator         = math.sqrt(float(np.sum(weights**2)))
    linear_degree_stack = sum(
        weight * standardized_curve(curves[burst["component_id"]]["linear_degree"])
        for burst, weight in zip(bursts, weights)
    ) / max(denominator, np.finfo(float).tiny)

    return {"time_pa_power": np.asarray(time_pa_power, dtype=np.float64), "linear_degree_stack": np.asarray(linear_degree_stack, dtype=np.float64)}


# 把精细网格上的实测曲线换到零分布用的较粗的 RM 网格上，统计量的定义与零试验完全相同
#   bursts          : 分量列表
#   fine_grid       : 精细的 RM 网格
#   fine_individual : {分量编号: 精细网格上的逐分量曲线}
#   fine_combined   : 精细网格上的合成曲线
#   target_grid     : 零分布用的 RM 网格
#   weights         : (分量数,) 的固定权重
#   return          : 字典。time_pa_power 直接线性插值；linear_degree_stack 先逐分量插值，在目标网格上重新稳健标准化，再加权叠加
def observed_curves_on_grid(bursts, fine_grid, fine_individual, fine_combined, target_grid, weights):

    time_pa_power       = np.interp(target_grid, fine_grid, fine_combined["time_pa_power"])
    denominator         = math.sqrt(float(np.sum(weights**2)))
    linear_degree_stack = sum(
        weight * standardized_curve(np.interp(target_grid, fine_grid, fine_individual[burst["component_id"]]["linear_degree"]))
        for burst, weight in zip(bursts, weights)
    ) / max(denominator, np.finfo(float).tiny)

    return {"time_pa_power": time_pa_power, "linear_degree_stack": np.asarray(linear_degree_stack, dtype=np.float64)}


# 在一个搜索窗口内找曲线的最大值，返回 (峰值处的 RM, 峰值处的统计量, 峰值处的稳健 z)；稳健 z 用整条曲线来标准化
def peak_in_window(rm_grid, curve, window):

    inside  = (rm_grid >= window["low"]) & (rm_grid <= window["high"])
    indices = np.flatnonzero(inside)
    if indices.size == 0: raise ValueError(f"检验窗口 {window['name']} 内没有 RM 网格点")
    local       = np.asarray(curve)[inside]
    local_index = int(np.nanargmax(local))
    index       = int(indices[local_index])
    z_curve     = standardized_curve(curve)

    return (float(rm_grid[index]), float(curve[index]), float(z_curve[index]))


# 预先算好各分量脉冲外采样点的法拉第变换，供每次零试验抽样
#   bursts     : 分量列表
#   rm_grid    : 零分布用的 RM 网格
#   pool_size  : 每个分量参与变换的脉冲外采样点数上限，0 表示全部；不会少于这个分量入选的时间采样点数
#   rng        : 抽取采样点用的随机数发生器
#   chunk_size : 法拉第变换每块处理的 RM 个数
#   return     : ({分量编号: (采样点, RM) 的复数变换}, {分量编号: 用到的脉冲外采样点序号})
def precompute_noise_transforms(bursts, rm_grid, pool_size, rng, chunk_size):

    transforms   = {}
    pool_indices = {}
    for burst in bursts:
        available = burst["p_noise"].shape[0]
        requested = available if pool_size == 0 else min(pool_size, available)
        requested = max(requested, burst["time_indices"].size)
        requested = min(requested, available)
        if requested < burst["time_indices"].size: raise ValueError(f"{burst['component_id']}: 脉冲外只有 {available} 个采样，不够抽取 {burst['time_indices'].size} 个采样的时间窗")
        if requested == available:
            chosen = np.arange(available, dtype=int)
        else:
            chosen = np.sort(rng.choice(available, size=requested, replace=False))
        pool_indices[burst["component_id"]] = chosen
        transforms[burst["component_id"]]   = complex_faraday_transform(
            burst["p_noise"][chosen], burst["wave2_m2"], rm_grid,
            chunk_size=chunk_size, output_dtype=np.complex64,
        )
        print(f"  null pool {burst['component_id']}: {requested}/{available} off-pulse samples transformed", flush=True)

    return transforms, pool_indices


# 做一次零试验：每个分量从自己的脉冲外变换里不放回地抽取与入选采样点同样多的采样点，按实测数据的定义合成两种统计量
#   bursts           : 分量列表
#   noise_transforms : precompute_noise_transforms 给出的变换
#   weights          : (分量数,) 的固定权重
#   rng              : 抽样用的随机数发生器
#   return           : 字典，time_pa_power 和 linear_degree_stack 各是 (RM,) 的曲线
def null_trial_curves(bursts, noise_transforms, weights, rng):

    time_pa_power = None
    linear_stack  = None
    for burst, weight in zip(bursts, weights):
        pool          = noise_transforms[burst["component_id"]]
        chosen        = rng.choice(pool.shape[0], size=burst["time_indices"].size, replace=False)
        faraday       = pool[chosen]
        variance      = max(burst["noise_variance_one_time"], np.finfo(float).tiny)
        time_curve    = np.sum(np.abs(faraday) ** 2, axis=0) / variance
        linear_curve  = np.sum(np.abs(faraday), axis=0)
        linear_z      = weight * standardized_curve(linear_curve)
        time_pa_power = time_curve if time_pa_power is None else time_pa_power + time_curve
        linear_stack  = linear_z if linear_stack is None else linear_stack + linear_z
    linear_stack /= max(math.sqrt(float(np.sum(weights**2))), np.finfo(float).tiny)

    return {"time_pa_power": np.asarray(time_pa_power, dtype=np.float64), "linear_degree_stack": np.asarray(linear_stack, dtype=np.float64)}


# 经验零分布：重复做零试验，每次在各搜索窗口内取最大值，由此得到把搜索范围算进去的经验 p 值
# 每种统计量同时记录原始最大值和曲线稳健标准化后的最大对比度，显著性用后者；p = (超过次数 + 1) / (试验次数 + 1)，不会给出 0
#   bursts          : 分量列表
#   observed_curves : 零分布网格上的实测曲线
#   rm_grid         : 零分布用的 RM 网格
#   windows         : 搜索窗口列表
#   weights         : (分量数,) 的固定权重
#   n_null          : 零试验的次数
#   pool_size       : 每个分量参与变换的脉冲外采样点数上限，0 表示全部
#   seed            : 随机种子；抽样池用 seed，零试验用 seed + 1
#   chunk_size      : 法拉第变换每块处理的 RM 个数
#   return          : (每种统计量、每个窗口一行的汇总表, 零分布最大值的数组字典, 各分量抽样池的采样点序号字典)
def run_empirical_null(bursts, observed_curves, rm_grid, windows, weights, *, n_null, pool_size, seed, chunk_size):

    observed        = {}
    raw_maxima      = {}
    contrast_maxima = {}
    window_masks    = {window["name"]: (rm_grid >= window["low"]) & (rm_grid <= window["high"]) for window in windows}
    for method in PRIMARY_METHODS:
        for window in windows:
            key                  = (method, window["name"])
            observed[key]        = peak_in_window(rm_grid, observed_curves[method], window)
            raw_maxima[key]      = np.empty(n_null, dtype=np.float64)
            contrast_maxima[key] = np.empty(n_null, dtype=np.float64)

    pool_rng                       = np.random.default_rng(seed)
    noise_transforms, pool_indices = precompute_noise_transforms(bursts, rm_grid, pool_size, pool_rng, chunk_size)
    trial_rng                      = np.random.default_rng(seed + 1)
    progress_step                  = max(1, n_null // 10)
    for trial in range(n_null):
        trial_curves = null_trial_curves(bursts, noise_transforms, weights, trial_rng)
        for method in PRIMARY_METHODS:
            raw_curve      = trial_curves[method]
            contrast_curve = standardized_curve(raw_curve)
            for window in windows:
                mask                                             = window_masks[window["name"]]
                raw_maxima[(method, window["name"])][trial]      = float(np.nanmax(raw_curve[mask]))
                contrast_maxima[(method, window["name"])][trial] = float(np.nanmax(contrast_curve[mask]))
        if (trial + 1) % progress_step == 0 or trial + 1 == n_null: print(f"  null trials {trial + 1}/{n_null}", flush=True)

    rows = []
    for method in PRIMARY_METHODS:
        for window in windows:
            observed_rm, observed_statistic, observed_z = observed[(method, window["name"])]

            raw_values           = raw_maxima[(method, window["name"])]
            contrast_values      = contrast_maxima[(method, window["name"])]
            raw_exceedances      = int(np.count_nonzero(raw_values >= observed_statistic))
            contrast_exceedances = int(np.count_nonzero(contrast_values >= observed_z))
            rows.append(
                {
                    "method"                            : method,
                    "method_role"                       : "requested",
                    "window"                            : window["name"],
                    "window_rm_min"                     : window["low"],
                    "window_rm_max"                     : window["high"],
                    "null_grid_peak_rm"                 : observed_rm,
                    "observed_null_grid_peak_statistic" : observed_statistic,
                    "observed_null_grid_peak_robust_z"  : observed_z,
                    "raw_null_exceedances"              : raw_exceedances,
                    "contrast_null_exceedances"         : contrast_exceedances,
                    # 不带前缀的显著性字段用的是 RM 对比度的零分布
                    "null_exceedances"        : contrast_exceedances,
                    "n_null"                  : n_null,
                    "empirical_p_raw_power"   : float((raw_exceedances + 1) / (n_null + 1)),
                    "empirical_p_rm_contrast" : float((contrast_exceedances + 1) / (n_null + 1)),
                    "empirical_p"             : float((contrast_exceedances + 1) / (n_null + 1)),
                    "raw_null_p95"            : float(np.percentile(raw_values, 95)),
                    "raw_null_p99"            : float(np.percentile(raw_values, 99)),
                    "contrast_null_p95"       : float(np.percentile(contrast_values, 95)),
                    "contrast_null_p99"       : float(np.percentile(contrast_values, 99)),
                    "null_p95_max_statistic"  : float(np.percentile(contrast_values, 95)),
                    "null_p99_max_statistic"  : float(np.percentile(contrast_values, 99)),
                }
            )
    pool_archive = {component: indices.astype(np.int32) for component, indices in pool_indices.items()}
    null_archive = {}
    for (method, window_name), values in raw_maxima.items(): null_archive[f"raw__{method}__{window_name}"] = values
    for (method, window_name), values in contrast_maxima.items():
        null_archive[f"contrast__{method}__{window_name}"] = values
        # 不带前缀的键与 empirical_p 对应，是最大稳健 z 的分布
        null_archive[f"{method}__{window_name}"] = values

    return pd.DataFrame(rows), null_archive, pool_archive


# 精细网格上每种统计量、每个窗口的实测峰值，返回每个组合一行的表
def fine_grid_summary(rm_grid, combined, windows):

    rows = []
    for method in PRIMARY_METHODS:
        for window in windows:
            rm, statistic, robust_z = peak_in_window(rm_grid, combined[method], window)
            rows.append({
                "method": method, "method_role": "requested", "window": window["name"],
                "fine_grid_peak_rm": rm, "fine_grid_peak_statistic": statistic, "fine_grid_peak_robust_z": robust_z,
            })

    return pd.DataFrame(rows)


# 逐个去掉一个分量重新合成，看共同 RM 的峰移动了多少
#   bursts        : 分量列表；不足两个时返回空表
#   individual    : {分量编号: 逐分量曲线}
#   weights       : (分量数,) 的固定权重
#   rm_grid       : RM 网格
#   window        : 找峰用的搜索窗口
#   full_combined : 全部分量的合成曲线
#   rm_rmsf_fwhm  : RMSF 的半高全宽，rad/m^2
#   return        : 每个被去掉的分量、每种统计量一行的表；peak_shift_rmsf 是峰的移动量除以 RMSF 半高全宽，不超过 1 时 stable_within_one_rmsf 为 True
def leave_one_burst_out_summary(bursts, individual, weights, rm_grid, window, full_combined, rm_rmsf_fwhm):

    columns = [
        "excluded_component", "excluded_n_time_samples", "excluded_i_snr_squared_sum", "remaining_components",
        "method", "full_peak_rm", "loo_peak_rm", "loo_peak_robust_z",
        "peak_shift_rad_m2", "peak_shift_rmsf", "stable_within_one_rmsf",
    ]
    if len(bursts) < 2: return pd.DataFrame(columns=columns)

    full_peaks = {method: peak_in_window(rm_grid, full_combined[method], window)[0] for method in PRIMARY_METHODS}
    rows       = []
    for excluded_index, excluded in enumerate(bursts):
        retained         = [burst for index, burst in enumerate(bursts) if index != excluded_index]
        retained_weights = np.delete(weights, excluded_index)
        retained_curves  = {burst["component_id"]: individual[burst["component_id"]] for burst in retained}
        loo_combined     = combine_curves(retained, retained_curves, retained_weights)
        for method in PRIMARY_METHODS:
            loo_rm, _, loo_z = peak_in_window(rm_grid, loo_combined[method], window)
            shift            = abs(float(loo_rm) - float(full_peaks[method]))
            shift_rmsf       = shift / max(float(rm_rmsf_fwhm), np.finfo(float).tiny)
            rows.append(
                {
                    "excluded_component"         : excluded["component_id"],
                    "excluded_n_time_samples"    : excluded["time_indices"].size,
                    "excluded_i_snr_squared_sum" : float(np.sum(excluded["time_snr"] ** 2)),
                    "remaining_components"       : len(retained),
                    "method"                     : method,
                    "full_peak_rm"               : float(full_peaks[method]),
                    "loo_peak_rm"                : float(loo_rm),
                    "loo_peak_robust_z"          : float(loo_z),
                    "peak_shift_rad_m2"          : shift,
                    "peak_shift_rmsf"            : shift_rmsf,
                    "stable_within_one_rmsf"     : bool(shift_rmsf <= 1.0),
                }
            )

    return pd.DataFrame(rows, columns=columns)


# 取出某个统计量在某个搜索窗口里的零分布汇总行；没有做零分布或没有这一行时返回 None
def null_row(null_table, method, window_name):

    if null_table is None: return None
    selected = null_table[(null_table["method"] == method) & (null_table["window"] == window_name)]

    return None if selected.empty else selected.iloc[0]


# 把某个统计量的经验 p 值和超过次数写成图例用的文字
def null_p_text(null_table, method, window_name):

    row = null_row(null_table, method, window_name)
    if row is None: return "null disabled"

    return f"p={float(row['empirical_p']):.4g} ({int(row['null_exceedances'])}/{int(row['n_null'])} exceed)"


# 画共同 RM 搜索的总图：逐时间采样点的 RM 功率热图、两种合成统计量的全范围曲线、主峰附近的放大图，以及两种统计量各自的零分布
#   output_path      : 图的保存路径
#   rm_grid          : RM 网格
#   bursts           : 入选的分量列表
#   individual       : {分量编号: 逐分量曲线}
#   combined         : 合成曲线
#   windows          : 搜索窗口列表
#   null_table       : 零分布的汇总表；没有做零分布时是 None，对应的两个子图写明未启用
#   null_maxima      : 零分布最大值的数组字典；没有做时是 None
#   rm_rmsf_fwhm     : RMSF 的半高全宽，rad/m^2
#   global_time_info : 全局选样的摘要
#   run_label        : 写在标题里的标签；None 时由文件名里的源名和日期拼出
def write_plot(output_path, rm_grid, bursts, individual, combined, windows, null_table, null_maxima, rm_rmsf_fwhm, global_time_info, run_label=None):

    colors         = {"time_pa_power": "#11845B", "linear_degree_stack": "#E76F2E"}
    labels         = {"time_pa_power": "Time-resolved PA power (primary)", "linear_degree_stack": "Linear-degree stack (validation)"}
    primary_window = select_primary_plot_window(windows, rm_grid)
    rm_step        = float(np.median(np.diff(rm_grid)))
    full_width     = float(rm_grid[-1] - rm_grid[0])
    method_z       = {method: standardized_curve(combined[method]) for method in PRIMARY_METHODS}
    method_peaks   = {method: peak_in_window(rm_grid, combined[method], primary_window) for method in PRIMARY_METHODS}

    observation_matches = [re.match(r"(?P<source>.+?)-(?P<date>\d{8})-", burst["file_name"]) for burst in bursts]
    matched_dates       = sorted({match.group("date") for match in observation_matches if match is not None})
    matched_sources     = {match.group("source") for match in observation_matches if match is not None}
    normalized_sources  = {re.sub(r"S\d+$", "", source) for source in matched_sources}
    if run_label:
        observation = run_label
    elif len(matched_dates) > 1 and len(normalized_sources) == 1:
        source      = next(iter(normalized_sources))
        observation = f"{source}  {matched_dates[0]}–{matched_dates[-1]} ({len(matched_dates)} dates)"
    elif len(matched_dates) == 1 and len(matched_sources) == 1:
        observation = f"{next(iter(matched_sources))}  {matched_dates[0]}"
    else:
        observation = Path(bursts[0]["file_name"]).stem
    band_min   = min(float(burst["freq_mhz"].min()) for burst in bursts)
    band_max   = max(float(burst["freq_mhz"].max()) for burst in bursts)
    total_time = sum(burst["time_indices"].size for burst in bursts)
    n_null     = int(null_table["n_null"].iloc[0]) if null_table is not None and not null_table.empty else 0

    with plt.rc_context({
        "font.size": 10, "axes.titlesize": 13, "axes.labelsize": 10,
        "axes.facecolor": "#FAFBFC", "figure.facecolor": "white",
        "axes.grid": True, "grid.alpha": 0.18, "grid.linewidth": 0.7,
        "legend.frameon": True, "legend.framealpha": 0.92,
    }):
        fig       = plt.figure(figsize=(17, 14), constrained_layout=True)
        grid      = fig.add_gridspec(3, 2, height_ratios=(1.15, 1.0, 0.95))
        heat_axis = fig.add_subplot(grid[0, :])
        full_axis = fig.add_subplot(grid[1, 0])
        zoom_axis = fig.add_subplot(grid[1, 1])
        null_axes = (fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[2, 1]))

        fig.suptitle(
            (
                f"{observation} — synchronized time-sample RM stack\n"
                f"{len(bursts)} components · {total_time}/"
                f"{global_time_info['candidate_sample_count']} global-I "
                f"time samples · "
                f"I-S/N cutoff={global_time_info['selected_snr_min']:.1f} · "
                f"{band_min:.1f}–{band_max:.1f} MHz · "
                rf"$\Delta$RM={rm_step:.1f} rad m$^{{-2}}$ · "
                rf"RMSF FWHM={rm_rmsf_fwhm:.1f} rad m$^{{-2}}$ · "
                f"{n_null} null trials · channel masks only (pixel mask off)"
            ),
            fontsize    = 17,
            linespacing = 1.45,
        )

        sample_curves        = []
        sample_labels        = []
        component_centers    = []
        component_labels     = []
        component_boundaries = []
        row_offset           = 0
        for burst, match in zip(bursts, observation_matches):
            sample_power   = individual[burst["component_id"]]["time_pa_power_samples"]
            expected_shape = (burst["time_indices"].size, rm_grid.size)
            if sample_power.shape != expected_shape:
                raise ValueError(f"{burst['component_id']}: 逐时间采样的 TimePA 功率形状 {sample_power.shape} 与应有的 {expected_shape} 不一致")
            date_prefix = f"{match.group('date')}  " if len(matched_dates) > 1 and match is not None else ""
            for sample_index, sample_snr, curve in zip(burst["time_indices"], burst["time_snr"], sample_power):
                sample_curves.append(standardized_curve(curve))
                sample_labels.append(f"{date_prefix}{burst['component_id']}:t{int(sample_index)}   I-S/N={float(sample_snr):.1f}")
            component_centers.append(row_offset + 0.5 * (burst["time_indices"].size - 1))
            component_labels.append(
                f"{date_prefix}{burst['component_id']}   $N_t$={burst['time_indices'].size}, "
                f"I-S/N={burst['time_snr'].min():.1f}–{burst['time_snr'].max():.1f}"
            )
            row_offset += burst["time_indices"].size
            if row_offset < total_time: component_boundaries.append(row_offset - 0.5)

        individual_matrix = np.vstack(sample_curves)
        clipped_low       = -2.5
        clipped_high      = 6.0
        normalization     = TwoSlopeNorm(vmin=clipped_low, vcenter=0.0, vmax=clipped_high)
        image             = heat_axis.imshow(
            np.clip(individual_matrix, clipped_low, clipped_high), aspect="auto", origin="upper",
            extent=(float(rm_grid[0]), float(rm_grid[-1]), total_time - 0.5, -0.5),
            cmap="RdBu_r", norm=normalization, interpolation="nearest",
        )
        heat_axis.grid(False)
        heat_axis.set_title("Per-time-sample TimePA RM-power response (each row standardized independently; grouped by burst)")
        heat_axis.set_xlabel(r"RM (rad m$^{-2}$)")
        heat_axis.set_ylabel("Selected time sample")
        if total_time <= 30:
            heat_axis.set_yticks(np.arange(total_time))
            heat_axis.set_yticklabels(sample_labels, fontsize=7)
        else:
            heat_axis.set_yticks(component_centers)
            heat_axis.set_yticklabels(component_labels, fontsize=7)
        for boundary in component_boundaries: heat_axis.axhline(boundary, color="black", linewidth=0.8, alpha=0.65, zorder=3)
        window_mask    = (rm_grid >= primary_window["low"]) & (rm_grid <= primary_window["high"])
        window_indices = np.flatnonzero(window_mask)
        for row_index, curve in enumerate(individual_matrix):
            peak_index = window_indices[np.argmax(curve[window_mask])]
            heat_axis.scatter(rm_grid[peak_index], row_index, s=18, marker="o", facecolor="none", edgecolor="white", linewidth=0.8, zorder=4)
        primary_peak_rm = method_peaks["time_pa_power"][0]
        heat_axis.axvline(primary_peak_rm, color="#FFE66D", linestyle="--", linewidth=1.6, label=f"TimePA combined peak: {primary_peak_rm:.0f}")
        heat_axis.legend(loc="upper right", fontsize=9)
        colorbar = fig.colorbar(image, ax=heat_axis, pad=0.01, aspect=35, shrink=0.92)
        colorbar.set_label("Per-time-sample TimePA robust z (display clipped at −2.5, 6)")

        for method in PRIMARY_METHODS:
            peak_rm, _, peak_z = method_peaks[method]
            full_axis.plot(
                rm_grid, method_z[method], color=colors[method], linewidth=1.6,
                label=(f"{labels[method]}\nRM={peak_rm:.0f}, z={peak_z:.2f}, {null_p_text(null_table, method, primary_window['name'])}"),
            )
            full_axis.axvline(peak_rm, color=colors[method], linestyle=":", linewidth=1.1, alpha=0.9)
        if max(float(np.nanmax(curve)) for curve in method_z.values()) > 30:
            full_axis.set_yscale("symlog", linthresh=3.0, linscale=1.0)
            full_axis.text(0.99, 0.02, "symlog y-scale", transform=full_axis.transAxes, ha="right", va="bottom", fontsize=8, color="0.4")
        full_axis.axhline(0.0, color="0.45", linewidth=0.8)
        full_axis.axhline(3.0, color="0.45", linewidth=0.8, linestyle="--", alpha=0.7)
        for window in windows:
            if (window["high"] - window["low"]) < 0.98 * full_width: full_axis.axvspan(window["low"], window["high"], color="#5B8FF9", alpha=0.06)
        full_axis.set_title("Combined search statistics — full RM range")
        full_axis.set_xlabel(r"RM (rad m$^{-2}$)")
        full_axis.set_ylabel("Robust z across searched RM")
        full_axis.legend(loc="best", fontsize=8)
        peak_separation = abs(method_peaks["time_pa_power"][0] - method_peaks["linear_degree_stack"][0])
        full_axis.text(
            0.02,
            0.02,
            (
                rf"Method peak separation: {peak_separation:.0f} rad m$^{{-2}}$ "
                f"= {peak_separation / rm_rmsf_fwhm:.2f} RMSF"
            ),
            transform = full_axis.transAxes,
            ha        = "left",
            va        = "bottom",
            fontsize  = 8,
            bbox      = {"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
        )

        zoom_half_width = max(4.0 * rm_rmsf_fwhm, 10.0 * rm_step)
        zoom_low        = max(float(rm_grid[0]), primary_peak_rm - zoom_half_width)
        zoom_high       = min(float(rm_grid[-1]), primary_peak_rm + zoom_half_width)
        zoom_mask       = (rm_grid >= zoom_low) & (rm_grid <= zoom_high)
        for method in PRIMARY_METHODS:
            zoom_axis.plot(rm_grid[zoom_mask], method_z[method][zoom_mask], color=colors[method], linewidth=1.8, label=labels[method])
        zoom_axis.axvspan(
            primary_peak_rm - 0.5 * rm_rmsf_fwhm, primary_peak_rm + 0.5 * rm_rmsf_fwhm,
            color=colors["time_pa_power"], alpha=0.08, label="One RMSF FWHM",
        )
        zoom_axis.axvline(primary_peak_rm, color=colors["time_pa_power"], linestyle="--", linewidth=1.3)
        zoom_axis.axhline(0.0, color="0.45", linewidth=0.8)
        zoom_axis.axhline(3.0, color="0.45", linewidth=0.8, linestyle="--", alpha=0.7)
        if max(float(np.nanmax(curve[zoom_mask])) for curve in method_z.values()) > 30: zoom_axis.set_yscale("symlog", linthresh=3.0, linscale=1.0)
        zoom_axis.set_xlim(zoom_low, zoom_high)
        zoom_axis.set_title(f"Blind-search peak detail — centered at RM={primary_peak_rm:.0f}")
        zoom_axis.set_xlabel(r"RM (rad m$^{-2}$)")
        zoom_axis.set_ylabel("Robust z across searched RM")
        zoom_axis.legend(loc="best", fontsize=8)

        for axis, method in zip(null_axes, PRIMARY_METHODS):
            row = null_row(null_table, method, primary_window["name"])
            if row is None or null_maxima is None:
                axis.grid(False)
                axis.text(0.5, 0.5, f"{labels[method]}\nEmpirical null disabled (--n-null 0)", ha="center", va="center", transform=axis.transAxes, fontsize=12)
                axis.set_xticks([])
                axis.set_yticks([])
                continue

            values    = null_maxima[f"{method}__{primary_window['name']}"]
            observed  = float(row["observed_null_grid_peak_robust_z"])
            p95       = float(row["null_p95_max_statistic"])
            p99       = float(row["null_p99_max_statistic"])
            ratio     = observed / max(p99, np.finfo(float).tiny)
            use_log_x = observed > 5.0 * p99 and np.all(values > 0) and observed > 0
            if use_log_x:
                lower = max(float(np.min(values)) * 0.95, np.finfo(float).tiny)
                bins  = np.geomspace(lower, observed * 1.08, 46).tolist()
                axis.set_xscale("log")
            else:
                bins = 42
            axis.hist(values, bins=bins, color=colors[method], alpha=0.7, edgecolor="white", linewidth=0.35)
            axis.axvspan(p95, p99, color="#F3C969", alpha=0.2)
            axis.axvline(p95, color="#B7791F", linestyle="--", linewidth=1.0, label=f"null p95={p95:.3g}")
            axis.axvline(p99, color="#9C4221", linestyle=":", linewidth=1.3, label=f"null p99={p99:.3g}")
            axis.axvline(observed, color="#C53030", linewidth=2.0, label=f"observed={observed:.3g} ({ratio:.2f}× p99)")
            detected = float(row["empirical_p"]) <= 0.01
            axis.set_title(f"{labels[method]} — off-pulse RM-contrast null", color="#147D64" if detected else "0.2")
            axis.set_xlabel(f"Maximum robust-z RM contrast over blind-search window ({primary_window['name']!r})")
            axis.set_ylabel("Null trials")
            axis.legend(loc="upper right", fontsize=7)
            axis.text(
                0.02,
                0.96,
                (
                    f"{'DETECTED' if detected else 'NOT DETECTED'}\n"
                    f"RM={float(row['null_grid_peak_rm']):.0f} rad m$^{{-2}}$\n"
                    f"{null_p_text(null_table, method, primary_window['name'])}"
                ),
                transform = axis.transAxes,
                ha        = "left",
                va        = "top",
                fontsize  = 9,
                color     = "#147D64" if detected else "0.3",
                bbox      = {"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#9AE6B4" if detected else "0.8", "alpha": 0.94},
            )

        fig.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 转成有限的浮点数；转不了或不是有限数时返回 None，这样能写进标准 JSON
def finite_float_or_none(value):

    if value is None: return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None

    return converted if np.isfinite(converted) else None


# 组装 run_summary.json 的内容：输入规模、选样、频率覆盖、RM 网格、两种统计量的峰值和显著性、逐个剔除的稳定性和产物文件名
# RM 对比度的经验 p 值不超过 0.01 算检出；两种统计量的峰相差不超过一个 RMSF 半高全宽算一致
# 状态名里的 both_methods 指两种统计量，不要求入选的采样点来自多个爆发。非有限的数一律写成 None
#   args             : 命令行参数
#   files            : 输入的 H5 列表
#   bursts           : 入选的分量列表
#   global_time_info : 全局选样的摘要
#   summary_table    : 每种统计量、每个窗口一行的汇总表
#   leave_one_out    : 逐个剔除的结果表
#   primary_window   : 主搜索窗口
#   rm_grid_info     : RM 网格的参数
#   warnings         : 警告文字的列表
#   return           : 可以直接写成 JSON 的字典
def build_run_summary(*, args, files, bursts, global_time_info, summary_table, leave_one_out, primary_window, rm_grid_info, warnings):

    detection_threshold = 0.01
    method_results      = {}
    for method in PRIMARY_METHODS:
        selected = summary_table[(summary_table["method"] == method) & (summary_table["window"] == primary_window["name"])]
        if selected.empty: continue
        row        = selected.iloc[0]
        p_value    = finite_float_or_none(row.get("empirical_p_rm_contrast", row.get("empirical_p")))
        method_loo = leave_one_out[leave_one_out["method"] == method]
        if method_loo.empty:
            loo_stable_fraction = None
            loo_max_shift_rmsf  = None
        else:
            loo_stable_fraction = float(method_loo["stable_within_one_rmsf"].astype(bool).mean())
            loo_max_shift_rmsf  = finite_float_or_none(method_loo["peak_shift_rmsf"].max())
        method_results[method] = {
            "peak_rm_rad_m2"                : finite_float_or_none(row.get("fine_grid_peak_rm")),
            "peak_statistic"                : finite_float_or_none(row.get("fine_grid_peak_statistic")),
            "peak_robust_z"                 : finite_float_or_none(row.get("fine_grid_peak_robust_z")),
            "empirical_p_rm_contrast"       : p_value,
            "null_exceedances"              : (
                int(row["contrast_null_exceedances"])
                if "contrast_null_exceedances" in row and pd.notna(row["contrast_null_exceedances"])
                else None
            ),
            "detected_p_le_0_01"            : (bool(p_value <= detection_threshold) if p_value is not None else None),
            "leave_one_out_stable_fraction" : loo_stable_fraction,
            "leave_one_out_max_shift_rmsf"  : loo_max_shift_rmsf,
        }

    method_rms = []
    for method in PRIMARY_METHODS:
        if method in method_results:
            peak_rm = method_results[method]["peak_rm_rad_m2"]
            if peak_rm is not None: method_rms.append(peak_rm)
    if len(method_rms) == len(PRIMARY_METHODS):
        peak_separation      = abs(float(method_rms[0]) - float(method_rms[1]))
        peak_separation_rmsf = peak_separation / float(rm_grid_info["rmsf_fwhm"])
        methods_consistent   = peak_separation_rmsf <= 1.0
    else:
        peak_separation      = None
        peak_separation_rmsf = None
        methods_consistent   = None

    detections = []
    marginal   = []
    for result in method_results.values():
        detected = result["detected_p_le_0_01"]
        if detected is not None: detections.append(detected)
        empirical_p = result["empirical_p_rm_contrast"]
        if empirical_p is not None: marginal.append(empirical_p <= 0.05)
    if not detections:
        status = "null_not_run"
    elif len(detections) == len(PRIMARY_METHODS) and all(detections):
        status = "robust_both_methods" if methods_consistent else "both_methods_peak_disagreement"
    elif any(detections):
        status = "one_method_detected_consistent" if methods_consistent else "one_method_detected_peak_disagreement"
    elif len(marginal) == len(PRIMARY_METHODS) and all(marginal) and methods_consistent:
        status = "marginal_both_methods"
    else:
        status = "no_robust_detection"

    selected_sample_snr = np.concatenate([burst["time_snr"].astype(np.float64, copy=False) for burst in bursts])
    selected_peak_snr   = np.asarray([burst["peak_snr"] for burst in bursts], dtype=np.float64)
    channel_counts      = np.asarray([burst["freq_mhz"].size for burst in bursts], dtype=np.int64)
    i_snr_equivalent    = math.sqrt(float(global_time_info["selected_i_snr_squared_sum"]))

    return {
        "schema_version" : 1,
        "run_label"      : args.run_label,
        "status"         : status,
        "input"          : {
            "cal_dir"                   : str(args.cal_dir.resolve()),
            "h5_file_count"             : len(files),
            "selected_h5_file_count"    : len({str(burst["file_path"]) for burst in bursts}),
            "candidate_component_count" : int(global_time_info["candidate_component_count"]),
            "selected_component_count"  : len(bursts),
            "selected_component_ids"    : [burst["component_id"] for burst in bursts],
        },
        "time_selection": {
            "strategy"                        : global_time_info["strategy"],
            "candidate_sample_count"          : int(global_time_info["candidate_sample_count"]),
            "selected_sample_count"           : int(global_time_info["selected_sample_count"]),
            "selected_i_snr_cutoff"           : finite_float_or_none(global_time_info["selected_snr_min"]),
            "selected_i_snr_median"           : float(np.median(selected_sample_snr)),
            "selected_i_snr_max"              : float(np.max(selected_sample_snr)),
            "selected_i_snr_squared_fraction" : finite_float_or_none(global_time_info["selected_i_snr_squared_fraction"]),
            "i_snr_equivalent"                : i_snr_equivalent,
            "component_peak_i_snr_min"        : float(np.min(selected_peak_snr)),
            "component_peak_i_snr_median"     : float(np.median(selected_peak_snr)),
            "component_peak_i_snr_max"        : float(np.max(selected_peak_snr)),
        },
        "frequency": {
            "requested_min_mhz"           : args.freq_min,
            "requested_max_mhz"           : args.freq_max,
            "actual_min_mhz"              : min(float(burst["freq_mhz"].min()) for burst in bursts),
            "actual_max_mhz"              : max(float(burst["freq_mhz"].max()) for burst in bursts),
            "usable_channel_count_min"    : int(np.min(channel_counts)),
            "usable_channel_count_median" : float(np.median(channel_counts)),
            "usable_channel_count_max"    : int(np.max(channel_counts)),
        },
        "rm_search": {
            "min_rad_m2"       : args.rm_min,
            "max_rad_m2"       : args.rm_max,
            "grid_size"        : int(rm_grid_info["n_rm"]),
            "grid_step_rad_m2" : float(rm_grid_info["rm_step"]),
            "rmsf_fwhm_rad_m2" : float(rm_grid_info["rmsf_fwhm"]),
            "primary_window"   : {"name": primary_window["name"], "min_rad_m2": primary_window["low"], "max_rad_m2": primary_window["high"]},
            "n_null"           : args.n_null,
            "curve_weighting"  : args.curve_weighting,
        },
        "methods"           : method_results,
        "method_comparison" : {
            "peak_separation_rad_m2": peak_separation, "peak_separation_rmsf": peak_separation_rmsf,
            "consistent_within_one_rmsf": methods_consistent,
        },
        "warnings"          : warnings,
        "artifacts"         : {
            "plot": "burst_sync_rm.png", "method_summary": "burst_sync_rm_summary.csv",
            "selected_bursts": "selected_bursts.csv", "time_sample_selection": "time_sample_selection.csv",
            "leave_one_out": "leave_one_burst_out.csv", "curves": "burst_sync_rm_curves.npz",
        },
    }


# 没有分量通过 Stokes I 的筛选时，照常写出一套结果：状态为 no_eligible_components 的 JSON、CSV、文本摘要、空的选样表和一张说明图
# 没有合格的爆发是一个有效的结果，不是程序出错；只有依赖 RM 曲线的 npz 不写
#   args          : 命令行参数
#   files         : 输入的 H5 列表
#   loaded_bursts : 筛选前读到的全部分量
#   output_dir    : 输出目录
#   warnings      : 警告文字的列表
def write_no_eligible_result(*, args, files, loaded_bursts, output_dir, warnings):

    candidate_samples = int(sum(burst["time_indices"].size for burst in loaded_bursts))
    candidate_files   = len({str(burst["file_path"]) for burst in loaded_bursts})
    candidate_snr     = np.asarray([burst["peak_snr"] for burst in loaded_bursts], dtype=np.float64)
    if args.freq_min is None and args.freq_max is None:
        frequency_text = "all available frequencies"
    else:
        low            = "band start" if args.freq_min is None else f"{args.freq_min:g}"
        high           = "band end" if args.freq_max is None else f"{args.freq_max:g}"
        frequency_text = f"{low}–{high} MHz"
    message         = (
        f"No burst component survived the configured Stokes-I selection "
        f"(min component peak S/N={args.min_peak_snr:g}, min time-sample S/N={args.min_time_snr:g})."
    )
    result_warnings = [*warnings, message]
    empty_methods   = {
        method: {
            "peak_rm_rad_m2": None, "peak_statistic": None, "peak_robust_z": None,
            "empirical_p_rm_contrast": None, "null_exceedances": None, "detected_p_le_0_01": None,
            "leave_one_out_stable_fraction": None, "leave_one_out_max_shift_rmsf": None,
        }
        for method in PRIMARY_METHODS
    }
    run_summary     = {
        "schema_version" : 1,
        "run_label"      : args.run_label,
        "status"         : "no_eligible_components",
        "input"          : {
            "cal_dir": str(args.cal_dir.resolve()), "h5_file_count": len(files), "candidate_h5_file_count": candidate_files, "selected_h5_file_count": 0,
            "candidate_component_count": len(loaded_bursts), "selected_component_count": 0, "selected_component_ids": [],
        },
        "time_selection" : {
            "strategy"                        : "global_i_snr2_over_sqrt_n",
            "candidate_sample_count"          : candidate_samples,
            "selected_sample_count"           : 0,
            "selected_i_snr_cutoff"           : None,
            "selected_i_snr_median"           : None,
            "selected_i_snr_max"              : None,
            "selected_i_snr_squared_fraction" : 0.0,
            "i_snr_equivalent"                : 0.0,
            "component_peak_i_snr_min"        : (float(np.min(candidate_snr)) if candidate_snr.size else None),
            "component_peak_i_snr_median"     : (float(np.median(candidate_snr)) if candidate_snr.size else None),
            "component_peak_i_snr_max"        : (float(np.max(candidate_snr)) if candidate_snr.size else None),
        },
        "frequency"         : {
            "requested_min_mhz": args.freq_min, "requested_max_mhz": args.freq_max, "actual_min_mhz": None, "actual_max_mhz": None,
            "usable_channel_count_min": None, "usable_channel_count_median": None, "usable_channel_count_max": None,
        },
        "rm_search"         : {
            "min_rad_m2": args.rm_min, "max_rad_m2": args.rm_max, "grid_size": None, "grid_step_rad_m2": None,
            "rmsf_fwhm_rad_m2": None, "primary_window": None,
            "n_null": args.n_null, "curve_weighting": args.curve_weighting,
        },
        "methods"           : empty_methods,
        "method_comparison" : {"peak_separation_rad_m2": None, "peak_separation_rmsf": None, "consistent_within_one_rmsf": None},
        "warnings"          : result_warnings,
        "artifacts"         : {
            "plot": "burst_sync_rm.png", "method_summary": "burst_sync_rm_summary.csv",
            "selected_bursts": "selected_bursts.csv", "time_sample_selection": "time_sample_selection.csv",
            "leave_one_out": "leave_one_burst_out.csv", "curves": None,
        },
    }
    (output_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    summary_rows = []
    for method in PRIMARY_METHODS:
        summary_rows.append(
            {
                "run_label"                   : args.run_label,
                "status"                      : "no_eligible_components",
                "n_input_h5_files"            : len(files),
                "n_candidate_components"      : len(loaded_bursts),
                "n_members"                   : 0,
                "n_candidate_time_samples"    : candidate_samples,
                "n_selected_time_samples"     : 0,
                "i_snr_equivalent"            : 0.0,
                "requested_frequency_min_mhz" : args.freq_min,
                "requested_frequency_max_mhz" : args.freq_max,
                "method"                      : method,
                "method_role"                 : "requested",
                "window"                      : "full",
                "fine_grid_peak_rm"           : None,
                "fine_grid_peak_robust_z"     : None,
                "empirical_p_rm_contrast"     : None,
            }
        )
    pd.DataFrame(summary_rows).to_csv(output_dir / "burst_sync_rm_summary.csv", index=False)
    pd.DataFrame(columns=[
        "rank", "component_id", "file_name", "file_path", "burst_idx",
        "i_peak_snr", "n_time_samples",
    ]).to_csv(output_dir / "selected_bursts.csv", index=False)
    candidate_rows = []
    for burst in loaded_bursts:
        for time_index, sample_snr in zip(burst["time_indices"], burst["time_snr"]):
            candidate_rows.append({
                "component_id": burst["component_id"], "file_name": burst["file_name"], "burst_idx": burst["burst_idx"],
                "time_index": int(time_index), "i_sample_snr": float(sample_snr),
                "selected": False, "rejection": "component_peak_below_min_peak_snr",
            })
    pd.DataFrame(candidate_rows, columns=[
        "component_id", "file_name", "burst_idx",
        "time_index", "i_sample_snr", "selected", "rejection",
    ]).to_csv(output_dir / "time_sample_selection.csv", index=False)
    pd.DataFrame(columns=[
        "excluded_component", "method",
        "full_peak_rm", "loo_peak_rm", "peak_shift_rmsf", "stable_within_one_rmsf",
    ]).to_csv(output_dir / "leave_one_burst_out.csv", index=False)

    with plt.rc_context({"figure.facecolor": "white", "font.size": 12}):
        figure, axis = plt.subplots(figsize=(11, 5.5))
        axis.axis("off")
        axis.text(0.5, 0.62, args.run_label or "Stacked-RM search", ha="center", va="center", fontsize=22, weight="bold")
        axis.text(0.5, 0.42, "No eligible Stokes-I burst component", ha="center", va="center", fontsize=17, color="#9C4221")
        axis.text(
            0.5, 0.25,
            (f"{len(files)} input H5 · {len(loaded_bursts)} candidates · "
             f"peak S/N ≥ {args.min_peak_snr:g} · sample S/N ≥ {args.min_time_snr:g} · {frequency_text}"),
            ha="center", va="center", fontsize=12, color="0.3",
        )
        figure.savefig(output_dir / "burst_sync_rm.png", dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(figure)
    (output_dir / "burst_sync_rm_summary.txt").write_text(
        "\n".join([
            "Synchronized time-sample RM stack", f"run_label={args.run_label}",
            "status=no_eligible_components", message, "", *result_warnings,
        ]) + "\n",
        encoding="utf-8",
    )
    script_path = Path(__file__).resolve()
    manifest    = {
        "script"      : str(script_path),
        "run_label"   : args.run_label,
        "cal_dir"     : str(args.cal_dir.resolve()),
        "output_dir"  : str(output_dir),
        "input_files" : [str(path) for path in files],
        "status"      : "no_eligible_components",
        "pixel_mask"  : "not read or applied",
        "selection"   : {
            "min_time_snr": args.min_time_snr, "min_peak_snr": args.min_peak_snr,
            "freq_min": args.freq_min, "freq_max": args.freq_max, "min_channels": args.min_channels,
        },
        "warnings"    : result_warnings,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":

    # 1. 命令行参数、搜索窗口和输入文件
    parser = argparse.ArgumentParser(description="叠加多个爆发的强时间采样点，搜索共同的 RM")
    parser.add_argument("--cal-dir", type=Path, required=True, help="定标目录，里面是 burst_detect 已写入 attrs['bursts'] 的 *_cal.h5")
    parser.add_argument("--output-dir", type=Path, required=True, help="输出目录，必须是还不存在的新目录")
    parser.add_argument("--run-label", default=None, help="写在图和汇总里的观测或分组标签，不影响选样和统计量")
    parser.add_argument("--file-list", type=Path, default=None, help="文件清单：每行一个 H5 的绝对路径或相对 --cal-dir 的路径；空行和 # 开头的行忽略")
    parser.add_argument("--recursive", action="store_true", help="在 --cal-dir 下递归查找 *_cal.h5")
    parser.add_argument("--rm-min", type=float, default=-50_000.0, help="RM 下限；网格步长自动计算")
    parser.add_argument("--rm-max", type=float, default=50_000.0, help="RM 上限；网格步长自动计算")
    parser.add_argument("--test-window", action="append", default=None, metavar="NAME:LOW:HIGH", help="经验零分布的搜索窗口，可重复给多个；默认是整个 RM 网格")
    parser.add_argument("--n-null", type=int, default=1_000, help="经验零分布的抽样次数；0 表示不做")
    parser.add_argument("--seed", type=int, default=12_110_200, help="零分布抽样的随机种子")
    parser.add_argument("--null-pool-size", type=int, default=0, help="每个爆发参与变换的脉冲外采样点数上限；0 表示全部，取小一些可以快速试跑")
    parser.add_argument("--min-time-snr", type=float, default=5.0, help="候选时间采样点的 Stokes I 信噪比下限；各爆发的候选点再统一选取")
    parser.add_argument("--min-peak-snr", type=float, default=5.0, help="Stokes I 峰值信噪比低于这个值的分量不参与")
    parser.add_argument("--max-bursts", type=int, default=None, help="只保留 Stokes I 信噪比最高的前 N 个分量")
    parser.add_argument("--freq-min", type=float, default=None, help="使用的最低频率，MHz")
    parser.add_argument("--freq-max", type=float, default=None, help="使用的最高频率，MHz")
    parser.add_argument("--min-channels", type=int, default=32, help="每个分量至少需要的未屏蔽通道数")
    parser.add_argument("--stored-masks-only", action="store_true", help="只用 H5 里保存的 rfi_channel 和 burst_rfi_channel；默认还会用脉冲外数据重新标记 RFI 通道")
    parser.add_argument("--rfi-fft", action="store_true", help="重新标记 RFI 通道时用 FFT 方法；默认用熵方法")
    parser.add_argument("--rfi-channel-sigma", type=float, default=6.0, help="局部稳健通道统计的阈值")
    parser.add_argument("--rfi-channel-window", type=int, default=31, help="局部通道统计的频率窗口宽度")
    parser.add_argument("--rfi-channel-grow", type=int, default=1, help="坏通道向两侧扩展的通道数")
    parser.add_argument("--curve-weighting", choices=("equal", "peak-snr"), default="equal", help="linear_degree_stack 的固定权重；默认等权，避免高信噪比的爆发被重复加权")
    parser.add_argument("--max-weight-ratio", type=float, default=4.0, help="peak-snr 加权时，权重相对中位数的最大倍数")
    parser.add_argument("--transform-chunk-size", type=int, default=256, help="每次矩阵乘法处理的试验 RM 个数")
    parser.add_argument("--load-workers", type=int, default=1, help="读 H5 和重新标记 RFI 的进程数")
    args = parser.parse_args()

    # 这些参数写错后程序不会自己报错，会悄悄算出别的东西，或者读完全部文件才失败
    errors = []
    if not np.isfinite(args.rm_min) or not np.isfinite(args.rm_max) or args.rm_max <= args.rm_min:
        errors.append(f"--rm-min 和 --rm-max 必须是有限数且 --rm-max > --rm-min，当前 {args.rm_min:g}、{args.rm_max:g}")
    if args.n_null < 0: errors.append(f"--n-null 不能为负，当前 {args.n_null}")
    if args.null_pool_size < 0: errors.append(f"--null-pool-size 不能为负，当前 {args.null_pool_size}")
    if args.min_time_snr < 0 or args.min_peak_snr < 0: errors.append("信噪比阈值不能为负")
    if args.max_bursts is not None and args.max_bursts < 1: errors.append(f"--max-bursts 必须是正数，当前 {args.max_bursts}")
    if args.min_channels < 2: errors.append(f"--min-channels 至少为 2，当前 {args.min_channels}")
    if args.freq_min is not None and args.freq_max is not None and args.freq_max <= args.freq_min: errors.append("--freq-max 必须大于 --freq-min")
    if args.max_weight_ratio < 1: errors.append(f"--max-weight-ratio 至少为 1，当前 {args.max_weight_ratio:g}")
    if args.transform_chunk_size < 1: errors.append(f"--transform-chunk-size 必须是正数，当前 {args.transform_chunk_size}")
    if args.load_workers < 1: errors.append(f"--load-workers 至少为 1，当前 {args.load_workers}")
    if args.file_list is None and not args.cal_dir.is_dir(): errors.append(f"--cal-dir 不是有效目录: {args.cal_dir}")
    if errors: raise ValueError("；".join(errors))
    cal_dir    = args.cal_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists(): raise FileExistsError(f"输出目录已经存在，请换一个新目录: {output_dir}")
    windows = parse_search_windows(args.test_window, args.rm_min, args.rm_max)
    files   = discover_h5_files(cal_dir, args.file_list, args.recursive)

    # 2. 读 H5，整理出候选分量；输入检查通过后才建输出目录。多进程只做相互独立的逐文件读取，汇总的顺序与输入一致
    output_dir.mkdir(parents=True)
    print(f"Found {len(files)} calibrated H5 files in {cal_dir}", flush=True)
    bursts       = []
    warnings     = []
    load_options = {
        "freq_min"           : args.freq_min,
        "freq_max"           : args.freq_max,
        "min_time_snr"       : args.min_time_snr,
        "min_channels"       : args.min_channels,
        "stored_masks_only"  : args.stored_masks_only,
        "rfi_fft"            : args.rfi_fft,
        "rfi_channel_sigma"  : args.rfi_channel_sigma,
        "rfi_channel_window" : args.rfi_channel_window,
        "rfi_channel_grow"   : args.rfi_channel_grow,
    }
    payloads = [(path, load_options) for path in files]
    if args.load_workers == 1:
        loaded_files = map(load_file_components_worker, payloads)
        executor     = None
    else:
        print(f"Loading H5 files with {args.load_workers} spawned workers...", flush=True)
        executor     = ProcessPoolExecutor(max_workers=args.load_workers, mp_context=multiprocessing.get_context("spawn"))
        loaded_files = executor.map(load_file_components_worker, payloads, chunksize=1)
    try:
        progress_step = max(1, len(files) // 10)
        for index, (components, file_warnings) in enumerate(loaded_files, start=1):
            bursts.extend(components)
            warnings.extend(file_warnings)
            if args.load_workers > 1 and (index % progress_step == 0 or index == len(files)): print(f"  loaded {index}/{len(files)} H5 files", flush=True)
    finally:
        if executor is not None: executor.shutdown(wait=True)

    # 3. 只用 Stokes I 选分量和时间采样点：先去掉峰值信噪比太低的分量，再跨分量统一选时间采样点；没有合格的分量时写出一套状态明确的结果后正常退出
    loaded_bursts = bursts
    bursts        = [burst for burst in loaded_bursts if burst["peak_snr"] >= args.min_peak_snr]
    bursts.sort(key=lambda burst: burst["peak_snr"], reverse=True)
    if args.max_bursts is not None: bursts = bursts[: args.max_bursts]
    if not bursts:
        missing_labels = sum("missing attrs['bursts']" in warning for warning in warnings)
        if missing_labels == len(files): raise RuntimeError("所有定标 H5 都没有 attrs['bursts']；先运行 after.burst_detect，再运行 burst_sync_rm")
        write_no_eligible_result(args=args, files=files, loaded_bursts=loaded_bursts, output_dir=output_dir, warnings=warnings)
        print(f"DONE status=no_eligible_components output={output_dir}", flush=True)
        raise SystemExit(0)  # 没有合格的分量也是一个有效结果，结果集已经写出
    disambiguate_component_ids(bursts)
    bursts, global_time_info, time_sample_table = select_global_time_samples(bursts)
    if not bursts: raise RuntimeError("全局 Stokes I 时间采样选择之后没有留下任何分量")

    print(
        f"Global Stokes-I time selection: {global_time_info['selected_sample_count']}/{global_time_info['candidate_sample_count']} samples, "
        f"{global_time_info['selected_component_count']}/{global_time_info['candidate_component_count']} components, "
        f"S/N cutoff={global_time_info['selected_snr_min']:.2f}",
        flush=True,
    )
    print(f"Selected {len(bursts)} burst components:", flush=True)
    for burst in bursts:
        print(
            f"  {burst['component_id']}: I-peak S/N={burst['peak_snr']:.2f}, time={burst['time_indices'].size}, "
            f"selected-I-S/N={burst['time_snr'].min():.2f}-{burst['time_snr'].max():.2f}, "
            f"channels={burst['freq_mhz'].size}, band={burst['freq_mhz'].min():.1f}-{burst['freq_mhz'].max():.1f} MHz, "
            f"channel-RFI={burst['final_rfi_count']}",
            flush=True,
        )
    for warning in warnings: print(f"WARNING: {warning}", flush=True)

    # 4. RM 网格、逐分量曲线和合成曲线；精细网格用来量峰值，零分布用较粗的网格以减少计算量，两者的步长都由波长平方的覆盖范围决定
    lambda2_sets              = [burst["wave2_m2"] for burst in bursts]
    rm_grid, rm_grid_info     = build_automatic_rm_grid(args.rm_min, args.rm_max, lambda2_sets)
    null_grid, null_grid_info = build_automatic_rm_grid(args.rm_min, args.rm_max, lambda2_sets, oversample=NULL_RM_GRID_OVERSAMPLE)
    weights                   = curve_weights(bursts, args.curve_weighting, args.max_weight_ratio)

    individual = {}
    print(
        f"Automatic RM grid: {rm_grid.size} points, step={rm_grid_info['rm_step']:.3f} rad/m^2, "
        f"RMSF FWHM={rm_grid_info['rmsf_fwhm']:.3f} rad/m^2",
        flush=True,
    )
    print(f"Computing observed curves on {rm_grid.size} RM points...", flush=True)
    for burst in bursts:
        individual[burst["component_id"]] = individual_rm_curves(burst, rm_grid, args.transform_chunk_size)
        print(f"  observed {burst['component_id']}", flush=True)
    combined           = combine_curves(bursts, individual, weights)
    observed_null_grid = observed_curves_on_grid(bursts, rm_grid, individual, combined, null_grid, weights)

    # 5. 峰值汇总和经验零分布
    fine_table   = fine_grid_summary(rm_grid, combined, windows)
    null_table   = None
    null_archive = None
    pool_archive = None
    if args.n_null > 0:
        print(f"Computing off-pulse null on {null_grid.size} RM points for {args.n_null} trials...", flush=True)
        null_table, null_archive, pool_archive = run_empirical_null(
            bursts, observed_null_grid, null_grid, windows, weights,
            n_null=args.n_null, pool_size=args.null_pool_size, seed=args.seed, chunk_size=args.transform_chunk_size,
        )
        summary_table = fine_table.merge(null_table, on=["method", "method_role", "window"], how="left")
    else:
        summary_table = fine_table

    # 6. 写汇总表、逐个剔除的结果、选样表和入选分量表
    member_string  = ";".join(burst["component_id"] for burst in bursts)
    channel_counts = np.asarray([burst["freq_mhz"].size for burst in bursts], dtype=np.int64)
    run_metadata   = {
        "run_label"                   : args.run_label,
        "n_input_h5_files"            : len(files),
        "n_selected_h5_files"         : len({str(burst["file_path"]) for burst in bursts}),
        "n_candidate_components"      : int(global_time_info["candidate_component_count"]),
        "n_members"                   : len(bursts),
        "members"                     : member_string,
        "n_candidate_time_samples"    : int(global_time_info["candidate_sample_count"]),
        "n_selected_time_samples"     : int(global_time_info["selected_sample_count"]),
        "i_snr_equivalent"            : math.sqrt(float(global_time_info["selected_i_snr_squared_sum"])),
        "selected_i_snr_cutoff"       : float(global_time_info["selected_snr_min"]),
        "selected_i_snr_median"       : float(global_time_info["selected_snr_median"]),
        "selected_i_snr_max"          : float(global_time_info["selected_snr_max"]),
        "requested_frequency_min_mhz" : args.freq_min,
        "requested_frequency_max_mhz" : args.freq_max,
        "actual_frequency_min_mhz"    : min(float(burst["freq_mhz"].min()) for burst in bursts),
        "actual_frequency_max_mhz"    : max(float(burst["freq_mhz"].max()) for burst in bursts),
        "usable_channels_min"         : int(np.min(channel_counts)),
        "usable_channels_median"      : float(np.median(channel_counts)),
        "usable_channels_max"         : int(np.max(channel_counts)),
        "curve_weighting"             : args.curve_weighting,
        "rm_grid_size"                : rm_grid_info["n_rm"],
        "rm_grid_step"                : rm_grid_info["rm_step"],
        "rm_rmsf_fwhm"                : rm_grid_info["rmsf_fwhm"],
        "rm_grid_samples_per_fwhm"    : rm_grid_info["samples_per_fwhm"],
        "null_rm_grid_step"           : null_grid_info["rm_step"],
    }
    for column_name, value in reversed(list(run_metadata.items())): summary_table.insert(0, column_name, value)
    summary_table.to_csv(output_dir / "burst_sync_rm_summary.csv", index=False)
    primary_window = select_primary_plot_window(windows, rm_grid)
    leave_one_out  = leave_one_burst_out_summary(bursts, individual, weights, rm_grid, primary_window, combined, float(rm_grid_info["rmsf_fwhm"]))
    leave_one_out.to_csv(output_dir / "leave_one_burst_out.csv", index=False)

    time_sample_table.to_csv(output_dir / "time_sample_selection.csv", index=False)
    candidate_counts = time_sample_table.groupby("component_id").size().to_dict()
    selection_rows   = []
    for rank, (burst, weight) in enumerate(zip(bursts, weights), start=1):
        selection_rows.append(
            {
                "rank"                       : rank,
                "component_id"               : burst["component_id"],
                "file_name"                  : burst["file_name"],
                "file_path"                  : str(burst["file_path"]),
                "burst_idx"                  : burst["burst_idx"],
                "i_peak_snr"                 : burst["peak_snr"],
                "curve_weight"               : float(weight),
                "time_indices"               : ";".join(str(int(value)) for value in burst["time_indices"]),
                "selected_time_i_snr"        : ";".join(f"{float(value):.6g}" for value in burst["time_snr"]),
                "candidate_time_samples"     : int(candidate_counts.get(burst["component_id"], 0)),
                "n_time_samples"             : burst["time_indices"].size,
                "selected_time_i_snr_min"    : float(np.min(burst["time_snr"])),
                "selected_time_i_snr_median" : float(np.median(burst["time_snr"])),
                "selected_time_i_snr_max"    : float(np.max(burst["time_snr"])),
                "n_frequency_channels"       : burst["freq_mhz"].size,
                "frequency_min_mhz"          : float(burst["freq_mhz"].min()),
                "frequency_max_mhz"          : float(burst["freq_mhz"].max()),
                "stored_cal_rfi_count"       : burst["stored_cal_rfi_count"],
                "stored_burst_rfi_count"     : burst["stored_burst_rfi_count"],
                "recalculated_rfi_count"     : burst["recalculated_rfi_count"],
                "robust_rfi_count"           : burst["robust_rfi_count"],
                "nonfinite_rfi_count"        : burst["nonfinite_rfi_count"],
                "final_rfi_count"            : burst["final_rfi_count"],
                "offpulse_sample_count"      : int(burst["p_noise"].shape[0]),
            }
        )
    pd.DataFrame(selection_rows).to_csv(output_dir / "selected_bursts.csv", index=False)

    # 7. 保存曲线、零分布和抽样池的 npz
    curve_archive = {"rm_grid": rm_grid}
    for method, curve in combined.items(): curve_archive[f"combined__{method}"] = curve
    for burst in bursts:
        for name, curve in individual[burst["component_id"]].items(): curve_archive[f"{burst['component_id']}__{name}"] = curve
    np.savez_compressed(output_dir / "burst_sync_rm_curves.npz", **curve_archive)
    if null_archive is not None and pool_archive is not None:
        np.savez_compressed(output_dir / "offpulse_null_maxima.npz", rm_grid=null_grid, **null_archive)
        np.savez_compressed(output_dir / "offpulse_pool_indices.npz", **pool_archive)

    # 8. 画总图，写 run_summary.json、run_manifest.json 和文本摘要
    write_plot(
        output_dir / "burst_sync_rm.png", rm_grid, bursts, individual, combined,
        windows, null_table, null_archive,
        float(rm_grid_info["rmsf_fwhm"]), global_time_info, args.run_label,
    )

    run_summary = build_run_summary(
        args=args, files=files, bursts=bursts, global_time_info=global_time_info,
        summary_table=summary_table, leave_one_out=leave_one_out,
        primary_window=primary_window, rm_grid_info=rm_grid_info, warnings=warnings,
    )
    (output_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    script_path = Path(__file__).resolve()
    manifest    = {
        "script"         : str(script_path),
        "run_label"      : args.run_label,
        "cal_dir"        : str(cal_dir),
        "output_dir"     : str(output_dir),
        "input_files"    : [str(path) for path in files],
        "input_contract" : {
            "calibration_stage"     : "after.calibration",
            "burst_region_stage"    : "after.burst_detect",
            "required_datasets"     : ["data", "freq"],
            "data_axis_order"       : ["stokes", "time", "frequency"],
            "required_stokes"       : ["I", "Q", "U"],
            "required_attribute"    : "bursts",
            "required_burst_fields" : ["time_start", "time_end", "freq_start", "freq_end"],
        },
        "selected_components"         : [row["component_id"] for row in selection_rows],
        "time_sample_selection_table" : str(output_dir / "time_sample_selection.csv"),
        "leave_one_burst_out_table"   : str(output_dir / "leave_one_burst_out.csv"),
        "run_summary"                 : str(output_dir / "run_summary.json"),
        "pixel_mask"                  : "not read or applied",
        "channel_mask_policy"         : (
            "stored calibration + stored detection" if args.stored_masks_only
            else "stored calibration + stored detection + recalculated all-Stokes + robust local channel mask"
        ),
        "time_gate_policy"            : (
            "Stokes-I only; absolute-S/N candidates ranked across all components; "
            "retain the prefix maximizing sum(I_sample_S/N^2)/sqrt(n_selected)"
        ),
        "methods"                     : {
            "time_pa_power"       : ("sum over bursts and selected time samples of |F_bt(RM)|^2 divided by per-time Q/U noise variance"),
            "linear_degree_stack" : ("fixed-weight sum of robustly standardized per-burst RM-versus-linear-degree curves"),
        },
        "curve_weighting"             : args.curve_weighting,
        "load_workers"                : args.load_workers,
        "curve_weights"               : {burst["component_id"]: float(weight) for burst, weight in zip(bursts, weights)},
        "rm_grid"                     : {
            "min": args.rm_min, "max": args.rm_max, "n": rm_grid_info["n_rm"], "step": rm_grid_info["rm_step"],
            "delta_lambda2": rm_grid_info["delta_lambda2"], "rmsf_fwhm": rm_grid_info["rmsf_fwhm"],
            "oversample_target": rm_grid_info["oversample_target"], "samples_per_fwhm": rm_grid_info["samples_per_fwhm"],
        },
        "test_windows"                : [{"name": window["name"], "low": window["low"], "high": window["high"]} for window in windows],
        "null"                        : {
            "rm_n": null_grid_info["n_rm"], "rm_step": null_grid_info["rm_step"], "oversample_target": null_grid_info["oversample_target"],
            "n_null": args.n_null, "seed": args.seed, "pool_size_limit": args.null_pool_size,
        },
        "selection"                   : {
            "min_time_snr": args.min_time_snr, "min_peak_snr": args.min_peak_snr, "max_bursts": args.max_bursts,
            "freq_min": args.freq_min, "freq_max": args.freq_max, "min_channels": args.min_channels,
            "global_time_selection": global_time_info,
        },
        "warnings"                    : warnings,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # 文本摘要的内容与汇总表相同，方便在终端和日志里直接看
    summary_lines = [
        "Synchronized time-sample RM stack",
        f"run_label={args.run_label}",
        f"cal_dir={cal_dir}",
        f"components={member_string}",
        (
            f"global_time_selection={global_time_info['selected_sample_count']}/{global_time_info['candidate_sample_count']} samples; "
            f"cutoff={global_time_info['selected_snr_min']:.3f}"
        ),
        "pixel_mask=not read or applied",
        f"curve_weighting={args.curve_weighting}",
        "",
        summary_table.to_string(index=False),
    ]
    if warnings: summary_lines.extend(["", "Warnings:", *warnings])
    (output_dir / "burst_sync_rm_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(summary_table.to_string(index=False), flush=True)
    print(f"DONE output={output_dir}", flush=True)

# fmt: on
