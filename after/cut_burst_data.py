# fmt: off

# 爆发切片：从原始 FITS 观测中按到达时间切出片段并消色散，保存为 H5。
#   1. 选出指定波束的 FITS 文件，把含噪声管的第一个文件复制到输出目录，供流量定标使用。
#   2. 读取观测属性：采样间隔、单文件采样点数、通道数、起始 MJD。
#   3. 对每个到达时间切出 [B - A/2, B + A/2 + C) 的原始数据：B 是到达时间对应的采样点，A 是片段长度，C 是最大色散延迟。
#   4. 逐通道消色散后保留 A 个采样点，连同观测信息写入 H5；同名 H5 已存在时跳过。
#   5. 把输出目录中全部切片的到达时间和观测场次汇总到 obs_info.json。
# 输出：SAVE_PATH 下每个爆发一个 H5，外加定标用的 FITS 和 obs_info.json。
# 运行：python cut_burst_data.py；路径、DM、波束和片段长度在底部配置。批量处理用 batch_processing/batch_cut_burst_data.py。

import os, re, bz2, gzip, json, lzma, shutil, socket
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import h5py
from astropy.io import fits

from . import DISPERSION_CONSTANT

EXCLUDED_NAME_TAGS = ("_F_", "_N_", "_W_")                                   # 文件名含这些标记的 FITS 不是科学观测数据
COMPRESSED_OPENERS = {".xz": lzma.open, ".gz": gzip.open, ".bz2": bz2.open}  # 支持的压缩格式及打开方式


# 选出一个场次中指定波束的 FITS 文件名，按场次前缀和文件编号排序
#   data_path   : 原始 FITS 所在目录
#   beam        : 波束编号
#   raw_prefix  : 场次前缀（文件名中 _编号.fits 之前的部分）；给出时只选这个场次，并要求编号连续
#   first_index : 文件编号下界
#   last_index  : 文件编号上界，None 表示不限
#   return      : 文件名列表；同一文件同时有普通版和压缩版时取普通版
def find_file_list(data_path, beam, raw_prefix=None, first_index=1, last_index=None):

    beam_pattern = re.compile(rf"(?:^|[-_])M{beam:02d}(?=[-_.]|$)")
    selected     = {}
    for name in os.listdir(data_path):
        match = re.fullmatch(r"(.+)_(\d+)\.fits(?:\.(xz|gz|bz2))?", name)
        if match is None or not beam_pattern.search(name): continue
        if "_cal" in name.lower() or any(tag in name for tag in EXCLUDED_NAME_TAGS): continue
        if raw_prefix and match[1] != raw_prefix: continue
        index = int(match[2])
        if index < first_index or (last_index is not None and index > last_index): continue
        logical_name = name if match[3] is None else name[: -(len(match[3]) + 1)]
        if logical_name not in selected or name == logical_name: selected[logical_name] = name
    files = [selected[key] for key in sorted(selected, key=lambda name: (re.match(r"(.+)_(\d+)\.fits$", name)[1], int(re.match(r"(.+)_(\d+)\.fits$", name)[2])))]

    if raw_prefix:
        indices  = [int(re.search(r"_(\d+)\.fits", name)[1]) for name in files]
        end      = last_index if last_index is not None else max(indices, default=first_index - 1)
        expected = list(range(first_index, end + 1))
        if indices != expected: raise ValueError(f"原始场次不完整 {data_path}/{raw_prefix}：缺少编号 {sorted(set(expected) - set(indices))}")

    return files


# 把定标用的 FITS 复制到输出目录，压缩文件边读边解压；目标已存在且不覆盖时直接返回
def copy_calibration_fits(source, destination_dir, overwrite=False):

    opener      = COMPRESSED_OPENERS.get(source.suffix, open)
    destination = destination_dir / (source.stem if source.suffix in COMPRESSED_OPENERS else source.name)
    if destination.exists() and not overwrite: return destination

    temporary = destination.with_name(destination.name + ".tmp")
    with opener(source, "rb") as src, temporary.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    os.replace(temporary, destination)

    return destination


# 读取首文件的观测属性，并由文件数和首尾文件头估算曝光时长
#   data_path : 原始 FITS 所在目录
#   file_list : 同一场次、同一波束的 FITS 文件名，按时间先后排列
#   return    : 观测信息字典，后面各步都从这里取采样间隔、文件长度、频率轴和起始 MJD
def read_obs_info(data_path, file_list):

    with fits.open(os.path.join(data_path, file_list[0])) as f:
        h0, h1 = f[0].header, f[1].header
        freq   = f[1].data["DAT_FREQ"][0, :].astype(np.float64)

    # 中间文件按首文件的长度计，末文件按它自己的文件头计
    file_nsamp  = int(h1["NAXIS2"]) * int(h1["NSBLK"])
    last_header = h1 if len(file_list) == 1 else fits.getheader(os.path.join(data_path, file_list[-1]), 1)
    last_nsamp  = int(last_header["NAXIS2"]) * int(last_header["NSBLK"])
    duration    = ((len(file_list) - 1) * file_nsamp * float(h1["TBIN"]) + last_nsamp * float(last_header["TBIN"]))

    return {
        "time_reso"           : h1["TBIN"],                                                        # 采样间隔，s
        "file_nsamp"          : file_nsamp,                                                        # 单个文件的采样点数，按首文件
        "npol"                : h1["NPOL"],
        "nchan"               : h1["NCHAN"],
        "freq"                : freq,                                                              # (nchan,) 的频率轴，MHz
        "start_mjd"           : h0["STT_IMJD"] + (h0["STT_SMJD"] + h0["STT_OFFS"]) / 86400.0,      # 观测起始 MJD
        "obs_duration_sec"    : duration,
        "obs_duration_method" : "file_count_first_header_last_file_corrected",
        "raw_file_count"      : len(file_list),
        "last_file_nsamp"     : last_nsamp,
        "raw_first_file"      : file_list[0],
        "raw_last_file"       : file_list[-1],
        "raw_data_path"       : os.path.abspath(data_path),
        "raw_data_host"       : socket.gethostname(),
    }


# 计算每个频率通道相对最高频率的色散延迟，返回 shifts ((nchan,) 的采样点数) 和其中的最大值
def calc_dispersion_shift(dm, freq, time_reso):

    shifts = np.int64(DISPERSION_CONSTANT * dm * (freq**-2 - freq.max() ** -2) / time_reso)

    return shifts, int(shifts.max())


# 从多个 FITS 文件中取出连续的一段采样点
#   info         : read_obs_info 的结果
#   start_sample : 起点在整场观测中的采样号，可以小于 0 或超出观测末尾，超出的部分补 0
#   total_length : 采样点数
#   return       : (total_length, npol, nchan) 的 uint8
def extract_segment(data_path, file_list, info, start_sample, total_length):

    file_nsamp = info["file_nsamp"]
    segment    = np.zeros((total_length, info["npol"], info["nchan"]), dtype=np.uint8)
    read_start = max(start_sample, 0)
    read_end   = min(start_sample + total_length, file_nsamp * len(file_list))
    if read_end <= read_start: return segment

    cursor = read_start - start_sample
    for fi in range(read_start // file_nsamp, (read_end - 1) // file_nsamp + 1):
        fpath = os.path.join(data_path, file_list[fi])
        try:
            import fitsio
            fdata_raw, h = fitsio.read(fpath, header=True)
        except Exception:  # fitsio 读得更快；没装或读不了这个文件时用 astropy
            with fits.open(fpath) as f:
                h, fdata_raw = f[1].header, f[1].data
        fdata = fdata_raw["DATA"].reshape(h["NAXIS2"] * h["NSBLK"], h["NPOL"], h["NCHAN"])

        # 末文件可能比首文件短：时间轴仍按首文件的长度推进，文件里没有的采样点保持补 0
        local_start   = max(read_start - fi * file_nsamp, 0)
        local_end     = min(read_end - fi * file_nsamp, file_nsamp)
        n_copy        = local_end - local_start                # 这个文件应提供的采样点数
        available_end = min(local_end, fdata.shape[0])
        available     = max(available_end - local_start, 0)    # 这个文件实际能提供的采样点数
        if available: segment[cursor : cursor + available] = fdata[local_start:available_end]
        if available < n_copy: print(f"  [警告] {file_list[fi]} 截短: 请求 {n_copy} 个采样, 实际 {available}; 末尾补零 {n_copy - available} 个采样")
        cursor += n_copy

    return segment


# 按每个通道的延迟做非相干消色散，返回 (segment_length, npol, nchan)；segment 的长度是 segment_length 加最大延迟
def dedisperse(segment, shifts, segment_length):

    out = np.zeros((segment_length, segment.shape[1], segment.shape[2]), dtype=segment.dtype)
    for i in range(segment.shape[2]):
        out[:, :, i] = segment[shifts[i] : shifts[i] + segment_length, :, i]

    return out


# 切一个爆发并消色散，保存为 H5；同名文件已存在时跳过
#   data_path        : 原始 FITS 所在目录
#   save_path        : 输出目录
#   file_list        : 该场次、该波束的 FITS 文件名
#   info             : read_obs_info 的结果
#   dm               : 消色散用的 DM，pc cm^-3
#   toa_sec          : 到达时间，相对场次起点的秒数
#   shifts           : 各通道的色散延迟采样点数
#   max_shift        : shifts 的最大值
#   segment_length   : 切片的采样点数
#   frb_name         : 输出文件名里的源名
#   date             : 输出文件名里的日期
#   beam             : 波束编号
#   start_sample     : 切片起点的采样号；None 时让到达时间落在切片中心
#   output_start_mjd : 合并场次时统一的输出时间原点；None 时用本场次的起始 MJD
def cut_one_burst(data_path, save_path, file_list, info, dm, toa_sec, shifts, max_shift, segment_length, frb_name, date, beam, start_sample=None, output_start_mjd=None):

    # 切片位置：B 是到达时间对应的采样点，切 [start_sample, start_sample + segment_length + max_shift)
    time_reso = info["time_reso"]
    B         = int(toa_sec / time_reso)
    if start_sample is None:
        start_sample = B - segment_length // 2
    else:
        start_sample = int(start_sample)
        B            = start_sample + segment_length // 2
        if not start_sample <= toa_sec / time_reso < start_sample + segment_length: raise ValueError("到达时间必须落在显式给定的采样窗口内")
    if B < 0 or B >= info["file_nsamp"] * len(file_list):
        print(f"  [跳过] TOA={toa_sec:.6f}s (采样点 {B}) 超出观测范围")
        return

    # 输出时间原点：文件名和 start_sample 相对它计数，file_mjd 始终是物理采样时间
    observation_start   = info["start_mjd"] if output_start_mjd is None else float(output_start_mjd)
    origin_offset       = round((info["start_mjd"] - observation_start) * 86400 / time_reso)
    output_start_sample = start_sample + origin_offset

    # 文件名：源名-日期-波束-所在 FITS 的编号-起点采样号；起点为负时写成 n 加九位绝对值
    start_token = f"n{abs(output_start_sample):09d}" if output_start_sample < 0 else f"{output_start_sample:09d}"
    h5_name     = f"{frb_name}-{date}-M{beam:02d}-{B // info['file_nsamp'] + 1:04d}-{start_token}.h5"
    h5_path     = os.path.join(save_path, h5_name)
    if os.path.exists(h5_path):
        print(f"  [跳过] {h5_path} 已存在")
        return

    segment          = extract_segment(data_path, file_list, info, start_sample, segment_length + max_shift)
    data_dedispersed = dedisperse(segment, shifts, segment_length)

    # 先写临时文件再改名，中断时不会留下看起来完整的 H5
    os.makedirs(save_path, exist_ok=True)
    with h5py.File(h5_path + ".tmp", "w") as f:
        f.create_dataset("data", data=data_dedispersed, compression="gzip", compression_opts=4)
        f.create_dataset("freq", data=info["freq"])
        f.attrs["start_sample"]   = output_start_sample
        f.attrs["file_mjd"]       = info["start_mjd"] + start_sample * time_reso / 86400.0  # 本文件第 0 个采样的 MJD
        f.attrs["toa_sec"]        = toa_sec + origin_offset * time_reso
        f.attrs["time_reso"]      = time_reso
        f.attrs["npol"]           = info["npol"]
        f.attrs["nchan"]          = info["nchan"]
        f.attrs["segment_length"] = segment_length
        f.attrs["obs_start_mjd"]  = observation_start
        f.attrs["beam"]           = beam
        f.attrs["dm"]             = dm
    os.replace(h5_path + ".tmp", h5_path)
    print(f"  [完成] {h5_name}")


# 把一个原始场次的信息整理成 obs_info.json 里的一条场次记录
def observation_record(info, beam):

    return {
        "beam"                 : int(beam),
        "obs_start_mjd"        : float(info["start_mjd"]),
        "obs_duration_sec"     : float(info["obs_duration_sec"]),
        "obs_duration_method"  : info["obs_duration_method"],
        "raw_data_host"        : info["raw_data_host"],
        "raw_data_path"        : info["raw_data_path"],
        "raw_first_file"       : info["raw_first_file"],
        "raw_last_file"        : info["raw_last_file"],
        "raw_file_count"       : int(info["raw_file_count"]),
        "raw_time_reso"        : float(info["time_reso"]),
        "raw_first_file_nsamp" : int(info["file_nsamp"]),
        "raw_last_file_nsamp"  : int(info["last_file_nsamp"]),
    }


# 由场次记录和输出目录中现有的切片 H5 重新生成 obs_info.json，返回它的路径
#   output_dir       : 切片所在的日期目录
#   observations     : observation_record 的结果列表，重复的场次只记一次
#   source_name      : 源名
#   observation_date : 观测日期
def write_obs_info_json(output_dir, observations, source_name, observation_date):

    scans = []
    for record in observations:
        if record not in scans: scans.append(record)
    scans.sort(key=lambda record: (record["obs_start_mjd"], record["beam"], record["raw_data_path"], record["raw_first_file"]))

    # 每个切片的到达时间改为相对最早场次起点的秒数
    records = []
    for path in sorted(path for path in Path(output_dir).glob("*.h5") if not path.name.endswith("_cal.h5")):
        with h5py.File(path, "r") as f:
            records.append((path.name, float(f.attrs["obs_start_mjd"]), float(f.attrs["toa_sec"])))
    if not records: raise ValueError(f"{output_dir} 下没有切片 H5，无法汇总 obs_info.json")
    origin = min(start for _, start, _ in records)

    # 总曝光是各场次时间区间的并集，同时观测的多个波束只计一次
    scan_origin = min(record["obs_start_mjd"] for record in scans)
    intervals   = sorted(((record["obs_start_mjd"] - scan_origin) * 86400, (record["obs_start_mjd"] - scan_origin) * 86400 + record["obs_duration_sec"]) for record in scans)
    total       = 0.0
    start, end  = intervals[0]
    for next_start, next_end in intervals[1:]:
        if next_start > end:
            total     += end - start
            start, end = next_start, next_end
        else:
            end = max(end, next_end)

    result = {
        "source_name"      : source_name,
        "observation_date" : observation_date,
        "obs_start_mjd"    : origin,
        "obs_duration_sec" : total + end - start,
        "observations"     : scans,
        "bursts"           : [{"file": name, "toa_sec": toa + (start_mjd - origin) * 86400} for name, start_mjd, toa in records],
    }
    path = Path(output_dir) / "obs_info.json"
    path.with_name(path.name + ".tmp").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(path.with_name(path.name + ".tmp"), path)

    return path


if __name__ == "__main__":

    # 1. 配置
    SEGMENT_LENGTH = 4096                                           # 切出片段的采样点数
    DM             = 411.2                                          # 色散量，pc cm^-3
    BEAM           = 1                                              # 波束编号
    NUM_WORKERS    = 16                                             # 并行进程数
    FRB_NAME       = "FRB20201124A"                                 # 源名，用于输出文件名
    DATE           = "20210526"                                     # 观测日期，用于输出文件名
    DATA_PATH      = "/path/to/raw_fast/source/date/"               # 原始 FITS 所在目录
    SAVE_PATH      = "/path/to/after_data/FRB20201124A/20210526/"   # 输出目录
    TOA_FILE       = "toa_list_fast.txt"                            # 到达时间列表，每行一个相对观测起点的秒数

    # 2. 选出该波束的 FITS，把第一个文件复制到输出目录供定标使用
    file_list = find_file_list(DATA_PATH, BEAM)
    if not file_list: raise SystemExit(f"{DATA_PATH} 下没有 M{BEAM:02d} 的 FITS 文件")
    print(f"找到 {len(file_list)} 个 fits 文件")
    os.makedirs(SAVE_PATH, exist_ok=True)
    copy_calibration_fits(Path(DATA_PATH) / file_list[0], Path(SAVE_PATH))

    # 3. 读取观测信息和到达时间，计算各通道的色散延迟
    info              = read_obs_info(DATA_PATH, file_list)
    toa_list          = np.loadtxt(TOA_FILE).reshape(-1)
    shifts, max_shift = calc_dispersion_shift(DM, info["freq"], info["time_reso"])
    print(f"时间分辨率: {info['time_reso'] * 1e6:.3f} μs")
    print(f"文件采样点数: {info['file_nsamp']}")
    print(f"偏振数: {info['npol']}，频率通道数: {info['nchan']}")
    print(f"观测起始 MJD: {info['start_mjd']:.10f}")
    print(f"待切信号数: {len(toa_list)}")
    print(f"DM={DM}，最大色散延迟: {max_shift} 采样点 ({max_shift * info['time_reso']:.6f} s)")

    # 4. 并行切数据
    args_list = [(DATA_PATH, SAVE_PATH, file_list, info, DM, toa, shifts, max_shift, SEGMENT_LENGTH, FRB_NAME, DATE, BEAM) for toa in toa_list]
    if NUM_WORKERS > 1 and len(args_list) > 1:
        with Pool(NUM_WORKERS) as pool:
            pool.starmap(cut_one_burst, args_list)
    else:
        for args in args_list: cut_one_burst(*args)

    # 5. 汇总 obs_info.json
    write_obs_info_json(SAVE_PATH, [observation_record(info, BEAM)], FRB_NAME, DATE)
    print("全部完成")

# fmt: on
