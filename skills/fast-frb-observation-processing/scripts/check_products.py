# fmt: off

# 核对 AFTER 一个阶段的产物：文件是否齐全、数据集和属性是否符合约定、各文件之间是否对得上。
#   cut      : 切片日期目录。逐个切片 H5 查数据形状、属性和文件名，再查 obs_info.json 和定标 FITS。
#   cal      : 定标目录（递归）。逐个 *_cal.h5 查数据集形状、属性和快视图；给了 --cut-dir 时查每个切片都有定标产物。
#   det      : 定标目录（递归）。逐个 *_cal.h5 查标注的字段和边界、检测阶段的 RFI 产物；给了 --det-dir 时查 detections.json 和诊断图。
#   analysis : 分析输出目录。查清单的状态、结果表的行数和各状态的计数；给了 --cal-dir 时查分析之后文件和标注有没有变。
# 只读，不改任何文件。请求的参数是否正确要由人对照：cut、cal 和 analysis 会打印实际记录的设置，det 打印每个文件的标注个数。
# 输出：屏幕上先是汇总，再是每个问题一行；有问题时退出码为 1。
# 运行：python check_products.py cut 切片日期目录
#       python check_products.py cal 定标目录 [--cut-dir 切片目录]
#       python check_products.py det 定标目录 [--det-dir 检测输出目录]
#       python check_products.py analysis 分析输出目录 [--cal-dir 定标目录]

import re, csv, sys, json, argparse
from pathlib import Path

import numpy as np
import h5py

CUT_ATTRS       = (  # 切片 H5 的属性
    "start_sample", "file_mjd", "toa_sec", "time_reso",
    "npol", "nchan", "segment_length", "obs_start_mjd", "beam", "dm",
)
CAL_ATTRS       = (  # 定标 H5 的属性
    "file_mjd", "obs_start_mjd", "start_sample", "toa_sec", "time_reso_raw", "time_reso", "down_time", "down_freq", "plot_down_time", "plot_down_freq",
    "nchan_raw", "nsamp_raw", "nchan", "nsamp", "dm", "beam", "npol", "ra", "dec", "rfi_fraction", "rfi_fft", "cal_fits", "cal_npz", "noise_period_s",
)
CAL_RECORD_ATTRS = ("rfi_fft", "cal_fits", "cal_npz", "noise_period_s")             # 较早版本的定标不写这四项记录；后续各阶段不读它们，缺了只作说明
CAL_DATASETS     = ("data", "freq", "rfi_mask", "rfi_channel", "gain", "gain_err")  # 定标 H5 的数据集
CUT_SETTINGS     = ("npol", "nchan", "segment_length", "time_reso", "dm", "beam")   # 切片阶段打印出来供人对照的属性
CAL_SETTINGS     = (                                                                # 定标阶段打印出来供人对照的属性
    "npol", "dm", "beam", "ra", "dec",
    "down_time", "down_freq", "time_reso", "nsamp",
    "noise_period_s", "rfi_fft", "cal_fits", "cal_npz",
)
CROP_SETTINGS    = ("time_crop_samples", "target_time_reso", "output_time_samples")  # 做过裁剪的定标 H5 才有的属性，有就一并打印
REGION_KEYS      = ("time_start", "time_end", "freq_start", "freq_end")              # 一个标注区域必须有的字段
OBS_INFO_FIELDS  = ("source_name", "observation_date", "obs_start_mjd", "obs_duration_sec", "observations", "bursts")  # obs_info.json 的顶层字段
STATUS_COLUMNS   = ("properties_status", "dm_status", "rm_status")                   # 结果表里清单会计数的状态列


# 把 H5 的 attrs["bursts"] 解码成区域列表
def decode_labels(value):

    if isinstance(value, bytes): value = value.decode("utf-8")

    return json.loads(value)


# 把一组文件的若干属性整理成 "属性名: 出现过的取值" 的文字行，供人与请求的设置对照；某个文件没有这个属性时记作 "无"
def settings_lines(values, names):

    return [f"  {name}: {sorted(set(str(row.get(name, '无')) for row in values))}" for name in names]


# 核对一个切片日期目录，返回 (问题列表, 汇总行列表)
def check_cut(directory):

    files = sorted(path for path in directory.glob("*.h5") if not path.name.endswith("_cal.h5"))
    if not files: return [f"{directory} 下没有切片 H5"], []

    # 1. 逐个切片：数据集、属性、数据形状、频率轴、文件名
    problems, recorded = [], []
    for path in files:
        with h5py.File(path, "r") as f:
            missing = [name for name in ("data", "freq") if name not in f] + [name for name in CUT_ATTRS if name not in f.attrs]
            if missing:
                problems.append(f"{path.name}: 缺少 {', '.join(missing)}")
                continue
            attrs = dict(f.attrs)
            shape = f["data"].shape
            freq  = f["freq"][...]
        recorded.append(attrs)
        expected = (int(attrs["segment_length"]), int(attrs["npol"]), int(attrs["nchan"]))
        if shape != expected: problems.append(f"{path.name}: data 的形状是 {shape}，按属性应为 {expected}")
        if freq.shape != (expected[2],) or not np.all(np.isfinite(freq) & (freq > 0)): problems.append(f"{path.name}: freq 的长度不是 nchan，或者含非正、非有限值")
        start = int(attrs["start_sample"])
        token = f"n{abs(start):09d}" if start < 0 else f"{start:09d}"
        if not path.stem.endswith(f"-{token}") or f"-M{int(attrs['beam']):02d}-" not in path.name:
            problems.append(f"{path.name}: 文件名与 start_sample={start}、beam={int(attrs['beam'])} 对不上")

    # 2. obs_info.json：顶层字段、场次记录、与目录里的切片一一对应
    info_path = directory / "obs_info.json"
    if not info_path.is_file():
        problems.append("缺少 obs_info.json")
    else:
        info    = json.loads(info_path.read_text(encoding="utf-8"))
        missing = [name for name in OBS_INFO_FIELDS if name not in info]
        if missing: problems.append(f"obs_info.json: 缺少 {', '.join(missing)}")
        if not info.get("observations"): problems.append("obs_info.json: observations 为空")
        listed = sorted(burst["file"] for burst in info.get("bursts", []))
        if listed != [path.name for path in files]: problems.append(f"obs_info.json: bursts 列了 {len(listed)} 个文件，目录里有 {len(files)} 个切片，两者不一致")

    # 3. 每个波束的定标 FITS
    for beam in sorted({int(attrs["beam"]) for attrs in recorded}):
        if not any(re.search(rf"(?:^|[-_])M{beam:02d}(?=[-_.])", path.name) for path in directory.glob("*_0001.fits")):
            problems.append(f"没有 M{beam:02d} 的定标 FITS（*_0001.fits）")

    return problems, [f"{len(files)} 个切片；记录的设置："] + settings_lines(recorded, CUT_SETTINGS)


# 核对一个定标目录，返回 (问题列表, 汇总行列表)
#   directory : 定标目录，递归查找 *_cal.h5
#   cut_dir   : 对应的切片目录；给出时核对两边的文件一一对应
def check_cal(directory, cut_dir):

    files = sorted(directory.rglob("*_cal.h5"))
    if not files: return [f"{directory} 下没有 *_cal.h5"], []

    # 1. 逐个定标 H5：数据集、属性、各数据集的形状、分辨率、快视图。只缺 CAL_RECORD_ATTRS 的是旧版产物，照常核对其余各项
    problems, recorded = [], []
    legacy             = 0  # 旧版产物的个数
    for path in files:
        name = path.relative_to(directory).as_posix()
        with h5py.File(path, "r") as f:
            missing = [key for key in CAL_DATASETS if key not in f] + [key for key in CAL_ATTRS if key not in f.attrs]
            if any(key not in CAL_RECORD_ATTRS for key in missing):
                problems.append(f"{name}: 缺少 {', '.join(missing)}")
                continue
            attrs  = dict(f.attrs)
            shapes = {key: f[key].shape for key in CAL_DATASETS}
        recorded.append(attrs)
        legacy      += bool(missing)
        nsamp, nchan = int(attrs["nsamp"]), int(attrs["nchan"])
        expected     = {
            "data": (4, nsamp, nchan), "freq": (nchan,),
            "rfi_mask": (nsamp, nchan), "rfi_channel": (nchan,),
            "gain": (nchan,), "gain_err": (nchan,),
        }
        if shapes != expected: problems.append(f"{name}: 数据集的形状是 {shapes}，按 nsamp={nsamp}、nchan={nchan} 应为 {expected}")
        if int(attrs["npol"]) not in (2, 4): problems.append(f"{name}: npol={attrs['npol']}，应为 2 或 4")
        if not np.isclose(attrs["time_reso"], attrs["time_reso_raw"] * attrs["down_time"], rtol=1e-9, atol=0):
            problems.append(f"{name}: time_reso 不等于 time_reso_raw × down_time")
        if not path.with_name(path.name[: -len("_cal.h5")] + ".jpg").is_file(): problems.append(f"{name}: 缺少快视图 JPG")

    # 2. 与切片目录对照
    if cut_dir is not None:
        cuts = {path.relative_to(cut_dir).as_posix()[: -len(".h5")] for path in cut_dir.rglob("*.h5") if not path.name.endswith("_cal.h5")}
        cals = {path.relative_to(directory).as_posix()[: -len("_cal.h5")] for path in files}
        if cuts - cals: problems.append(f"这些切片没有定标产物: {sorted(cuts - cals)}")
        if cals - cuts: problems.append(f"这些定标产物没有对应的切片: {sorted(cals - cuts)}")

    crop  = tuple(name for name in CROP_SETTINGS if any(name in attrs for attrs in recorded))
    notes = [f"  其中 {legacy} 个是旧版定标产物，没有记录 {'、'.join(CAL_RECORD_ATTRS)}；后续各阶段不读这几项，可以继续处理"] if legacy else []

    return problems, [f"{len(files)} 个定标文件；记录的设置："] + settings_lines(recorded, CAL_SETTINGS + crop) + notes


# 核对检测阶段的产物，返回 (问题列表, 汇总行列表)
#   cal_dir : 定标目录，递归查找 *_cal.h5
#   det_dir : 检测输出目录；给出时核对 detections.json 和诊断图
def check_det(cal_dir, det_dir):

    files = sorted(cal_dir.rglob("*_cal.h5"))
    if not files: return [f"{cal_dir} 下没有 *_cal.h5"], []

    # 1. 逐个定标 H5：标注的字段和边界，检测阶段的 RFI 产物；顺带记下 npol 和 dm，从分析阶段起步时不用再扫一遍 H5
    problems = []
    counts   = {}  # 相对路径 -> 标注的区域个数；没有标注的文件不在里面
    meta     = []
    for path in files:
        key = path.relative_to(cal_dir).as_posix()
        with h5py.File(path, "r") as f:
            nsamp, nchan = f["data"].shape[1:]
            meta.append({name: f.attrs[name] for name in ("npol", "dm") if name in f.attrs})
            if "bursts" not in f.attrs:
                problems.append(f"{key}: 没有 attrs['bursts']")
                continue
            regions = decode_labels(f.attrs["bursts"])
            shapes  = {name: f[name].shape if name in f else None for name in ("burst_rfi_mask", "burst_rfi_channel")}
            method  = "burst_rfi_method" in f.attrs
        counts[key] = len(regions)
        for index, region in enumerate(regions):
            if any(name not in region for name in REGION_KEYS): problems.append(f"{key} 区域 {index}: 缺少 {[name for name in REGION_KEYS if name not in region]}")
            elif not (0 <= region["time_start"] < region["time_end"] <= nsamp and 0 <= region["freq_start"] < region["freq_end"] <= nchan):
                problems.append(f"{key} 区域 {index}: 边界 {[region[name] for name in REGION_KEYS]} 超出数据范围 ({nsamp}, {nchan}) 或起止颠倒")
        if shapes != {"burst_rfi_mask": (nsamp, nchan), "burst_rfi_channel": (nchan,)} or not method:
            problems.append(f"{key}: 检测阶段的 RFI 产物（burst_rfi_mask、burst_rfi_channel、burst_rfi_method）缺失或形状不对")

    # 2. 与 detections.json 和诊断图对照
    if det_dir is not None:
        det_path = det_dir / "detections.json"
        if not det_path.is_file():
            problems.append(f"{det_dir} 下没有 detections.json")
        else:
            records = json.loads(det_path.read_text(encoding="utf-8"))
            keys    = {path.relative_to(cal_dir).as_posix() for path in files}
            if keys - set(records): problems.append(f"这些文件不在 detections.json 里，还没有检测: {sorted(keys - set(records))}")
            if set(records) - keys: problems.append(f"detections.json 里这些键没有对应的文件: {sorted(set(records) - keys)}")
            for key in sorted(keys & set(records)):
                if key in counts and len(records[key]["bursts"]) != counts[key]:
                    problems.append(f"{key}: detections.json 记了 {len(records[key]['bursts'])} 个区域，H5 里是 {counts[key]} 个")
                if not (det_dir / "plots" / (Path(key).name[: -len(".h5")] + "_det.png")).is_file(): problems.append(f"{key}: 缺少诊断图")

    return problems, (
        [f"{len(files)} 个定标文件；有标注 {len(counts)} 个，其中空标注 {sum(n == 0 for n in counts.values())} 个；共 {sum(counts.values())} 个区域"]
        + settings_lines(meta, ("npol", "dm"))
        + [f"  {key}: {count} 个区域" for key, count in sorted(counts.items())]
    )


# 核对分析阶段的产物，返回 (问题列表, 汇总行列表)
#   directory : 分析输出目录
#   cal_dir   : 定标目录；给出时核对分析之后文件和标注有没有变
def check_analysis(directory, cal_dir):

    manifest_path = directory / "analysis_manifest.json"
    if not manifest_path.is_file(): return [f"{directory} 下没有 analysis_manifest.json"], []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    status   = manifest.get("status")
    if status not in ("completed", "no_bursts"): return [f"分析没有完成: status={status} {manifest.get('error', '')}"], []

    # 1. 结果表与清单：行数、文件数、各状态的计数、逐文件的诊断图
    problems = []
    with open(directory / "burst_results.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != manifest["row_count"]: problems.append(f"结果表有 {len(rows)} 行，清单记的是 {manifest['row_count']} 行")
    if len(manifest["files"]) != manifest["file_count"]: problems.append(f"清单列了 {len(manifest['files'])} 个文件，file_count 是 {manifest['file_count']}")
    if sum(entry["analysis_rows"] for entry in manifest["files"]) != len(rows): problems.append("清单里各文件的 analysis_rows 之和与结果表的行数不一致")
    if (status == "no_bursts") != (len(rows) == 0): problems.append(f"状态是 {status}，结果表却有 {len(rows)} 行")
    for column in STATUS_COLUMNS:
        counted = {}
        for row in rows: counted[row[column]] = counted.get(row[column], 0) + 1
        if counted != manifest[f"{column}_counts"]: problems.append(f"{column} 的计数是 {counted}，清单记的是 {manifest[f'{column}_counts']}")
    for entry in manifest["files"]:
        stem = re.split(r"[\\/]", entry["path"])[-1][: -len(".h5")]
        if entry["analysis_rows"] and not (directory / stem / "dynamic_spectrum.png").is_file(): problems.append(f"{stem}: 缺少诊断图目录或 dynamic_spectrum.png")

    # 2. 与现在的定标目录对照：文件有没有增减，标注有没有在分析之后改过
    if cal_dir is not None:
        current = {path.name: path for path in cal_dir.rglob("*_cal.h5")}
        listed  = {re.split(r"[\\/]", entry["path"])[-1]: entry for entry in manifest["files"]}
        if set(current) != set(listed): problems.append(f"定标目录现在的文件与分析时不同: 多出 {sorted(set(current) - set(listed))}，少了 {sorted(set(listed) - set(current))}")
        for name in sorted(set(current) & set(listed)):
            with h5py.File(current[name], "r") as f:
                count = len(decode_labels(f.attrs["bursts"])) if "bursts" in f.attrs else None
            now = "没有标注" if count is None else f"有 {count} 个"
            if count != listed[name]["accepted_regions"]: problems.append(f"{name}: 分析时有 {listed[name]['accepted_regions']} 个区域，现在的 H5 里{now}")

    # 3. 提示 dm_err 超过搜索半宽的 ok 行（窄带爆发常见，不判失败，但汇报时需要说明）
    dm_range = float(manifest["parameters"].get("dm_range", 0) or 0)
    notes    = []
    if dm_range > 0:
        for row in rows:
            if row.get("dm_status") == "ok" and row.get("dm_err") not in ("", None) and float(row["dm_err"]) > dm_range:
                notes.append(
                    f"  [提示] {row['file_name']} burst {row['burst_idx']}: dm_err={float(row['dm_err']):.2f} "
                    f"超过 dm_range={dm_range:g}，建议复核 burst{row['burst_idx']}_dm.png"
                )

    return problems, (
        [f"清单状态 {status}；{manifest['file_count']} 个文件，{manifest['accepted_regions']} 个区域，结果表 {len(rows)} 行"]
        + [f"  {column}: {manifest[f'{column}_counts']}" for column in STATUS_COLUMNS]
        + [f"  记录的参数: {json.dumps(manifest['parameters'], ensure_ascii=False)}"]
        + notes
    )


if __name__ == "__main__":

    # 1. 命令行参数
    parser = argparse.ArgumentParser(description="核对 AFTER 一个阶段的产物，只读")
    parser.add_argument("stage", choices=("cut", "cal", "det", "analysis"), help="要核对的阶段")
    parser.add_argument("directory", type=Path, help="cut：切片日期目录；cal、det：定标目录；analysis：分析输出目录")
    parser.add_argument("--cut-dir", type=Path, default=None, help="cal 阶段：对应的切片目录，给出后核对每个切片都有定标产物")
    parser.add_argument("--det-dir", type=Path, default=None, help="det 阶段：检测输出目录，给出后核对 detections.json 和诊断图")
    parser.add_argument("--cal-dir", type=Path, default=None, help="analysis 阶段：定标目录，给出后核对分析之后文件和标注有没有变")
    args = parser.parse_args()

    # 2. 按阶段核对
    if args.stage == "cut": problems, summary = check_cut(args.directory)
    if args.stage == "cal": problems, summary = check_cal(args.directory, args.cut_dir)
    if args.stage == "det": problems, summary = check_det(args.directory, args.det_dir)
    if args.stage == "analysis": problems, summary = check_analysis(args.directory, args.cal_dir)

    # 3. 输出汇总和问题；有问题时退出码为 1
    for line in summary: print(line)
    for line in problems: print("[问题]", line)
    print(f"{args.stage}: 没有发现问题" if not problems else f"{args.stage}: {len(problems)} 个问题")
    sys.exit(1 if problems else 0)

# fmt: on
