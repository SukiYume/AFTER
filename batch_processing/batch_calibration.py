# fmt: off

# 批量定标：对 <root-dir>/<源名>/<日期>/ 下的切片 H5 做流量与偏振定标。
#   1. 读源表：每行是 源名 DM RA DEC，后面可以再加 起始日期 结束日期（含边界，- 表示不限）和保存的时间分辨率 (ms)。
#   2. 逐源、逐日期、逐波束收集切片，按日期（多个时期时再按切片自己的 DM）找到源表中对应的那一行。
#   3. 每组折叠噪声管：先用本日期目录的 _0001.fits，折叠或诊断不通过时依次改用同日其他分段的同波束文件。
#   4. 每组逐个切片调用 after.calibration.process_one_burst。
# 源表里的 DM 只用来区分同一天的不同时期，定标读的是各切片 H5 自己的 DM。
# 输出：<cal-root>/<源名>/<日期>/ 下的 _cal.h5、快视图 .jpg 和噪声管诊断图；_cal.h5 已存在时跳过，--overwrite 重新定标。
# 运行：python batch_processing/batch_calibration.py --root-dir 切片根目录 --cal-root 输出根目录 --dm-file 源表

import os, re, sys, math, argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from multiprocessing import Pool

import h5py
from astropy.io import fits

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))  # 直接运行本脚本时，把仓库根目录加入模块搜索路径
from after import DEFAULT_CAL_NPZ
from after.calibration import find_cal_fits, load_t_cal, process_one_burst
from after.calibration_noise import DEFAULT_NOISE_PERIOD_S, fold_noise_cal

EARLIEST_DATE = "00000000"  # 源表里起始日期不限时用来比较的下界
LATEST_DATE   = "99999999"  # 源表里结束日期不限时用来比较的上界
DM_TOLERANCE  = 1e-6        # 两个 DM 相差不超过这个值视为同一个 DM，pc cm^-3


# 读源表，返回每行一个字典：name、dm、ra、dec，以及可选的 date_start、date_end、target_time_reso (s)
def parse_dm_file(path):

    sources = []
    with open(path, encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"): continue
            parts = line.split()
            if len(parts) not in (4, 6, 7): raise ValueError(f"{path}:{line_no} 列数需要是 4、6 或 7: {line}")

            # 冒号写法的坐标换成 Astropy 的 h/m/s、d/m/s 写法
            source = {
                "name" : parts[0],
                "dm"   : float(parts[1]),
                "ra"   : parts[2] if ":" not in parts[2] or "h" in parts[2] else "{}h{}m{}s".format(*parts[2].split(":", 2)),
                "dec"  : parts[3] if ":" not in parts[3] or "d" in parts[3] else "{}d{}m{}s".format(*parts[3].split(":", 2)),
            }
            if not math.isfinite(source["dm"]) or source["dm"] < 0: raise ValueError(f"{path}:{line_no} DM 需要是非负的有限数")

            # 日期按字符串比较，位数不对会悄悄选错时期，所以要求恰好八位并且是真实日期
            if len(parts) >= 6:
                for key, value in zip(("date_start", "date_end"), parts[4:6]):
                    if value == "-":
                        source[key] = None
                        continue
                    if not re.fullmatch(r"\d{8}", value): raise ValueError(f"{path}:{line_no} {key} 需要是 YYYYMMDD: {value}")
                    datetime.strptime(value, "%Y%m%d")
                    source[key] = value
                if (source["date_start"] or EARLIEST_DATE) > (source["date_end"] or LATEST_DATE): raise ValueError(f"{path}:{line_no} 起始日期晚于结束日期")
            if len(parts) == 7:
                source["target_time_reso"] = float(parts[6]) * 1e-3
                if not math.isfinite(source["target_time_reso"]) or source["target_time_reso"] <= 0: raise ValueError(f"{path}:{line_no} 保存的时间分辨率需要是正的有限数")
            sources.append(source)

    # 同一个源、同一个 DM 的日期范围不能重叠，否则无法确定一个切片对应哪一行
    by_name = defaultdict(list)
    for source in sources: by_name[source["name"]].append(source)
    for name, records in by_name.items():
        for index, left in enumerate(records):
            for right in records[index + 1:]:
                same_dm = math.isclose(left["dm"], right["dm"], rel_tol=0, abs_tol=DM_TOLERANCE)
                overlap = (
                    (left.get("date_start") or EARLIEST_DATE) <= (right.get("date_end") or LATEST_DATE)
                    and (right.get("date_start") or EARLIEST_DATE) <= (left.get("date_end") or LATEST_DATE)
                )
                if same_dm and overlap: raise ValueError(f"源表中 {name} DM={left['dm']:g} 的日期范围重叠")

    return sources


# 收集定标分组，每组是一个源、一个日期目录、一个波束、源表中的一行
#   sources : parse_dm_file 的结果
#   args    : 命令行参数
#   return  : 分组字典的列表，process_group 按它定标
def collect_calibration_groups(sources, args):

    by_name = defaultdict(list)
    for source in sources: by_name[source["name"]].append(source)
    target_time_reso = None if args.target_time_reso_ms is None else args.target_time_reso_ms * 1e-3
    groups           = []
    for name, records in by_name.items():
        if args.only and name not in args.only: continue
        frb_dir = os.path.join(args.root_dir, name)
        if not os.path.isdir(frb_dir):
            print(f"  [跳过] {name} 的目录不存在: {frb_dir}")
            continue
        dates = sorted(
            d for d in os.listdir(frb_dir)
            if re.fullmatch(r"\d{8}(?:_\d+)?", d) and os.path.isdir(os.path.join(frb_dir, d))
        )  # 同一天拆成多段时目录名是 YYYYMMDD_1、YYYYMMDD_2
        print(f"  {name}: {len(dates)} 个日期目录")

        for date in dates:
            date_dir   = os.path.join(frb_dir, date)
            burst_list = sorted(os.path.join(date_dir, f) for f in os.listdir(date_dir) if f.endswith(".h5") and not f.endswith("_cal.h5"))

            # 每个切片按日期找源表行；同一天有多个时期时，再用切片自己的 DM 区分
            active      = [record for record in records if (record.get("date_start") or EARLIEST_DATE) <= date[:8] <= (record.get("date_end") or LATEST_DATE)]
            beam_groups = defaultdict(list)  # (波束, 源表行在 records 中的序号) -> 切片路径
            for h5_path in burst_list:
                matches = active
                if len(active) > 1:
                    with h5py.File(h5_path, "r") as h5:
                        matches = [record for record in active if math.isclose(record["dm"], float(h5.attrs["dm"]), rel_tol=0, abs_tol=DM_TOLERANCE)]
                if len(matches) != 1: raise ValueError(f"{name}/{date} 在源表中应恰好对应一行，实际 {len(matches)} 行")
                beam = re.search(r"(?:^|[-_])M(\d{2})(?=[-_.]|$)", os.path.basename(h5_path))
                if beam is None: raise ValueError(f"文件名缺少波束编号 Mxx: {h5_path}")
                beam_groups[(int(beam.group(1)), records.index(matches[0]))].append(h5_path)

            for (beam, source_index), h5_list in sorted(beam_groups.items()):
                src           = records[source_index]
                cal_fits_path = find_cal_fits(date_dir, beam)
                if cal_fits_path is None: raise FileNotFoundError(f"{name}/{date} M{beam:02d}: 没有同波束的定标 FITS，不能定标 {len(h5_list)} 个 burst")

                # 同日其他分段的同波束定标文件作为候选：后一段目录里的 _0001.fits 不一定含噪声管信号。不跨日期借用
                cal_fits_candidates = [cal_fits_path]
                for sibling_date in dates:
                    if sibling_date == date or sibling_date[:8] != date[:8]: continue
                    sibling_path = find_cal_fits(os.path.join(frb_dir, sibling_date), beam)
                    if sibling_path is not None and sibling_path not in cal_fits_candidates: cal_fits_candidates.append(sibling_path)

                groups.append({
                    "source"              : name,
                    "date"                : date,
                    "output_dir"          : os.path.join(args.cal_root, name, date),
                    "h5_list"             : h5_list,
                    "cal_fits_candidates" : cal_fits_candidates,
                    "cal_npz"             : args.cal_npz,
                    "ra"                  : src["ra"],
                    "dec"                 : src["dec"],
                    "beam"                : beam,
                    "down_time"           : args.down_time,
                    "down_freq"           : args.down_freq,
                    "rfi_fft"             : args.rfi_fft,
                    "time_crop_samples"   : args.time_crop_samples,
                    "target_time_reso"    : (
                        src.get("target_time_reso")
                        if target_time_reso is None and args.down_time is None and args.time_crop_samples is None
                        else target_time_reso
                    ),  # 命令行显式给的分辨率优先于源表
                    "output_time_samples" : args.output_time_samples,
                    "noise_period_s"      : args.noise_period_s,
                    "overwrite"           : args.overwrite,
                })

    return groups


# 定标一个分组的全部切片，返回 (源名, 日期, 波束, 切片数)
def process_group(group):

    # 依次尝试候选定标文件，折叠或诊断报 ValueError 的换下一个
    tag    = f"{group['source']}/{group['date']} M{group['beam']:02d}"
    errors = []
    for cal_fits_path in group["cal_fits_candidates"]:
        try:
            nchan     = int(fits.getheader(cal_fits_path, 1)["NCHAN"])
            noise_cal = fold_noise_cal(cal_fits_path, diagnostic_dir=group["output_dir"], noise_period_s=group["noise_period_s"])
        except ValueError as exc:
            errors.append(f"{os.path.basename(cal_fits_path)}: {exc}")
            print(f"  [noise-cal 不可用] {tag}: {errors[-1]}")
            continue
        break
    else:
        raise ValueError(f"{tag} 同日候选定标文件全部不可用: {'; '.join(errors)}")
    if cal_fits_path != group["cal_fits_candidates"][0]: print(f"  [noise-cal 同日回退] {tag}: 改用 {cal_fits_path}")

    t_cal = load_t_cal(group["cal_npz"], group["beam"], nchan)
    print(f"[{tag}] {len(group['h5_list'])} bursts")
    for h5_path in group["h5_list"]:
        process_one_burst(
            h5_path, group["output_dir"], noise_cal, t_cal, group["ra"], group["dec"], group["beam"], cal_fits_path, group["cal_npz"],
            down_time           = group["down_time"],
            down_freq           = group["down_freq"],
            rfi_fft             = group["rfi_fft"],
            time_crop_samples   = group["time_crop_samples"],
            target_time_reso    = group["target_time_reso"],
            output_time_samples = group["output_time_samples"],
            noise_period_s      = group["noise_period_s"],
            overwrite           = group["overwrite"],
        )

    return group["source"], group["date"], group["beam"], len(group["h5_list"])


if __name__ == "__main__":

    # 1. 命令行参数
    parser = argparse.ArgumentParser(description="批量定标切片 H5")
    parser.add_argument("--root-dir", default=str(PROJECT_DIR / "H5_Cut"), help="切片根目录，下面是 <源名>/<日期>/")
    parser.add_argument("--cal-root", default=str(PROJECT_DIR / "H5_Cal"), help="定标输出根目录")
    parser.add_argument("--dm-file", required=True, help="源表：源名 DM RA DEC [起始日期 结束日期 [时间分辨率 ms]]")
    parser.add_argument("--cal-npz", default=str(DEFAULT_CAL_NPZ), help="噪声管温度表")
    parser.add_argument("--down-time", type=int, default=None, help="保存的时间下采样倍率；默认取画图倍率")
    parser.add_argument("--down-freq", type=int, default=None, help="保存的频率下采样倍率；默认取画图倍率")
    parser.add_argument("--time-crop-samples", type=int, default=None, help="下采样之前从时间轴中心裁出的原始采样点数；给出后时间下采样默认为 1，快视图用保存分辨率")
    parser.add_argument("--target-time-reso-ms", type=float, default=None, help="保存数据的目标时间分辨率 (ms)；按每个切片的原始采样间隔换算整数倍率")
    parser.add_argument("--output-time-samples", type=int, default=None, help="定标和下采样之后从时间轴中心保留的采样点数")
    parser.add_argument("--rfi-fft", action=argparse.BooleanOptionalAction, default=True, help="用 FFT 方法标记 RFI；--no-rfi-fft 改用熵方法")
    parser.add_argument("--noise-period-s", type=float, default=DEFAULT_NOISE_PERIOD_S, help="噪声管名义总周期 (s)；On/Off 占空比由折叠轮廓自动识别")
    parser.add_argument("--only", nargs="*", default=None, help="只处理这些源名")
    parser.add_argument("--overwrite", action="store_true", help="重新定标已有的 _cal.h5；原有的 burst 标注随之清空")
    parser.add_argument("--workers", type=int, default=8, help="并行进程数，每个进程处理一个分组")
    args = parser.parse_args()
    if args.target_time_reso_ms is not None and args.down_time is not None: raise SystemExit("--target-time-reso-ms 与 --down-time 不能同时使用")
    if args.output_time_samples is not None and args.time_crop_samples is not None: raise SystemExit("--output-time-samples 与 --time-crop-samples 不能同时使用")

    # 2. 读源表，收集分组
    sources = parse_dm_file(args.dm_file)
    print(f"[源表] {len(sources)} 行")
    groups = collect_calibration_groups(sources, args)
    if not groups:
        print("没有需要定标的分组")
        sys.exit(0)
    print(f"开始定标: {len(groups)} 组, {sum(len(group['h5_list']) for group in groups)} 个 burst, workers={args.workers}, noise_period={args.noise_period_s:g}s")

    # 3. 按分组并行：折叠得到的 noise_cal 和 t_cal 留在处理该组的进程里，不随每个切片任务复制
    if args.workers > 1 and len(groups) > 1:
        with Pool(args.workers) as pool:
            pool.map(process_group, groups)
    else:
        for group in groups: process_group(group)
    print("定标完成")

# fmt: on
