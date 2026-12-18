# fmt: off

# 批量切片：按 Burst.txt 事件表从原始 FITS 切出爆发片段，按日期目录保存 H5。
#   1. 读事件表：前七列是 base project name date beam dm time，表头里可以再声明逐行的窗口长度、场次选择等可选列。
#   2. 按原始目录、波束、DM、窗口长度、场次选择和输出日期分组，每组对应一个原始场次。
#   3. 每组选出原始 FITS，复制定标用的 _0001.fits，再对每个到达时间调用 after.cut_burst_data 切片。
#   4. 每个输出日期目录汇总一份 obs_info.json。
# 输出：<output-root>/<输出日期>/ 下的 H5、定标 FITS 和 obs_info.json；加 --by-source 时目录是 <output-root>/<name>/<输出日期>/。
# 运行：python batch_processing/batch_cut_burst_data.py --burst-txt 事件表 --output-root 输出目录；先加 --dry-run 检查分组和原始文件。

import re, sys, math, argparse
from pathlib import Path
from collections import defaultdict
from multiprocessing import Pool

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 直接运行本脚本时，把仓库根目录加入模块搜索路径
from after.cut_burst_data import (
    calc_dispersion_shift, copy_calibration_fits, cut_one_burst,
    find_file_list, observation_record, read_obs_info, write_obs_info_json,
)

DEFAULT_SEGMENT_LENGTH = 4096 * 16  # 表中没有给窗口长度时的切片采样点数
REQUIRED_COLUMNS       = ["base", "project", "name", "date", "beam", "dm", "time"]  # 每行必有的前七列，也是表头行的标志
OPTIONAL_COLUMNS       = {          # 前七列之后可以在表头声明的列及其类型；值写 - 表示用默认值
    "segment_length"   : int,       # 这一行的切片采样点数
    "output_date"      : str,       # 输出日期目录，YYYYMMDD 或 YYYYMMDD_N
    "raw_prefix"       : str,       # 场次前缀，选择同目录中的一个观测场次
    "raw_first_index"  : int,       # 场次内文件编号的下界
    "raw_last_index"   : int,       # 场次内文件编号的上界
    "start_sample"     : int,       # 切片起点的精确采样号
    "raw_start_mjd"    : float,     # 场次的起始 MJD，用来核对选中的原始文件
    "output_start_mjd" : float,     # 合并场次时统一的输出时间原点
    "raw_access"       : str,       # 能读取原始数据的账号，只用于报错提示
}


# 读事件表，返回每行一个字典；表头行以 base 开头，# 开头的行是注释
def read_burst_txt(path):

    rows, header = [], []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            names = [name.lower() for name in line.lstrip("# \t").split("#", 1)[0].split()]
            if names[:7] == REQUIRED_COLUMNS:  # 表头行，写成注释（# base project ...）也认
                header = names
                continue
            parts = line.split()
            if not parts or parts[0].startswith("#"): continue
            if len(parts) < 7: raise ValueError(f"{path}:{line_no} 少于七列: {line.rstrip()}")
            row = {
                "base": parts[0], "project": parts[1], "name": parts[2], "date": parts[3],
                "beam": int(parts[4]), "dm": float(parts[5]), "time": float(parts[6]),
            }
            for column, value in zip(header[7:], parts[7:]):
                if column in OPTIONAL_COLUMNS and value != "-": row[column] = OPTIONAL_COLUMNS[column](value)

            # 这些值写错后程序不会自己报错，会切错位置或选错文件，所以在读表时检查
            if header and len(parts) < len(header): raise ValueError(f"{path}:{line_no} 列数少于表头")
            if not 1 <= row["beam"] <= 19: raise ValueError(f"{path}:{line_no} beam 需要在 1 到 19 之间")
            for key in ("dm", "time"):
                if not math.isfinite(row[key]) or row[key] < 0: raise ValueError(f"{path}:{line_no} {key} 需要是非负的有限数")
            if row.get("segment_length", 1) <= 0: raise ValueError(f"{path}:{line_no} segment_length 需要大于 0")
            for key in ("date", "output_date"):
                if key in row and not re.fullmatch(r"\d{8}(?:_\d+)?", row[key]): raise ValueError(f"{path}:{line_no} {key} 需要是 YYYYMMDD 或 YYYYMMDD_N")
            prefix = row.get("raw_prefix", "")
            if "/" in prefix or "\\" in prefix: raise ValueError(f"{path}:{line_no} raw_prefix 只能是文件名前缀")
            first = row.get("raw_first_index", 1)
            if first < 1 or row.get("raw_last_index", first) < first: raise ValueError(f"{path}:{line_no} 原始文件编号范围无效")
            for key in ("raw_start_mjd", "output_start_mjd"):
                if key in row and not math.isfinite(row[key]): raise ValueError(f"{path}:{line_no} {key} 需要是有限数")
            rows.append(row)

    return rows


# 把事件按原始场次、输出目录和窗口长度分组，返回 {分组键: 行列表}
def group_burst_rows(rows, default_segment_length):

    grouped = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("base", "project", "name", "date", "beam", "dm")) + (
            row.get("segment_length", default_segment_length),
            row.get("output_date", row["date"]),
            row.get("raw_prefix", ""),
            row.get("raw_first_index", 1),
            row.get("raw_last_index", 0),
            row.get("raw_start_mjd", 0.0),
            row.get("output_start_mjd", 0.0),
        )
        grouped[key].append(row)

    return grouped


# 切一个分组：选原始文件、复制定标 FITS、逐个到达时间切片
#   key             : group_burst_rows 的分组键
#   rows            : 这一组的事件行
#   save_path       : 这一组的输出日期目录
#   frb_name        : 输出文件名里的源名
#   workers         : 并行进程数
#   overwrite       : True 时重新复制定标 FITS
#   copy_first_fits : 是否复制定标用的 _0001.fits
#   dry_run         : True 时只检查原始文件，不写任何输出
#   return          : 这个场次的 obs_info 场次记录；dry_run 时是 None
def cut_group(key, rows, save_path, frb_name, workers, overwrite, copy_first_fits, dry_run):

    base, project, raw_name, date, beam, dm, segment_length, output_date = key[:8]

    settings  = rows[0]  # 可选列参与了分组，同组各行的场次设置相同
    data_path = Path(f"/{base}/{project}/{raw_name}/{date}/")
    if not data_path.exists(): raise FileNotFoundError(f"{data_path} 不存在；表中登记的读取账号: {settings.get('raw_access', '当前处理账号')}")

    file_list = find_file_list(data_path, beam, settings.get("raw_prefix"), settings.get("raw_first_index", 1), settings.get("raw_last_index"))
    if not file_list: raise FileNotFoundError(f"{data_path} 下没有 M{beam:02d} 的 FITS")
    cal_files = find_file_list(data_path, beam, settings.get("raw_prefix"), 1, 1)
    if copy_first_fits and not cal_files: raise FileNotFoundError(f"{data_path} 下没有 M{beam:02d} 的定标文件 _0001.fits")
    if dry_run:
        print(f"  {data_path} prefix={settings.get('raw_prefix', '*')} files={len(file_list)} seg={segment_length} -> {save_path}")
        return None

    save_path.mkdir(parents=True, exist_ok=True)
    if copy_first_fits: copy_calibration_fits(data_path / cal_files[0], save_path, overwrite=overwrite)

    info = read_obs_info(str(data_path), file_list)
    if "raw_start_mjd" in settings and abs(info["start_mjd"] - settings["raw_start_mjd"]) * 86400 > 1e-3:
        raise ValueError(f"{data_path} 的观测起点与表中的 raw_start_mjd 相差超过 1 ms")
    shifts, max_shift = calc_dispersion_shift(dm, info["freq"], info["time_reso"])
    cut_args          = [
        (
            str(data_path), str(save_path) + "/", file_list, info,
            dm, row["time"], shifts, max_shift, segment_length,
            frb_name, output_date, beam,
            row.get("start_sample"), row.get("output_start_mjd"),
        )
        for row in rows
    ]
    if workers > 1 and len(cut_args) > 1:
        with Pool(workers) as pool:
            pool.starmap(cut_one_burst, cut_args)
    else:
        for cut_arg in cut_args: cut_one_burst(*cut_arg)

    return observation_record(info, beam)


if __name__ == "__main__":

    # 1. 命令行参数
    parser = argparse.ArgumentParser(description="按 Burst.txt 事件表批量切出爆发片段")
    parser.add_argument("--burst-txt", required=True, help="事件表路径")
    parser.add_argument("--output-root", required=True, help="输出根目录")
    naming = parser.add_mutually_exclusive_group()
    naming.add_argument("--save-frb-name", default=None, help="输出文件名里的源名；默认取事件表文件名中 _Burst.txt 之前的部分")
    naming.add_argument("--by-source", action="store_true", help="表中有多个源时使用：按 name 列分源，输出到 <output-root>/<name>/<日期>/，文件名用 name 列")
    parser.add_argument("--segment-length", type=int, default=DEFAULT_SEGMENT_LENGTH, help="表中没有 segment_length 列时的切片采样点数")
    parser.add_argument("--only-source", action="append", default=[], help="只处理 name 列等于该值的行，可重复")
    parser.add_argument("--only-date", action="append", default=[], help="只处理 date 列等于该值的行，可重复")
    parser.add_argument("--workers", type=int, default=8, help="每组内的并行进程数")
    parser.add_argument("--overwrite", action="store_true", help="先删除所选源、输出日期、波束下已有的全部切片，再重新切")
    parser.add_argument("--dry-run", action="store_true", help="只检查事件表分组和原始文件列表，不写任何输出")
    parser.add_argument("--no-copy-first-fits", action="store_true", help="不复制定标用的 _0001.fits；定标直接使用原始数据目录时选用")
    args = parser.parse_args()

    # 2. 读事件表并分组；每组的输出目录和文件名里的源名由是否分源决定
    burst_txt     = Path(args.burst_txt)
    save_frb_name = args.save_frb_name
    if not args.by_source and not save_frb_name:
        if not burst_txt.name.endswith("_Burst.txt") or len(burst_txt.name) <= len("_Burst.txt"):
            raise SystemExit(f"未指定 --save-frb-name 或 --by-source 时，事件表文件名需要形如 <源名>_Burst.txt，当前是 {burst_txt.name}")
        save_frb_name = burst_txt.name[: -len("_Burst.txt")]
    rows = read_burst_txt(burst_txt)
    if args.only_source: rows = [row for row in rows if row["name"] in args.only_source]
    if args.only_date: rows = [row for row in rows if row["date"] in args.only_date]
    if not rows: raise SystemExit(f"{burst_txt} 中没有要处理的行")
    groups = []  # 每组一项：(分组键, 行列表, 输出日期目录, 文件名里的源名)
    for key, group_rows in sorted(group_burst_rows(rows, args.segment_length).items(), key=lambda item: item[0]):
        frb_name    = key[2] if args.by_source else save_frb_name
        source_root = Path(args.output_root) / key[2] if args.by_source else Path(args.output_root)
        groups.append((key, group_rows, source_root / key[7], frb_name))  # key[2] 是 name 列，key[7] 是输出日期
    print(f"读入 {len(rows)} 行，分为 {len(groups)} 组")

    # 3. --overwrite：每个输出目录、每个波束只清一次，清掉已有切片和 obs_info.json
    if args.overwrite and not args.dry_run:
        for save_path, frb_name, beam in sorted({(save_path, frb_name, key[4]) for key, _, save_path, frb_name in groups}):
            for path in save_path.glob(f"{frb_name}-{save_path.name}-M{beam:02d}-*.h5"): path.unlink()
            (save_path / "obs_info.json").unlink(missing_ok=True)

    # 4. 逐组切片，再为每个输出目录汇总 obs_info.json
    observations = defaultdict(list)  # (输出日期目录, 源名) -> 场次记录列表
    for key, group_rows, save_path, frb_name in groups:
        record = cut_group(key, group_rows, save_path, frb_name, args.workers, args.overwrite, not args.no_copy_first_fits, args.dry_run)
        if record is not None: observations[(save_path, frb_name)].append(record)
    if not args.dry_run:
        for (save_path, frb_name), records in sorted(observations.items()):
            write_obs_info_json(save_path, records, frb_name, save_path.name)

    print("切片汇总：")
    for key, group_rows, save_path, _ in groups: print(f"  {save_path}: {len(group_rows)}")

# fmt: on
