# fmt: off

# 切片前核对一个原始观测目录：列出指定波束的 FITS，查场次和编号，读出切片要用的量，并查到达时间是否落在观测内。
#   1. 选出指定波束的科学数据文件，按文件名前缀分成场次，逐个场次列出文件数、编号范围和缺少的编号。
#   2. 确定要用的场次：给了 --raw-prefix 时用它；目录里只有一个场次时用这一个；有多个场次而没有指定时报出，由人决定。
#   3. 读首文件的文件头和频率轴、末文件的文件头，算出观测起点和时长；中间文件按首文件的长度计，与切片程序的算法相同。
#   4. 给了到达时间列表时，逐个查是否落在观测内。列表的格式与 collect_toas.py 写出的相同：每行开头是相对观测起点的秒数。
# 选文件的规则与 after/cut_burst_data.py 的 find_file_list 相同，那边改了这里要同步。
# 只读，不改任何文件。输出：屏幕上先是各场次和观测属性，再是每个问题一行；有问题时退出码为 1。
# 运行：python check_raw.py 原始数据目录 --beam 1 [--raw-prefix 场次前缀] [--toa-list 到达时间列表]

import re, sys, argparse
from pathlib import Path

import numpy as np
from astropy.io import fits

EXCLUDED_NAME_TAGS = ("_F_", "_N_", "_W_")  # 文件名含这些标记的 FITS 不是科学观测数据


# 选出一个目录里指定波束的科学数据文件，按场次分组
#   directory : 原始 FITS 所在目录
#   beam      : 波束编号
#   return    : {场次前缀: {文件编号: 文件名}}；同一文件同时有普通版和压缩版时取普通版
def science_scans(directory, beam):

    beam_pattern = re.compile(rf"(?:^|[-_])M{beam:02d}(?=[-_.]|$)")
    scans        = {}
    for name in sorted(path.name for path in directory.iterdir()):
        match = re.fullmatch(r"(.+)_(\d+)\.fits(?:\.(xz|gz|bz2))?", name)
        if match is None or not beam_pattern.search(name): continue
        if "_cal" in name.lower() or any(tag in name for tag in EXCLUDED_NAME_TAGS): continue
        files = scans.setdefault(match[1], {})
        index = int(match[2])
        if index not in files or match[3] is None: files[index] = name

    return scans


# 读一个场次的观测属性，返回 (属性字典, 观测时长 s)
#   directory : 原始 FITS 所在目录
#   names     : 这个场次的文件名，按编号排列
def read_scan(directory, names):

    with fits.open(directory / names[0]) as f:
        h0, h1 = f[0].header, f[1].header
        freq   = f[1].data["DAT_FREQ"][0, :].astype(np.float64)
    last = h1 if len(names) == 1 else fits.getheader(directory / names[-1], 1)

    file_nsamp = int(h1["NAXIS2"]) * int(h1["NSBLK"])      # 首文件的采样点数，中间文件按它计
    last_nsamp = int(last["NAXIS2"]) * int(last["NSBLK"])  # 末文件的采样点数
    duration   = (len(names) - 1) * file_nsamp * float(h1["TBIN"]) + last_nsamp * float(last["TBIN"])
    info       = {
        "TBIN (s)"         : float(h1["TBIN"]),
        "NSBLK"            : int(h1["NSBLK"]),
        "NAXIS2（首文件）" : int(h1["NAXIS2"]),
        "首文件采样点数"   : file_nsamp,
        "末文件采样点数"   : last_nsamp,
        "NCHAN"            : int(h1["NCHAN"]),
        "NPOL"             : int(h1["NPOL"]),
        "频率范围 (MHz)"   : f"{freq.min():.4f} – {freq.max():.4f}",
        "观测起点 (MJD)"   : repr(h0["STT_IMJD"] + (h0["STT_SMJD"] + h0["STT_OFFS"]) / 86400.0),
        "观测时长 (s)"     : repr(duration),
    }

    return info, duration


if __name__ == "__main__":

    # 1. 命令行参数
    parser = argparse.ArgumentParser(description="切片前核对一个原始观测目录，只读")
    parser.add_argument("directory", type=Path, help="原始 FITS 所在目录")
    parser.add_argument("--beam", type=int, default=1, help="波束编号，默认 1")
    parser.add_argument("--raw-prefix", default=None, help="场次前缀（文件名中 _编号.fits 之前的部分）；目录里有多个场次时用它指定")
    parser.add_argument("--toa-list", type=Path, default=None, help="到达时间列表，每行开头是相对观测起点的秒数；给出后查每个到达时间是否落在观测内")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="backslashreplace")  # 控制台编码不支持的字符改为转义输出，不中断核对

    # 2. 各场次的文件数、编号范围和缺少的编号
    scans    = science_scans(args.directory, args.beam)
    problems = []
    if not scans: sys.exit(f"{args.directory} 下没有 M{args.beam:02d} 的科学数据 FITS")
    gaps = {prefix: sorted(set(range(1, max(files) + 1)) - set(files)) for prefix, files in scans.items()}  # 场次前缀 -> 从 1 号起缺少的编号
    print(f"M{args.beam:02d} 的场次 {len(scans)} 个：")
    for prefix, files in scans.items(): print(f"  {prefix}: {len(files)} 个文件，编号 {min(files)}–{max(files)}" + (f"，缺少 {gaps[prefix]}" if gaps[prefix] else "，连续"))

    # 3. 确定要用的场次；它必须从 1 号文件开始、编号连续，否则到达时间对应不到正确的采样点
    if args.raw_prefix is not None and args.raw_prefix not in scans: sys.exit(f"没有前缀为 {args.raw_prefix} 的场次")
    if args.raw_prefix is None and len(scans) > 1: sys.exit("[问题] 目录里有多个场次，用 --raw-prefix 指定其中一个；事件表里也要写 raw_prefix")
    prefix = args.raw_prefix if args.raw_prefix is not None else next(iter(scans))
    files  = scans[prefix]
    if gaps[prefix]: problems.append(f"场次 {prefix} 缺少编号 {gaps[prefix]}；切片程序按编号连续来换算采样点")

    # 4. 观测属性
    names          = [files[index] for index in sorted(files)]
    info, duration = read_scan(args.directory, names)
    print(f"场次 {prefix}：首文件 {names[0]}，末文件 {names[-1]}")
    for key, value in info.items(): print(f"  {key}: {value}")

    # 5. 到达时间是否落在观测内
    if args.toa_list is not None:
        toas    = [
            float(line.split()[0]) for line in args.toa_list.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        outside = [toa for toa in toas if not 0 <= toa < duration]
        print(f"到达时间 {len(toas)} 个，落在观测内 {len(toas) - len(outside)} 个")
        if outside: problems.append(f"这些到达时间不在观测内（0 到 {duration:.3f} s）: {outside}")

    # 6. 输出问题；有问题时退出码为 1
    for line in problems: print("[问题]", line)
    print("原始数据: 没有发现问题" if not problems else f"原始数据: {len(problems)} 个问题")
    sys.exit(1 if problems else 0)

# fmt: on
