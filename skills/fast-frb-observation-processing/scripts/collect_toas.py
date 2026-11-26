# fmt: off

# 从搜索图的文件名收集到达时间，写成到达时间列表，并列出相距短于一个切片时长的相邻到达时间，由用户修改列表。
#   1. 读图片目录里的 .jpg 和 .png：文件名末尾 "-" 之后、扩展名之前的数是到达时间，单位秒，以观测起点为零点；末尾没有这个数的图片列出来，不写入列表。
#   2. 按到达时间排序，每行写 "到达时间 图片文件名"，到达时间保留文件名里的写法。
#   3. 相邻两行的到达时间相距短于切片时长 segment_length × tbin 时，以它们为中心的两个切片会重叠，同一个爆发可能出现在两个切片里；列出这些行。
# 输出：到达时间列表；屏幕上列出没有到达时间的图片和相距过近的相邻行。
# 运行：python collect_toas.py 图片目录 到达时间列表 --tbin 49.152e-6 --segment-length 4096

import re, argparse
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".png"}
TIME_PATTERN   = re.compile(r"-(\d+(?:\.\d+)?)$")  # 文件名（不含扩展名）末尾的 "-秒数"


if __name__ == "__main__":

    # 1. 命令行参数
    parser = argparse.ArgumentParser(description="从搜索图的文件名收集到达时间，写成到达时间列表，并列出相距短于一个切片时长的相邻到达时间")
    parser.add_argument("figure_dir", type=Path, help="搜索图所在的目录，文件名以 -<秒数>.jpg 或 -<秒数>.png 结尾")
    parser.add_argument("toa_list", type=Path, help="写出的到达时间列表")
    parser.add_argument("--tbin", type=float, required=True, help="原始数据的采样间隔，秒（FITS 头里的 TBIN）")
    parser.add_argument("--segment-length", type=int, required=True, help="切片的采样点数")
    args = parser.parse_args()

    # 2. 从文件名读出到达时间，按时间排序
    toas, skipped = [], []  # toas：(文件名里写的到达时间, 图片文件名)
    for path in sorted(args.figure_dir.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES: continue
        match = TIME_PATTERN.search(path.stem)
        if match: toas.append((match.group(1), path.name))
        else: skipped.append(path.name)
    toas.sort(key=lambda item: float(item[0]))

    # 3. 写出列表
    args.toa_list.write_text("".join(f"{toa} {name}\n" for toa, name in toas), encoding="utf-8")
    t_cut = args.segment_length * args.tbin  # 切片时长，秒
    print(f"{len(toas)} 个到达时间写入 {args.toa_list}；切片时长 {t_cut:.6f} s")
    for name in skipped: print(f"文件名末尾没有到达时间，未写入：{name}")

    # 4. 列出相距短于切片时长的相邻行，行号从 1 起
    for line in range(1, len(toas)):
        gap = float(toas[line][0]) - float(toas[line - 1][0])
        if gap < t_cut: print(f"第 {line}、{line + 1} 行相距 {gap:.6f} s，短于切片时长：{toas[line - 1][1]}  {toas[line][1]}")

# fmt: on
