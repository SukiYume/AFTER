# fmt: off

# 从搜索图的文件名收集到达时间，或复核修改后的到达时间文件有没有重叠切片。
#   1. 收集模式：读图片目录里的 .jpg 和 .png，取文件名末尾 "-" 之后的秒数，保留两位小数按时间排序，每行写 "到达时间 图片文件名"，列出没有到达时间的图片和相距短于切片时长 segment_length × tbin 的相邻行。
#   2. 核对模式（--check）：读用户改好的到达时间列表或 Burst.txt 事件表，检查相邻切片窗口是否还有重叠；支持表头里的 segment_length 和 start_sample。
# 输出：收集模式写出到达时间列表并打印提示；核对模式只打印检查结果，有重叠时退出码为 1。
# 运行：python collect_toas.py 图片目录 到达时间列表 --tbin 49.152e-6 --segment-length 4096
#       python collect_toas.py --check 到达时间文件 --tbin 49.152e-6 --segment-length 4096

import re, sys, argparse
from pathlib import Path
from collections import defaultdict

IMAGE_SUFFIXES   = {".jpg", ".png"}
TIME_PATTERN     = re.compile(r"-(\d+(?:\.\d+)?)$")  # 文件名（不含扩展名）末尾的 "-秒数"
REQUIRED_COLUMNS = ["base", "project", "name", "date", "beam", "dm", "time"]
EPSILON_S        = 1e-9  # 浮点比较容差，避免首尾相接的相邻切片被误报为重叠


# 解析用户编辑后的到达时间列表或 Burst.txt 事件表，按场次分组返回 {分组键: [(行号, 窗口起点 s, 窗口终点 s, 显示标签)]}
def load_cut_windows(path, tbin, default_segment_length):

    header = []
    groups = defaultdict(list)
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        names = [name.lower() for name in raw_line.lstrip("# \t").split("#", 1)[0].split()]
        if names[:7] == REQUIRED_COLUMNS:
            header = names
            continue
        parts = raw_line.split()
        if not parts or parts[0].startswith("#"): continue

        # 7 列以上且第 5–7 列是波束、DM、时间时按 Burst.txt 事件表解析；否则按 "<toa> [说明]" 列表解析
        is_event_row = len(parts) >= 7 and (bool(header) or (parts[4].isdigit() and re.fullmatch(r"\d{8}(?:_\d+)?", parts[3]) is not None))
        if is_event_row:
            extra   = {col: val for col, val in zip(header[7:], parts[7:]) if val != "-"}
            seg_len = int(extra["segment_length"]) if "segment_length" in extra else default_segment_length
            toa     = float(parts[6])
            t_cut   = seg_len * tbin
            start   = int(extra["start_sample"]) * tbin if "start_sample" in extra else toa - t_cut / 2
            key     = (parts[0], parts[1], parts[2], parts[3], int(parts[4]), extra.get("raw_prefix", ""))
            label   = f"TOA={toa:.2f}s (M{int(parts[4]):02d})"
        else:
            toa   = float(parts[0])
            t_cut = default_segment_length * tbin
            start = toa - t_cut / 2
            key   = ("list",)
            label = f"TOA={toa:.2f}s" + (f" {parts[1]}" if len(parts) > 1 else "")
        groups[key].append((line_no, start, start + t_cut, toa, label))

    return groups


# 找出按时间排序后仍有重叠或超出观测时长的切片，返回问题说明列表
def find_problems(groups, duration=None):

    problems = []
    for entries in groups.values():
        if duration is not None:
            for line_no, _, _, toa, label in entries:
                if not 0 <= toa < duration: problems.append(f"第 {line_no} 行到达时间超出观测范围 [0, {duration:.2f}) s：{label}")
        ordered = sorted(entries, key=lambda item: (item[1], item[0]))
        for prev, curr in zip(ordered, ordered[1:]):
            overlap = prev[2] - curr[1]
            if overlap > EPSILON_S: problems.append(f"第 {prev[0]}、{curr[0]} 行切片重叠 {overlap:.4f} s：{prev[4]}  与  {curr[4]}")

    return problems


if __name__ == "__main__":

    # 1. 命令行参数
    parser = argparse.ArgumentParser(description="从搜索图文件名提取两位小数到达时间，或复核编辑后的文件有没有重叠切片")
    parser.add_argument("paths", nargs="+", type=Path, help="收集模式：图片目录 到达时间列表；核对模式（--check）：待核对的到达时间文件")
    parser.add_argument("--check", action="store_true", help="只核对已有到达时间列表或 Burst.txt 是否还有重叠切片，有重叠或越界时退出码为 1")
    parser.add_argument("--tbin", type=float, required=True, help="原始数据的采样间隔，秒（FITS 头里的 TBIN）")
    parser.add_argument("--segment-length", type=int, required=True, help="默认切片采样点数")
    parser.add_argument("--duration", type=float, default=None, help="可选：观测总时长（秒）；给出后同步检查每个到达时间落在 [0, duration) 内")
    args = parser.parse_args()
    if args.tbin <= 0 or args.segment_length <= 0: parser.error("--tbin 和 --segment-length 必须是正数")
    if args.duration is not None and args.duration <= 0: parser.error("--duration 必须是正数")
    t_cut = args.segment_length * args.tbin  # 默认切片时长，秒

    # 2. 核对模式：确认用户调整后的文件没有重叠且落在观测范围内
    if args.check:
        if len(args.paths) != 1: parser.error("--check 模式只接受一个文件路径")
        groups   = load_cut_windows(args.paths[0], args.tbin, args.segment_length)
        n_rows   = sum(len(entries) for entries in groups.values())
        problems = find_problems(groups, args.duration)
        print(f"核对 {args.paths[0]}：{n_rows} 条记录，默认切片时长 {t_cut:.4f} s")
        for line in problems: print("[问题]", line)
        print("没有发现重叠或越界切片" if not problems else f"仍有 {len(problems)} 处问题")
        sys.exit(1 if problems else 0)

    # 3. 收集模式：从文件名提取到达时间并保留两位小数，按时间排序写出
    if len(args.paths) != 2: parser.error("收集模式需要两个位置参数：图片目录 到达时间列表")
    figure_dir, toa_list = args.paths
    entries, skipped     = [], []  # entries：(保留两位小数后的到达时间, 原始秒数, 图片文件名)
    for path in sorted(figure_dir.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES: continue
        match = TIME_PATTERN.search(path.stem)
        if match:
            raw_toa = float(match.group(1))
            entries.append((round(raw_toa, 2), raw_toa, path.name))
        else:
            skipped.append(path.name)
    entries.sort(key=lambda item: (item[0], item[1], item[2]))

    toa_list.parent.mkdir(parents=True, exist_ok=True)
    toa_list.write_text("".join(f"{toa:.2f} {name}\n" for toa, _, name in entries), encoding="utf-8")
    print(f"{len(entries)} 个到达时间（保留两位小数）写入 {toa_list}；切片时长 {t_cut:.4f} s")
    for name in skipped: print(f"文件名末尾没有到达时间，未写入：{name}")
    if args.duration is not None:
        for line, (toa, _, name) in enumerate(entries, start=1):
            if not 0 <= toa < args.duration: print(f"第 {line} 行到达时间超出观测范围 [0, {args.duration:.2f}) s：{toa:.2f} {name}")

    # 4. 列出相距短于切片时长的相邻行（行号从 1 起），由用户调整列表
    close_count = 0
    for line in range(1, len(entries)):
        gap = entries[line][0] - entries[line - 1][0]
        if gap < t_cut - EPSILON_S:
            close_count += 1
            print(f"第 {line}、{line + 1} 行相距 {gap:.2f} s，短于切片时长：{entries[line - 1][0]:.2f} {entries[line - 1][2]}  |  {entries[line][0]:.2f} {entries[line][2]}")
    if not close_count: print("相邻到达时间间距均不小于切片时长")

# fmt: on
