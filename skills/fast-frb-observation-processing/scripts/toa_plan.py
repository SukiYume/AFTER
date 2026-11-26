# fmt: off

# 整理切片用的到达时间：取两位小数，把相距很近的信号合并成一个切片或拆成两个不重叠的切片，并列出每个原始到达时间落在切片窗口的什么位置。
#   1. 读到达时间列表：每行开头是相对观测起点的秒数，后面的文字（候选编号、图名）原样带到输出里；空行和 # 开头的行忽略。
#   2. 归成信号：与前一个到达时间相距不超过 SAME_SIGNAL 的算同一个信号，之后不再分开。
#   3. 信号分组：一组内最早和最晚的到达时间相差小于 T_merge = MERGE_FRACTION × segment_length × tbin。
#   4. 确定切片：一组默认合并成一个切片，以最早与最晚到达时间的中点为中心。列在 --split 里的组改为拆成两个首尾相接的切片：
#      在组内间隔最大的两个信号正中取分界，前一个切片到分界为止，后一个从分界开始，两段数据互不重叠。
#   5. 逐个原始到达时间算出它在切片窗口里的位置：它前面和后面各有多少个采样点。窗口的取法与 after.cut_burst_data 相同。
# 一组有多个信号时，合并还是拆开要对着信号来定：窗口能把它们都完整包住就合并；包住一个、另一个只包住一部分时用 --split 拆开。
# 输出：屏幕上的对照表；给了 --output 时，每个切片写一行 "到达时间 起点采样号"，即事件表的 time 和 start_sample 两列，
#       起点写 - 表示窗口以到达时间为中心（切片程序的默认取法）。
# 运行：python toa_plan.py 到达时间列表 --tbin 49.152e-6 --segment-length 4096 [--split 组号 ...] [--output 切片列表]

import argparse
from decimal import Decimal, ROUND_HALF_UP

SAME_SIGNAL    = Decimal("0.01")  # 相距不超过这么多秒的到达时间当作同一个信号；到达时间取两位小数后也只能分辨到这个程度
MERGE_FRACTION = 0.90             # 分组阈值占切片时长的比例；留出一成，合并后的窗口两端仍有背景


# 读到达时间列表，返回按到达时间排序的 (到达时间, 行内其余文字) 列表；到达时间用十进制数保存，取小数时不受二进制误差影响
def read_toas(path):

    toas = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split(None, 1)
            if not parts or parts[0].startswith("#"): continue
            toas.append((Decimal(parts[0]), parts[1].strip() if len(parts) > 1 else ""))

    return sorted(toas, key=lambda item: item[0])


# 把排好序的到达时间归成信号：与前一个到达时间相距不超过 SAME_SIGNAL 的算同一个信号；返回每个信号的成员在列表里的序号
def find_signals(toas):

    signals = []
    for index, (toa, _) in enumerate(toas):
        if signals and toa - toas[index - 1][0] <= SAME_SIGNAL: signals[-1].append(index)
        else: signals.append([index])

    return signals


# 把信号分组：一组内最早和最晚的到达时间相差小于 t_merge；返回每组包含的信号
def group_signals(toas, signals, t_merge):

    groups = []
    for signal in signals:
        if groups and toas[signal[-1]][0] - toas[groups[-1][0][0]][0] < t_merge: groups[-1].append(signal)
        else: groups.append([signal])

    return groups


# 一个切片写进事件表的到达时间：成员中最早与最晚到达时间的中点，取两位小数；只有一个成员时就是它自己的两位小数
def cut_time(toas, members):

    return ((toas[members[0]][0] + toas[members[-1]][0]) / 2).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


if __name__ == "__main__":

    # 1. 命令行参数
    parser = argparse.ArgumentParser(description="整理切片用的到达时间：取两位小数，把相距很近的信号合并成一个切片或拆成两个不重叠的切片")
    parser.add_argument("toa_list", help="到达时间列表：每行开头是相对观测起点的秒数，后面可以跟候选编号或图名")
    parser.add_argument("--tbin", type=float, required=True, help="原始数据的采样间隔，秒（FITS 头里的 TBIN）")
    parser.add_argument("--segment-length", type=int, required=True, help="切片的采样点数")
    parser.add_argument("--split", type=int, nargs="+", default=[], metavar="GROUP", help="把这些组拆成两个首尾相接、互不重叠的切片；组号见不加本选项时的输出")
    parser.add_argument("--output", default=None, help="把每个切片的到达时间和起点采样号写到这个文件，对应事件表的 time 和 start_sample 两列")
    args = parser.parse_args()

    # 2. 读入，归成信号，再分组
    toas    = read_toas(args.toa_list)
    t_cut   = args.segment_length * args.tbin
    t_merge = Decimal(str(MERGE_FRACTION * t_cut))
    signals = find_signals(toas)
    groups  = group_signals(toas, signals, t_merge)
    print(f"T_cut = {t_cut:.6f} s，T_merge = {float(t_merge):.6f} s；{len(toas)} 个到达时间，{len(signals)} 个信号（相距不超过 {SAME_SIGNAL} s 的算同一个）")

    # 3. 逐组确定切片：默认合并成一个；列在 --split 里的组在间隔最大的两个信号正中拆成两个首尾相接的切片
    cuts = []  # (组号, 成员在 toas 里的序号, 显式的起点采样号；None 表示窗口以到达时间为中心)
    for number, group in enumerate(groups, start=1):
        if number not in args.split or len(group) == 1:
            cuts.append((number, [index for signal in group for index in signal], None))
            continue
        widest   = max(range(len(group) - 1), key=lambda i: toas[group[i + 1][0]][0] - toas[group[i][-1]][0])  # 间隔最大的是第 widest 和 widest + 1 个信号
        boundary = int(float(toas[group[widest][-1]][0] + toas[group[widest + 1][0]][0]) / 2 / args.tbin)      # 分界的采样号
        cuts.append((number, [index for signal in group[: widest + 1] for index in signal], boundary - args.segment_length))
        cuts.append((number, [index for signal in group[widest + 1 :] for index in signal], boundary))

    # 4. 逐个切片算出每个原始到达时间在窗口里的位置
    rows = []  # 写进输出文件的 (到达时间, 起点采样号或 "-")
    print("group       toa   toa_2dec       time start_sample  before   after  label")
    for number, members, explicit in cuts:
        time  = cut_time(toas, members)
        start = explicit if explicit is not None else int(float(time) / args.tbin) - args.segment_length // 2  # 窗口第一个采样点在观测中的序号
        shown = "-" if explicit is None else str(explicit)
        if (time, shown) not in rows: rows.append((time, shown))
        for index in members:
            toa, label = toas[index]
            rounded    = toa.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            before     = int(float(toa) / args.tbin) - start  # 原始到达时间前面的采样点数
            after      = args.segment_length - 1 - before     # 后面的采样点数
            outside    = before < 0 or after < 0 or not start <= float(time) / args.tbin < start + args.segment_length
            print(f"{number:5d} {toa:>9} {rounded:>10} {time:>10} {shown:>12} {before:7d} {after:7d}  {label}" + ("  [不在窗口内]" if outside else ""))
    for number, group in enumerate(groups, start=1):
        if len(group) > 1: print(f"      第 {number} 组有 {len(group)} 个信号，跨度 {float(toas[group[-1][-1]][0] - toas[group[0][0]][0]):.4f} s，" + ("拆成两个不重叠的切片" if number in args.split else "合并成一个切片；窗口包不全其中的信号时加 --split 拆开"))

    # 5. 写出切片列表
    print(f"共 {len(rows)} 个切片")
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="\n") as f:
            for time, shown in rows: f.write(f"{time} {shown}\n")
        print(f"已写入 {args.output}")

# fmt: on
