# fmt: off

# 整理切片用的到达时间：取两位小数，找出相距太近、可以合切成一个窗口的到达时间，并列出每个原始到达时间落在切片窗口的什么位置。
#   1. 读到达时间列表：每行开头是相对观测起点的秒数，后面的文字（候选编号、图名）原样带到输出里；空行和 # 开头的行忽略。
#   2. 排序后分组：一组内最早和最晚的到达时间相差小于 T_merge = MERGE_FRACTION × segment_length × tbin。
#   3. 确定切片中心：不合并的到达时间用自己的两位小数；合并的组用最早与最晚的中点，取两位小数。
#   4. 逐个原始到达时间算出它在切片窗口里的位置：它前面和后面各有多少个采样点。窗口的取法与 after.cut_burst_data 相同。
# 合并与否由人决定：不加 --merge 时只报告可以合并的组；--merge 不带组号时合并全部的组，带组号时只合并这些组。
# 输出：屏幕上的对照表；给了 --output 时，把最终的切片中心写成每行一个秒数的列表，可以直接用作切片的到达时间列表。
# 运行：python toa_plan.py 到达时间列表 --tbin 49.152e-6 --segment-length 4096 [--merge [组号 ...]] [--output 切片中心列表]

import argparse
from decimal import Decimal, ROUND_HALF_UP

MERGE_FRACTION = 0.90  # 合并阈值占切片时长的比例；留出一成，合并后的窗口两端仍有背景


# 读到达时间列表，返回按到达时间排序的 (到达时间, 行内其余文字) 列表；到达时间用十进制数保存，取小数时不受二进制误差影响
def read_toas(path):

    toas = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split(None, 1)
            if not parts or parts[0].startswith("#"): continue
            toas.append((Decimal(parts[0]), parts[1].strip() if len(parts) > 1 else ""))

    return sorted(toas, key=lambda item: item[0])


# 把排好序的到达时间分组：一组内最早和最晚的相差小于 t_merge；返回每组在列表里的序号
def group_toas(toas, t_merge):

    groups = []
    for index, (toa, _) in enumerate(toas):
        if groups and toa - toas[groups[-1][0]][0] < t_merge: groups[-1].append(index)
        else: groups.append([index])

    return groups


if __name__ == "__main__":

    # 1. 命令行参数
    parser = argparse.ArgumentParser(description="整理切片用的到达时间：取两位小数，报告并合并相距太近的到达时间")
    parser.add_argument("toa_list", help="到达时间列表：每行开头是相对观测起点的秒数，后面可以跟候选编号或图名")
    parser.add_argument("--tbin", type=float, required=True, help="原始数据的采样间隔，秒（FITS 头里的 TBIN）")
    parser.add_argument("--segment-length", type=int, required=True, help="切片的采样点数")
    parser.add_argument("--merge", type=int, nargs="*", default=None, metavar="GROUP", help="合并相距太近的到达时间；不带组号时合并全部的组，带组号时只合并这些组")
    parser.add_argument("--output", default=None, help="把最终的切片中心写到这个文件，每行一个秒数")
    args = parser.parse_args()

    # 2. 读入并分组
    toas    = read_toas(args.toa_list)
    t_cut   = args.segment_length * args.tbin
    t_merge = Decimal(str(MERGE_FRACTION * t_cut))
    groups  = group_toas(toas, t_merge)
    print(f"T_cut = {t_cut:.6f} s，T_merge = {float(t_merge):.6f} s；{len(toas)} 个到达时间")

    # 3. 逐组确定切片中心，并算出每个原始到达时间在窗口里的位置
    centers = []
    print("group       toa   toa_2dec     center  before   after  label")
    for number, group in enumerate(groups, start=1):
        merged = len(group) > 1 and args.merge is not None and (not args.merge or number in args.merge)
        middle = ((toas[group[0]][0] + toas[group[-1]][0]) / 2).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        for index in group:
            toa, label = toas[index]
            rounded    = toa.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            center     = middle if merged else rounded
            start      = int(float(center) / args.tbin) - args.segment_length // 2  # 窗口第一个采样点在观测中的序号
            before     = int(float(toa) / args.tbin) - start                         # 原始到达时间前面的采样点数
            after      = args.segment_length - 1 - before                            # 后面的采样点数
            centers.append(center)
            print(f"{number:5d} {toa:>9} {rounded:>10} {center:>10} {before:7d} {after:7d}  {label}" + ("  [不在窗口内]" if before < 0 or after < 0 else ""))
        if len(group) > 1:
            span = float(toas[group[-1]][0] - toas[group[0]][0])
            print(f"      第 {number} 组有 {len(group)} 个到达时间，跨度 {span:.4f} s，" + (f"已合并，中心 {middle}" if merged else f"可以合并，合并后的中心是 {middle}"))

    # 4. 写出最终的切片中心
    final = sorted(set(centers))
    print(f"最终 {len(final)} 个切片中心")
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="\n") as f:
            for center in final: f.write(f"{center}\n")
        print(f"已写入 {args.output}")

# fmt: on
