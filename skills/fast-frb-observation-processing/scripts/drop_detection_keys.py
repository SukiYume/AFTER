# fmt: off

# 从 detections.json 里删掉指定文件的记录：下一次运行检测时这些文件会被重新处理，其余文件照旧跳过。
#   1. 读 detections.json；每个键是定标 H5 相对 --cal-dir 的路径。
#   2. 逐个参数找键：与某个键完全相同，或者只出现在唯一一个键里（例如文件名中的编号）。
#   3. 每个参数都恰好对应一个键时才改写文件；有对不上或对上多个的，全部报出来，文件不动。
# 输出：改写后的 detections.json，屏幕上列出删掉的键。H5 里已经写入的标注不动，重新检测时会被覆盖。
# 运行：python drop_detection_keys.py 检测输出目录/detections.json 键或键的一部分 [...]

import os, sys, json, argparse

if __name__ == "__main__":

    # 1. 命令行参数
    parser = argparse.ArgumentParser(description="从 detections.json 里删掉指定文件的记录，让检测重新处理它们")
    parser.add_argument("detections", help="detections.json 的路径")
    parser.add_argument("keys", nargs="+", help="要删的键（定标 H5 相对 --cal-dir 的路径），或者只出现在一个键里的一段文字")
    args = parser.parse_args()

    # 2. 找出每个参数对应的键
    with open(args.detections, encoding="utf-8") as f:
        records = json.load(f)
    selected, errors = [], []
    for pattern in args.keys:
        matches = [pattern] if pattern in records else [key for key in records if pattern in key]
        if len(matches) == 1: selected.append(matches[0])
        else: errors.append(f"{pattern} 对应 {len(matches)} 个键")
    if errors: sys.exit("没有改动文件：" + "；".join(errors))

    # 3. 删掉这些键；先写临时文件再改名，写到一半中断也不会留下坏文件
    for key in set(selected): del records[key]
    with open(args.detections + ".tmp", "w") as f:
        json.dump(records, f, indent=2)
    os.replace(args.detections + ".tmp", args.detections)
    for key in sorted(set(selected)): print("已删除", key)
    print(f"还剩 {len(records)} 条记录")

# fmt: on
