# fmt: off

# 仓库根目录下的切片入口：直接运行时启动 after.cut_burst_data，作为模块导入时提供 after.cut_burst_data 的全部函数。
# 运行：python cut_burst_data.py；单次观测的配置在 after/cut_burst_data.py 主入口的开头。

if __name__ == "__main__":
    from runpy import run_module

    run_module("after.cut_burst_data", run_name="__main__", alter_sys=True)
else:
    from after.cut_burst_data import *  # noqa: F401,F403

# fmt: on
