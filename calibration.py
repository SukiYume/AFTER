# fmt: off

# 仓库根目录下的定标入口：直接运行时启动 after.calibration，作为模块导入时提供 after.calibration 的全部函数。
# 运行：python calibration.py；单次观测的配置在 after/calibration.py 主入口的开头。

if __name__ == "__main__":
    from runpy import run_module

    run_module("after.calibration", run_name="__main__", alter_sys=True)
else:
    from after.calibration import *  # noqa: F401,F403

# fmt: on
