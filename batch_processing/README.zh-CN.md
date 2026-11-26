# AFTER 批处理工具

[English](README.md)

`batch_processing/` 提供两个批处理入口：一个按已确认事件裁切数据，另一个定标 cut H5，供后续检测和测量使用。

本文所有命令都假设当前目录是 AFTER 仓库根目录。安装依赖和完整科学流程见 [`../README.zh-CN.md`](../README.zh-CN.md)。

## 入口选择

| 任务 | 入口 | 适用情况 |
|---|---|---|
| 根据 `*_Burst.txt` 批量裁切 | `batch_cut_burst_data.py` | 标准行使用统一窗口；扩展表头可指定逐行窗口和原始场次；一张表含多个源时加 `--by-source`。 |
| 批量定标 cut H5 | `batch_calibration.py` | 生成 Stokes I/Q/U/V、RFI mask 和 `*_cal.h5`。 |

先查看目标入口的完整参数：

```bash
python batch_processing/batch_cut_burst_data.py --help
python batch_processing/batch_calibration.py --help
```

## 1. 从标准事件表批量裁切

### 输入表

`batch_cut_burst_data.py` 读取空白字符分隔的 `*_Burst.txt`。首行可以是表头，表头也可以写成注释行（`# base project ...`）；每个数据行至少包含七列：

```text
base project name date beam dm time
```

可复制只有表头的 [`Burst.example.txt`](Burst.example.txt) 作为起点。

| 列 | 含义 |
|---|---|
| `base` | 原始数据根的第一段路径，不含开头 `/`。 |
| `project` | 项目目录名。 |
| `name` | 原始观测 source 目录名。 |
| `date` | 观测日期目录，通常为 `YYYYMMDD`。 |
| `beam` | FAST beam 编号，例如 `1` 表示 `M01`。 |
| `dm` | 用于裁切边界和 metadata 的 DM。 |
| `time` | 相对选定原始场次起点的已确认 TOA，单位为秒。 |

脚本按下式定位原始数据：

```text
/<base>/<project>/<name>/<date>/
```

`time` 来自观测者或上游搜索结果，以选定原始场次的起点为零点。这里的路径约定适用于 POSIX 观测数据归档。

前七列之后的列由表头声明，可以有 `segment_length`、`output_date`、`raw_prefix`、`raw_first_index`、`raw_last_index`、`start_sample`、`raw_start_mjd`、`output_start_mjd` 和 `raw_access`。逐行 `segment_length` 优先于命令行默认值。`output_date` 支持 `YYYYMMDD` 和 `YYYYMMDD_N`。`raw_prefix` 选择一个场次，文件编号上下界限定连续的 FITS 序列。脚本支持普通 FITS 和 `.xz`、`.gz`、`.bz2` 压缩文件；同一文件同时有普通版和压缩版时优先读取普通版。复制出的定标 `_0001.fits` 为解压后的文件。

`start_sample` 保留精确裁切起点，使显示为两位小数的 TOA 可以对应原有窗口。TOA 必须位于该窗口内。`raw_start_mjd` 要求选定场次的起点误差小于 1 ms。`raw_access` 记录已验证的读取账号，供处理人员安排访问。额外的来源列保留在表中，裁切程序忽略这些列。

`output_start_mjd` 为合并场次指定统一输出时间原点。输出文件名和 `start_sample` 使用该原点，`file_mjd` 保留物理采样时间。JSON 的 `observations` 保存每个原始场次的真实起点；原始采样号可由时间原点之差和 H5 的 `start_sample` 推导。这组字段支持 FRB20201124A 现有的同日合并目录。

`--dry-run` 检查表格分组和原始文件列表，检查过程只读取输入。

### 运行

```bash
python batch_processing/batch_cut_burst_data.py \
  --burst-txt /path/to/catalogs/FRBXXXX_Burst.txt \
  --output-root /path/to/after_runs/cut/FRBXXXX \
  --save-frb-name FRBXXXX \
  --segment-length 65536 \
  --workers 8
```

`--segment-length` 是表中省略窗口长度时采用的样本数，默认值为 `65536`。脚本按原始路径、日期、beam、DM、场次选择、输出日期和窗口长度分组，复制该 beam 的第一个匹配 FITS 作为定标参考，并为每个 TOA 调用 `after.cut_burst_data` 的裁切函数。

典型输出：

```text
<output-root>/
  <date>/
    *_0001.fits
    *.h5
    obs_info.json
```

H5 已经存在的切片会跳过。`--overwrite` 在开始重建前，对每个选定 source/output-date/beam 统一清理一次 H5，并刷新复制的定标 FITS。清理范围包含选定 TOA 之外的已有切片。

`obs_info.json` 汇总日期目录中全部 cut H5 的逐 burst 元数据和观测曝光。字段定义见[观测摘要契约](../README.zh-CN.md#观测摘要)。

### 一张表含多个源

一张事件表里有多个源时加 `--by-source`：每个源输出到 `<output-root>/<name>/<date>/`，文件名用 `name` 列。`--only-source` 和 `--only-date` 只处理指定的行，两者都可以重复给出。先用 `--dry-run` 检查分组：

```bash
python batch_processing/batch_cut_burst_data.py \
  --burst-txt /path/to/catalogs/Selected_LongPeriod_Burst.txt \
  --output-root /path/to/after_runs/long_period_cut \
  --by-source \
  --only-source FRBXXXX \
  --only-date YYYYMMDD \
  --workers 8 \
  --dry-run
```

## 2. 批量流量与偏振定标

### 输入布局

```text
<root-dir>/
  <FRB>/
    <date>/
      *.h5
      *_0001.fits
```

定标 source 表为空白字符分隔的四列：

```text
FRB_name DM RA DEC
```

RA/DEC 可以使用冒号格式或 Astropy 可识别的带单位格式。源表 DM 用作源信息，定标读取各 cut H5 自身的 DM。每个 beam 都需要输入日期目录中匹配的 `Mxx..._0001.fits`；缺失文件会停止批处理准备。

可选的 `date_start date_end` 两列给出包含边界日期的 `YYYYMMDD` 范围，`-` 表示开放边界。第七列 `target_time_reso_ms` 记录保存后的时间分辨率。同一 FRB 可以按时期写多行；同日存在不同 DM 时，程序依据 cut H5 中的 DM 选行。同一 DM 的日期范围重叠会在运行前报错。分段输出日期使用前八位匹配。显式指定的 `--down-time`、`--target-time-reso-ms` 或 `--time-crop-samples` 优先于表中的时间分辨率。必填参数 `--dm-file` 明确指定本次运行使用的源表。观测输入表在发布代码之外维护。

对于 `YYYYMMDD_1`、`YYYYMMDD_2` 这类同日分段，噪声管折叠验证失败后，会依次尝试同日其他分段的同波束文件。全部候选验证失败时停止该组。实际采用的文件记录在 H5 的 `cal_fits` 属性中。

`NPOL=2` 使用 AA/BB 做流量定标，并跳过依赖交叉项的诊断。`NPOL=4` 支持完整噪声管诊断和偏振定标。

噪声管周期需要显式指定：默认是 `--noise-period-s 0.2`；应传入观测采用的名义设置，例如 `0.1`、`0.4`、`1` 或 `2`。折叠要求每周期至少覆盖两个采样点，定标 FITS 至少包含一个完整周期。用户只需提供总周期，折叠轮廓会自动识别 On/Off 相位、持续时间和占空比。所用名义周期写入 H5 的 `noise_period_s` 属性。

### 运行

```bash
python batch_processing/batch_calibration.py \
  --root-dir /path/to/after_runs/cut \
  --cal-root /path/to/after_runs/calibrated \
  --dm-file /path/to/catalogs/h5_calibration_dm_file.txt \
  --cal-npz highcal_20201014_psr_tny.npz \
  --noise-period-s 0.2 \
  --workers 8
```

只处理指定 source：

```bash
python batch_processing/batch_calibration.py \
  --root-dir /path/to/after_runs/cut \
  --cal-root /path/to/after_runs/calibrated \
  --dm-file /path/to/catalogs/h5_calibration_dm_file.txt \
  --cal-npz highcal_20201014_psr_tny.npz \
  --only FRBXXXX FRBYYYY \
  --workers 8
```

保存分辨率：

- 省略 `--down-time`、`--down-freq`：自动选择适合检查和画图的分辨率；
- `--down-time 1`：保留原始时间分辨率；
- `--down-freq 1`：保留原始频率通道；
- `--time-crop-samples 512`：先围绕输入时间轴中心裁出 512 个原始采样点；未显式指定 `--down-time` 时会自动使用 1，且 JPG 直接按保存分辨率重画。
- `--target-time-reso-ms 0.786432 --output-time-samples 512`：先对完整输入做定标，再按每个文件的原始分辨率自动计算整数时间下采样倍率，最后从下采样结果的中心裁出 512 点。`--target-time-reso-ms` 不能与 `--down-time` 并用，`--output-time-samples` 不能与 `--time-crop-samples` 并用。

批处理默认启用 FFT RFI；传入 `--no-rfi-fft` 可改用熵方法。

输出布局：

```text
<cal-root>/<FRB>/<date>/
  *_cal.h5
  *.jpg
```

已有的 `*_cal.h5` 会跳过，`--overwrite` 重新定标。保存的属性和重新定标之后要做的事见[定标 H5 数据契约](../README.zh-CN.md#定标-h5)。比较不同定标或降采样设置时，使用独立的 `--cal-root`。

## 输出交接

定标完成后，按[主 README 的快速开始](../README.zh-CN.md#快速开始)继续执行“检测并复核 burst 区域”和“分析物理量”。两个入口都会递归查找 `*_cal.h5`，因此 `--cal-dir` 可以直接使用批处理 `<cal-root>`。测量流量、fluence、DM、RM 和偏振前，先复核或修正 H5 `attrs["bursts"]` 中的候选区域。
