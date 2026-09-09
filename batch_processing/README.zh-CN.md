# AFTER 批处理工具

[English](README.md)

`batch_processing/` 提供五个批处理入口，用于按已确认事件裁切数据、重建或转换旧 FITS，以及定标 cut H5，供后续检测和测量使用。

本文所有命令都假设当前目录是 AFTER 仓库根目录。安装依赖和完整科学流程见 [`../README.zh-CN.md`](../README.zh-CN.md)。

## 入口选择

| 任务 | 入口 | 适用情况 |
|---|---|---|
| 根据 `*_Burst.txt` 批量裁切 | `batch_cut_burst_data.py` | 标准行使用统一窗口；扩展表头可指定逐行窗口和原始场次。 |
| 裁切长周期或需要逐事件窗口长度的候选 | `batch_cut_selected_long_period.py` | 每行单独指定 `segment_length`，并可按 source/date 筛选。 |
| 重建旧版 burst FITS | `cut_burst_fits.py` | 经核查的重建清单和原始观测提供重建所需输入。 |
| 把旧版 burst FITS 转成当前 H5 | `fits_to_h5.py` | 已有 cut FITS 提供待转换的 burst 数据。 |
| 批量定标 cut H5 | `batch_calibration.py` | 生成 Stokes I/Q/U/V、RFI mask 和 `*_cal.h5`。 |

先查看目标入口的完整参数：

```bash
python batch_processing/batch_cut_burst_data.py --help
python batch_processing/batch_cut_selected_long_period.py --help
python batch_processing/cut_burst_fits.py --help
python batch_processing/fits_to_h5.py --help
python batch_processing/batch_calibration.py --help
```

## 1. 从标准事件表批量裁切

### 输入表

`batch_cut_burst_data.py` 读取空白字符分隔的 `*_Burst.txt`。首行可以是表头；每个数据行至少包含七列：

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

前七列之后可通过表头指定 `segment_length`、`output_date`、`raw_prefix`、`raw_first_index`、`raw_last_index`、`start_sample`、`raw_start_mjd`、`output_start_mjd` 和 `raw_access`。逐行 `segment_length` 优先于命令行默认值。`output_date` 支持 `YYYYMMDD` 和 `YYYYMMDD_N`。`raw_prefix` 选择一个场次，文件编号上下界限定连续的 FITS 序列。脚本支持普通 FITS 和 `.xz`、`.gz`、`.bz2` 压缩文件；同一文件同时有普通版和压缩版时优先读取普通版。复制出的定标 `_0001.fits` 为解压后的文件。

`start_sample` 保留精确裁切起点，使显示为两位小数的 TOA 可以对应原有窗口。TOA 必须位于该窗口内。`raw_start_mjd` 要求选定场次的起点误差小于 1 ms。`raw_access` 记录已验证的读取账号，供处理人员安排访问。额外的来源列保留在表中，裁切程序忽略这些列。

`output_start_mjd` 为合并场次指定统一输出时间原点。输出文件名和 `start_sample` 使用该原点，`file_mjd` 保留物理采样时间。JSON 的 `observations` 保存每个原始场次的真实起点；原始采样号可由时间原点之差和 H5 的 `start_sample` 推导。这组字段支持 FRB20201124A 现有的同日合并目录。

login01 的完整输入位于 `/path/to/workspace/`，每个源有一份 `<FRB>_Burst.txt`，全部源共用一份 `h5_calibration_dm_file.txt`。表中逐行保存原始场次和精确窗口。`--dry-run` 检查表格分组和原始文件列表，检查过程只读取输入。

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

已有切片经 `cut_signature` 核对一致后复用；原始数据或裁切设置变化时自动重建。`--overwrite` 在开始重建前，对每个选定 source/output-date/beam 统一清理一次 H5，并刷新复制的定标 FITS。清理范围包含选定 TOA 之外的已有切片。

`obs_info.json` 汇总日期目录中全部 cut H5 的逐 burst 元数据和观测曝光。字段定义见[观测摘要契约](../README.zh-CN.md#观测摘要)。

## 2. 裁切逐事件长窗口

`batch_cut_selected_long_period.py` 适用于不同候选需要不同窗口长度的情况。最小输入格式是在标准七列之后增加 `segment_length`：

```text
base project name date beam dm time segment_length [selected_images] [note]
```

`selected_images` 和 `note` 是可选的来源记录，不参与裁切计算。脚本还兼容包含额外时间范围列的旧版扩展表。

先用 dry-run 检查路径、分组和筛选结果：

```bash
python batch_processing/batch_cut_selected_long_period.py \
  --plan-txt /path/to/catalogs/Selected_LongPeriod_Burst.txt \
  --output-root /path/to/after_runs/long_period_cut \
  --workers 8 \
  --dry-run
```

确认后去掉 `--dry-run`。可以重复传入筛选参数：

```bash
python batch_processing/batch_cut_selected_long_period.py \
  --plan-txt /path/to/catalogs/Selected_LongPeriod_Burst.txt \
  --output-root /path/to/after_runs/long_period_cut \
  --only-source FRBXXXX \
  --only-date YYYYMMDD \
  --workers 8
```

输出布局：

```text
<output-root>/<source>/<date>/
  *_0001.fits
  *.h5
  obs_info.json
```

已有切片使用与标准批量裁切相同的 `cut_signature` 复用检查。`--overwrite` 先清理每个所选 source/date/beam 的匹配 H5，范围包含所选 TOA 之外的切片，再重建请求的行。使用该选项前，通过 `--dry-run` 核对所选分组。

## 3. 重建或转换旧版 burst FITS

如果旧 cut FITS 已删除，但保留了精确重建所需的索引，可以用 `cut_burst_fits.py` 从原始观测重新生成。先运行 `--dry-run`；它只检查清单、冻结的原始文件顺序和未压缩 FITS 是否齐全，不写 burst 数据：

```bash
python batch_processing/cut_burst_fits.py \
  --burst-txt /path/to/catalogs/FRBXXXX_legacy_fits_rebuild.txt \
  --raw-root /path/to/raw-root \
  --output-root /path/to/rebuilt-fits \
  --dry-run
```

逐项确认输出的目录和分组后再去掉 `--dry-run`。默认情况下，任何 `rebuild_status` 不以 `ready` 开头的记录都会停止任务；只有核查过不能精确重建的原因后才应使用 `--skip-blocked`。该脚本只写消色散后的 burst FITS，不做定标。

`fits_to_h5.py` 将已有旧版 burst cut FITS 转换为当前 H5 schema。预期输入布局为：

```text
<legacy-root>/
  <FRB>/
    <date>/
      *_0001.fits
      <FRB>-<date>-Mxx-<fits-number>-<start-sample>.fits
```

`--catalog-dir` 下应放置匹配的 `<FRB>_Burst.txt`。通常使用上一节的标准七列格式；同时兼容旧版六列 `name beam project dm date time` 格式。日期目录和文件名既可以使用 `YYYYMMDD`，也可以使用 `YYYYMMDD_1` 这类同日分段形式。脚本用目录名、日期、beam、文件编号和起始样本匹配 catalog metadata。

```bash
python batch_processing/fits_to_h5.py \
  --observations-root /path/to/observation_metadata \
  --asd-root /path/to/legacy_burst_data \
  --output-root /path/to/after_runs/cut \
  --catalog-dir /path/to/catalogs \
  --workers 16
```

只转换指定 source：

```bash
python batch_processing/fits_to_h5.py \
  --observations-root /path/to/observation_metadata \
  --asd-root /path/to/legacy_burst_data \
  --output-root /path/to/after_runs/cut \
  --catalog-dir /path/to/catalogs \
  --only FRBXXXX FRBYYYY
```

脚本复制 `_0001.fits` 定标文件，将旧 burst FITS 写成当前 cut H5，并在每个日期目录生成 `obs_info.json`。`--dry-run` 提供只读范围检查，`--overwrite` 替换已有转换结果。必填参数 `--asd-root` 显式选择待扫描的 FITS 目录。`--observations-root` 提供当前格式的 `<source>/<date>/obs_info.json` 场次记录。转换要求七列裁切表中的匹配条目，TOA 和 DM 直接取自该条目。

## 4. 批量流量与偏振定标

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

可选的 `date_start date_end` 两列给出包含边界日期的 `YYYYMMDD` 范围，`-` 表示开放边界。第七列 `target_time_reso_ms` 记录保存后的时间分辨率。同一 FRB 可以按时期写多行；同日存在不同 DM 时，程序依据 cut H5 中的 DM 选行。同一 DM 的日期范围重叠会在运行前报错。分段输出日期使用前八位匹配。显式指定的 `--down-time`、`--target-time-reso-ms` 或 `--time-crop-samples` 优先于表中的时间分辨率。默认源表为 `batch_processing/h5_calibration_dm_file.txt`；`--dm-file` 可显式指定其他源表。

对于 `YYYYMMDD_1`、`YYYYMMDD_2` 这类同日分段，噪声管折叠验证失败后，会依次尝试同日其他分段的同波束文件。全部候选验证失败时停止该组。实际采用的文件记录在各 H5 的 `calibration_inputs` 中。

`NPOL=2` 使用 AA/BB 做流量定标，并跳过依赖交叉项的诊断。`NPOL=4` 支持完整噪声管诊断和偏振定标。

噪声管周期需要显式指定：默认是 `--noise-period-s 0.2`；应传入观测采用的名义设置，例如 `0.1`、`0.4`、`1` 或 `2`。折叠要求每周期至少覆盖两个采样点，定标 FITS 至少包含一个完整周期。用户只需提供总周期，折叠轮廓会自动识别 On/Off 相位、持续时间和占空比。所用名义周期写入 H5 的 `calibration_inputs.noise_period_s`。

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

每个 H5 用 `beam` 保存波束，用 `calibration_inputs` 保存输入文件、噪声管周期和处理配置。复用签名和标注失效规则见[定标 H5 数据契约](../README.zh-CN.md#定标-h5)。比较不同定标或降采样设置时，使用独立的 `--cal-root`。

## 输出交接

定标完成后，按[主 README 的快速开始](../README.zh-CN.md#快速开始)继续执行“检测并复核 burst 区域”和“分析物理量”。两个入口都会递归查找 `*_cal.h5`，因此 `--cal-dir` 可以直接使用批处理 `<cal-root>`。测量流量、fluence、DM、RM 和偏振前，先复核或修正 H5 `attrs["bursts"]` 中的候选区域。
