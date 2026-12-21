<h1 align="center">AFTER</h1>

<div align="center">

**AI-assisted FAST Transient End-to-end Reduction**

从已确认 burst TOA 到可复核的 FAST FRB 定标测量

[![AFTER](https://img.shields.io/badge/FAST%20FRB-AFTER-1f6feb)](https://github.com/SukiYume/AFTER) [![GitHub Stars](https://img.shields.io/github/stars/SukiYume/AFTER.svg?label=Stars&logo=github)](https://github.com/SukiYume/AFTER) [![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/) [![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE) [![Agent Skill](https://img.shields.io/badge/Agent%20Skill-%E5%B7%B2%E5%8C%85%E5%90%AB-2ea44f)](skills/fast-frb-observation-processing/SKILL.md) [![Related](https://img.shields.io/badge/Search-DRAFTS-da282a)](https://github.com/SukiYume/DRAFTS)

[项目概览](#项目概览) · [Agent 一句话安装](#agent-一句话安装) · [安装](#安装) · [处理流程](#after-处理流程) · [快速开始](#快速开始) · [批处理输入](#批处理输入与选项) · [数据契约](#数据契约) · [English](README.md)

</div>

---

## 项目概览

**AFTER** 是一套 **AI-assisted FAST Transient End-to-end Reduction** 工作流，用于 FAST 快速射电暴（FRB）的搜索后处理。观测者或上游搜索程序提供已确认的到达时间（TOA）和观测信息，AFTER 据此生成定标 H5、经过复核的 burst 区域、物理量测量、诊断图，以及可选的 HTML 观测面板。

AFTER 支持批量处理和交互复核，可以从原始 FITS、未定标 H5、定标 H5 或已有分析结果表开始。它与负责搜索瞬变候选的 [DRAFTS](https://github.com/SukiYume/DRAFTS) 衔接。

## Agent 一句话安装

AFTER 自带一份可供 Codex 和其他能够读取仓库的 coding agent 使用的操作协议。把下面这段指令发给 agent：

```text
请按首次用户的方式从 https://github.com/SukiYume/AFTER.git 安装 AFTER。克隆后执行 README 的“安装”和“安装后自检”，安装仓库自带的 fast-frb-observation-processing skill，将 DATA_PROCESSING_ROOT 持久化为仓库根目录的绝对路径，并在处理观测数据前逐项报告自检结果。
```

下一节也提供了手动安装所需的命令。

## 安装

### 前置条件

克隆 AFTER 前需要准备：

- [Git](https://git-scm.com/downloads)；
- 带 `venv` 和 `pip` 的 64 位 [Python](https://www.python.org/downloads/) 3.10 或更高版本；
- 安装期间能够访问 GitHub 和 Python 软件包索引的网络。

AFTER 支持 CPU 运行；只有需要加速 detection 时才需要匹配硬件的 GPU 版 PyTorch。先确认新系统可以执行：

```text
git --version
python3 --version    # Linux/macOS
python --version     # Windows
```

Linux/macOS：

```bash
git clone https://github.com/SukiYume/AFTER.git AFTER
cd AFTER
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

Windows PowerShell：

```powershell
git clone https://github.com/SukiYume/AFTER.git AFTER
cd AFTER
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
```

只使用 CPU 时直接安装全部依赖：

```bash
python -m pip install -r requirements.txt
```

需要 NVIDIA CUDA 或 AMD ROCm 加速时，先在 [PyTorch 官方安装页面](https://pytorch.org/get-started/locally/) 根据操作系统和计算平台生成并执行 `torch`、`torchvision` 安装命令，再执行同一条 requirements 命令。`requirements.txt` 中未限定版本的 `torch` 条目会保留已经选好的硬件版本。

Git clone 包含默认检测模型、噪声管定标参考和 beam gain 表，这些资源作为普通仓库文件随代码下载。

### 安装后自检

```bash
python -c "import numpy, scipy, h5py, astropy, matplotlib, pandas, seaborn, numba, cv2, torch, torchvision, ultralytics; print('dependency imports OK')"
python -c "import torch; device = 'cuda' if torch.cuda.is_available() else 'cpu'; print(f'torch={torch.__version__}, device={device}'); print(torch.rand(1, device=device))"
python -c "from after import DEFAULT_GAIN_CSV, DEFAULT_CAL_NPZ, DEFAULT_DETECTOR_MODEL; paths = (DEFAULT_GAIN_CSV, DEFAULT_CAL_NPZ, DEFAULT_DETECTOR_MODEL); assert all(p.is_file() for p in paths), paths; print('runtime assets OK')"
python -m compileall -q after batch_processing calibration.py cut_burst_data.py
python -c "from calibration import process_one_burst; from cut_burst_data import cut_one_burst; print('compatibility imports OK')"
python batch_processing/batch_cut_burst_data.py --help
python batch_processing/batch_calibration.py --help
python -m after.burst_detect --help
python -m after.burst_analysis --help
python -m after.burst_sync_rm --help
python -m after.burst_dashboard --help
```

### 安装 Agent skill

遵循 `~/.agents/skills` 目录约定的 coding agent（如 Codex、Antigravity 等）会自动发现该目录下的用户级 skill。从 AFTER 仓库根目录复制完整 skill 文件夹，其中包含参考文档、辅助脚本和 agent 配置。

Bash：

```bash
mkdir -p "$HOME/.agents/skills"
cp -R skills/fast-frb-observation-processing "$HOME/.agents/skills/"
export DATA_PROCESSING_ROOT="$(pwd -P)"
test -f "$HOME/.agents/skills/fast-frb-observation-processing/SKILL.md"
test -f "$HOME/.agents/skills/fast-frb-observation-processing/agents/openai.yaml"
```

Windows PowerShell：

```powershell
$afterSkillRoot = Join-Path $HOME ".agents\skills"
New-Item -ItemType Directory -Force $afterSkillRoot | Out-Null
Copy-Item -Recurse -Force .\skills\fast-frb-observation-processing $afterSkillRoot
$afterRepoRoot = (Get-Location).Path
$env:DATA_PROCESSING_ROOT = $afterRepoRoot
[Environment]::SetEnvironmentVariable("DATA_PROCESSING_ROOT", $afterRepoRoot, "User")
Test-Path (Join-Path $afterSkillRoot "fast-frb-observation-processing\SKILL.md")
Test-Path (Join-Path $afterSkillRoot "fast-frb-observation-processing\agents\openai.yaml")
```

Bash 用户可把 `export DATA_PROCESSING_ROOT="/absolute/path/to/AFTER"` 添加到 shell profile，使后续会话也能定位仓库。这个变量帮助 agent 找到 checkout；AFTER 根据自身源码位置解析随仓库提供的资源。

复制完成后，新建会话即可发现已安装的 skill。安装过程中，agent 可以直接读取复制后的 `SKILL.md` 并完成自检。重启应用或 CLI 后，进程会继承刚持久化到操作系统的 `DATA_PROCESSING_ROOT`。

## AFTER 处理流程

```mermaid
flowchart LR
    A["原始 FAST FITS<br/>+ 已确认 TOA / DM"] --> B["裁切<br/>burst-centered H5"]
    B --> C["定标<br/>Stokes I/Q/U/V"]
    C --> D["AI 检测<br/>候选 burst 区域"]
    D --> E{"人工复核"}
    E -->|"接受 / 修正"| F["H5 attrs['bursts']"]
    F --> G["分析<br/>DM / RM / flux / fluence / polarization"]
    G --> H["burst_results.csv<br/>诊断图"]
    H --> I["可选 HTML 面板"]
```

根据已有产物选择起点：

| 起点 | 必需输入 | AFTER 后续动作 |
|---|---|---|
| 原始 FAST FITS | FITS 目录、源名、日期、beam、DM、已确认 TOA 秒数 | 裁切、定标、检测、复核、分析、出表 |
| 未定标 H5 | `.h5`、匹配的 `_0001.fits`、RA/DEC、定标参考 | 定标、检测、复核、分析、出表 |
| 定标 H5 | `*_cal.h5`、检测模型、输出目录 | 检测、复核、分析、出表 |
| 已标注定标 H5 | 带 H5 attr `bursts` 的 `*_cal.h5` | 检查标记、分析、出表、生成面板 |
| 分析结果表 | `burst_results.csv` 和可选诊断图目录 | 生成或刷新观测面板 |

裁切使用观测者确认或上游搜索给出的 TOA 秒数，物理量测量前先复核检测区域。分析阶段读取 H5 `attrs["bursts"]` 中已接受的标注。

## 快速开始

以下命令从仓库根目录执行。处理示例采用 Bash 续行语法；PowerShell 用户可将每条命令写成一行，或使用 PowerShell 续行语法。把 `/path/to/...`、`FRBXXXX` 和 `YYYYMMDD` 替换为实际路径、源名和观测日期。示例按同一个源串联裁切、定标、分析和观测面板。

### 1. 裁切原始 FAST FITS

从 [`batch_processing/Burst.example.txt`](batch_processing/Burst.example.txt) 创建空白字符分隔的 TOA 表：

```text
base project name date beam dm time
```

每行对应的原始数据目录为 `/<base>/<project>/<name>/<date>/`。`time` 是相对观测起点的已确认 TOA 秒数，消色散参考频率为所用频率轴的最高频率。各列的含义、可选的扩展列和一张表含多个源时的用法见[事件表与批量裁切](#事件表与批量裁切)。

```bash
python batch_processing/batch_cut_burst_data.py \
  --burst-txt /path/to/catalogs/FRBXXXX_Burst.txt \
  --output-root /path/to/after_runs/cut/FRBXXXX \
  --save-frb-name FRBXXXX \
  --segment-length 65536 \
  --workers 8
```

产物位于 `<output-root>/<date>/`，包含裁切 H5、定标所需的第一个匹配 beam FITS 和 `obs_info.json`。批处理默认裁切 `65536` 点。处理单次观测时，编辑 `after/cut_burst_data.py` 底部配置区，再运行 `python cut_burst_data.py`；这个入口的默认切片长度为 `4096` 点。

搜索图文件名以 `-<秒数>.jpg` 或 `-<秒数>.png` 结尾时，运行 `python skills/fast-frb-observation-processing/scripts/collect_toas.py <图片目录> <到达时间列表> --tbin <TBIN> --segment-length <采样点数>` 提取保留两位小数的到达时间，并列出相距短于一个切片时长 `segment_length * TBIN` 的相邻到达时间（`49.152 us` 下的 `4096` 点对应 `201.33 ms`）。修改相近的几行（例如围绕一个到达时间合并附近信号，或用 `start_sample` 安排相邻切片位置）后，再运行 `python skills/fast-frb-observation-processing/scripts/collect_toas.py --check <到达时间文件或事件表> --tbin <TBIN> --segment-length <采样点数>` 确认切片之间没有重叠。

### 2. 定标

准备空白字符分隔的源表，列顺序如下。源名应与 `--root-dir` 下的目录名一致。

```text
FRB_name DM RA DEC
```

噪声管周期使用观测采用的名义设置。批处理默认值为 `0.2` 秒，其他 FAST 设置包括 `0.1`、`0.4`、`1` 和 `2` 秒。折叠要求每周期至少覆盖两个采样点，定标 FITS 至少包含一个完整周期。折叠功率轮廓自动识别 On/Off 相位、持续时间和占空比，也支持非 50% 占空比。

```bash
python batch_processing/batch_calibration.py \
  --root-dir /path/to/after_runs/cut \
  --cal-root /path/to/after_runs/calibrated \
  --dm-file /path/to/catalogs/h5_calibration_dm_file.txt \
  --cal-npz highcal_20201014_psr_tny.npz \
  --noise-period-s 0.2 \
  --workers 8
```

输出位于 `<cal-root>/<FRB>/<date>/`。每个 beam 都需要输入日期目录中匹配的 `Mxx..._0001.fits`。默认的保存分辨率适合目视检查。批处理默认启用 FFT RFI，`--no-rfi-fft` 选择熵方法。保留原始分辨率和裁剪时间轴的选项、源表的可选列以及同日分段的回退见[源表与批量定标](#源表与批量定标)。

处理单次观测时，编辑 `after/calibration.py` 中的 `BURST_DIR`、`OUTPUT_DIR`、RA/DEC、`NOISE_PERIOD_S`、分辨率和进程数，再运行 `python calibration.py`。

`NPOL=2` 使用 AA/BB 完成 Stokes-I 定标、检测、流量、fluence 和 DM 分析，RM 与偏振状态记为 `unavailable`。`NPOL=4` 支持完整 I/Q/U/V 定标和偏振分析。存储与复用规则见[定标 H5 数据契约](#定标-h5)。

### 3. 检测并复核 burst 区域

运行半自动检测（CLI 默认模式），交互查看 YOLO 候选框并直接确认或重画 burst 区域：

```bash
python -m after.burst_detect --mode semi-auto --cal-dir /path/to/after_runs/calibrated/FRBXXXX/YYYYMMDD --model-path models/best_model_yolo11n_ema.pth --output-dir /path/to/after_runs/detections/FRBXXXX/YYYYMMDD
```

需要无人值守自动检测时改用 `--mode auto`（完成后检查 `plots/*_det.png`），纯手工标注用 `--mode manual`。后续只需修正部分文件时，用 `skills/fast-frb-observation-processing/scripts/drop_detection_keys.py` 删掉 `detections.json` 中对应的键，再用上面的 `semi-auto` 命令重跑即可。

复核窗口中，`Enter`（或关闭窗口）接受当前框，鼠标左键拖拽重画（首次拖拽会清除模型框），右键撤销最近一框，`x` 记录明确的空 burst 列表，`q` 或 `Esc` 保存已完成进度并将当前文件留为待处理状态。H5 同目录中的配套 quicklook JPG 会作为只读参考面板显示（如 `name_cal.h5` 对应 `name.jpg`）。标注、RFI 掩码与续跑规则见[检测记录](#检测记录)。

### 4. 分析物理量

按观测设置搜索范围。`--dm-range 5` 表示以 H5 中的参考 DM 为中心搜索 ±5 pc cm⁻³，步长由 `--dm-step` 指定。RM 边界的单位为 rad m⁻²，网格步长根据有效波长平方覆盖自动计算。

```bash
python -m after.burst_analysis \
  --cal-dir /path/to/after_runs/calibrated/FRBXXXX/YYYYMMDD \
  --output-dir /path/to/after_runs/analysis/FRBXXXX/YYYYMMDD \
  --dm-range 5 \
  --dm-step 0.1 \
  --rm-min -1000 \
  --rm-max 1000 \
  --seed 42
```

输出目录包含 `burst_results.csv`、`analysis_manifest.json` 和诊断图。CSV 记录 TOA、峰值流量、fluence、等效宽度、高斯拟合宽度、带宽、SNR、DM、RM，以及线偏振度和圆偏振度。PA 轮廓保存在偏振诊断图中。每行 CSV 同时记录 bootstrap seed、采样次数和测量状态，字段说明见[分析 CSV](#分析-csv)。

检测与分析都会递归扫描 `--cal-dir`，默认输出分别为 `<cal-dir>/detections` 和 `<cal-dir>/analysis`。示例显式设置输出目录，使下一步面板使用同一份分析结果。每次观测或参数对比使用独立输出目录。

### 5. 生成观测面板

源名、日期和参考 DM 应与分析的观测一致；下方的 `539` 是示例 DM。

```bash
python -m after.burst_dashboard \
  --csv /path/to/after_runs/analysis/FRBXXXX/YYYYMMDD/burst_results.csv \
  --output /path/to/after_runs/analysis/FRBXXXX/YYYYMMDD/burst_dashboard.html \
  --analysis-dir /path/to/after_runs/analysis/FRBXXXX/YYYYMMDD \
  --source FRBXXXX \
  --date YYYYMMDD \
  --reference-dm 539 \
  --top-n 10
```

单文件 HTML 可本地打开，也可打印为 PDF。图表内嵌，Google Fonts 联网加载，并配置本地字体回退。图中需要中文标签时，安装 Noto Sans SC 等本地 CJK 字体；Matplotlib 使用系统字体渲染这些图。

面板优先采用 `rm_status="detected"`。缺少状态列时按 `rm_contrast >= 1.8` 判断。仅当旧表同时缺少这两列时，才用 `rm_significance` 和 `--rm-significance-threshold`（默认 5）筛选。明细表展示已有的对比度和显著性。

### 可选：搜索共同 RM

`after.burst_sync_rm` 合并已标注四路定标 H5 中选定的时间采样点。运行时使用尚未创建的输出目录，并根据科学问题设置 RM 边界，整个范围盲搜。输入包含嵌套观测目录时增加 `--recursive`。

```bash
python -m after.burst_sync_rm \
  --cal-dir /path/to/after_runs/calibrated/FRBXXXX/YYYYMMDD \
  --output-dir /path/to/after_runs/joint_rm/FRBXXXX/YYYYMMDD \
  --rm-min -1000 \
  --rm-max 1000 \
  --n-null 1000
```

统计量、采样选择与经验误报检验见[共同 RM 测量](#共同-rm-测量)。

## 批处理输入与选项

本节补充快速开始第 1、2 步的细节：`batch_cut_burst_data.py` 的事件表和选项，`batch_calibration.py` 的源表和选项。

### 事件表与批量裁切

`batch_cut_burst_data.py` 读取空白字符分隔的 `*_Burst.txt`。首行可以是表头，表头也可以写成注释行（`# base project ...`）；每个数据行至少包含七列：

| 列 | 含义 |
|---|---|
| `base` | 原始数据根的第一段路径，不含开头 `/`。 |
| `project` | 项目目录名。 |
| `name` | 原始观测 source 目录名。 |
| `date` | 观测日期目录，通常为 `YYYYMMDD`。 |
| `beam` | FAST beam 编号，例如 `1` 表示 `M01`。 |
| `dm` | 用于裁切边界和 metadata 的 DM。 |
| `time` | 相对选定原始场次起点的已确认 TOA，单位为秒。 |

`time` 来自观测者或上游搜索结果。原始数据目录的写法 `/<base>/<project>/<name>/<date>/` 适用于 POSIX 观测数据归档。

前七列之后的列由表头声明，可以有 `segment_length`、`output_date`、`raw_prefix`、`raw_first_index`、`raw_last_index`、`start_sample`、`raw_start_mjd`、`output_start_mjd` 和 `raw_access`。逐行 `segment_length` 优先于命令行默认值。`output_date` 支持 `YYYYMMDD` 和 `YYYYMMDD_N`。`raw_prefix` 选择一个场次，文件编号上下界限定连续的 FITS 序列。脚本支持普通 FITS 和 `.xz`、`.gz`、`.bz2` 压缩文件；同一文件同时有普通版和压缩版时优先读取普通版。复制出的定标 `_0001.fits` 为解压后的文件。

`start_sample` 给出精确的裁切起点，用于不以到达时间为中心的切片，例如把两个相近的信号放进首尾相接的两个切片，或者让取整后的 TOA 对应原有窗口。TOA 必须位于该窗口内。`raw_start_mjd` 要求选定场次的起点误差小于 1 ms。`raw_access` 记录已验证的读取账号，供处理人员安排访问。额外的来源列保留在表中，裁切程序忽略这些列。

`output_start_mjd` 为合并场次指定统一输出时间原点。输出文件名和 `start_sample` 使用该原点，`file_mjd` 保留物理采样时间。JSON 的 `observations` 保存每个原始场次的真实起点；原始采样号可由时间原点之差和 H5 的 `start_sample` 推导。这组字段支持 FRB20201124A 现有的同日合并目录。

`--segment-length` 给出表中没有 `segment_length` 的行使用的窗口长度。脚本按原始路径、日期、beam、DM、场次选择、输出日期和窗口长度分组，复制该 beam 的第一个匹配 FITS 作为定标参考，再逐个 TOA 裁切。`--dry-run` 检查表格分组和原始文件列表，检查过程只读取输入。

H5 已经存在的切片会跳过。`--overwrite` 在开始重建前，对每个选定 source/output-date/beam 统一清理一次 H5，并刷新复制的定标 FITS。清理范围包含选定 TOA 之外的已有切片。`obs_info.json` 的字段见[观测摘要](#观测摘要)。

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

### 源表与批量定标

`batch_calibration.py` 的输入目录按源和日期组织，切片 H5 和同波束的定标 FITS 放在一起：

```text
<root-dir>/
  <FRB>/
    <date>/
      *.h5
      *_0001.fits
```

源表由 `--dm-file` 指定，每行至少四列 `FRB_name DM RA DEC`。RA/DEC 可以使用冒号格式或 Astropy 可识别的带单位格式。源表 DM 用作源信息，定标读取各 cut H5 自身的 DM。输入日期目录里缺少同波束的 `_0001.fits` 时，批处理在准备阶段停止。

可选的 `date_start date_end` 两列给出包含边界日期的 `YYYYMMDD` 范围，`-` 表示开放边界。第七列 `target_time_reso_ms` 记录保存后的时间分辨率。同一 FRB 可以按时期写多行；同日存在不同 DM 时，程序依据 cut H5 中的 DM 选行。同一 DM 的日期范围重叠会在运行前报错。分段输出日期使用前八位匹配。显式指定的 `--down-time`、`--target-time-reso-ms` 或 `--time-crop-samples` 优先于表中的时间分辨率。观测输入表在发布代码之外维护。

对于 `YYYYMMDD_1`、`YYYYMMDD_2` 这类同日分段，噪声管折叠验证失败后，会依次尝试同日其他分段的同波束文件。全部候选验证失败时停止该组。实际采用的文件记录在 H5 的 `cal_fits` 属性中。

`--only FRBXXXX FRBYYYY` 只处理指定的源。保存分辨率有以下选择：

- 省略 `--down-time`、`--down-freq`：自动选择适合检查和画图的分辨率；
- `--down-time 1`：保留原始时间分辨率；
- `--down-freq 1`：保留原始频率通道；
- `--time-crop-samples 512`：先围绕输入时间轴中心裁出 512 个原始采样点；未显式指定 `--down-time` 时会自动使用 1，且 JPG 直接按保存分辨率重画；
- `--target-time-reso-ms 0.786432 --output-time-samples 512`：先对完整输入做定标，再按每个文件的原始分辨率自动计算整数时间下采样倍率，最后从下采样结果的中心裁出 512 点。`--target-time-reso-ms` 不能与 `--down-time` 并用，`--output-time-samples` 不能与 `--time-crop-samples` 并用。

每个切片得到一个 `*_cal.h5` 和一张快视图 `*.jpg`。四路数据的每个定标 FITS 另有一张噪声管诊断图；两路数据（`NPOL=2`）只有 AA/BB，不画这张图。重跑规则见[定标 H5](#定标-h5)。

## 数据契约

### 未定标 H5

```text
data: (nsamp, npol, nchan)
freq: (nchan,), MHz
attrs: start_sample, file_mjd, toa_sec, time_reso, npol, nchan,
       segment_length, obs_start_mjd, beam, dm
```

切片延伸到观测起点之前时，`start_sample` 保留负值；文件名使用 `n` 加九位绝对值，例如 `n000000002`。

### 观测摘要

每个日期目录的 `obs_info.json` 固定包含 `source_name`、`observation_date`、`obs_start_mjd`、`obs_duration_sec`、`observations` 和 `bursts` 六个顶层字段。

`observations` 保存逐场次的波束、原始起点、曝光时长及估算方法、原始文件位置和首尾采样数。曝光由所选 FITS 的采样数估算，中间文件按首文件长度计算，末文件使用实际长度。顶层 `obs_duration_sec` 计算各场次时间区间的并集，同时观测的多个波束计时一次。

`bursts` 每条仅包含 `file` 和相对顶层 `obs_start_mjd` 的 `toa_sec`。每个切片的 beam、DM、形状和分辨率保存在 H5 中。`write_obs_info_json(output_dir, observations, source_name, observation_date)` 使用调用者提供的完整场次记录和当前 H5 生成新 JSON。批处理在全部分组完成后统一写入各日期的摘要。

### 定标 H5

```text
data:        (4, nsamp, nchan), Stokes I/Q/U/V, Jy
freq:        (nchan,), MHz
rfi_mask:    (nsamp, nchan), bool
rfi_channel: (nchan,), bool
gain:        (nchan,), K/Jy
gain_err:    (nchan,), K/Jy
attrs: file_mjd, obs_start_mjd, start_sample, toa_sec,
       time_reso_raw, time_reso, down_time, down_freq,
       plot_down_time, plot_down_freq, nchan_raw, nsamp_raw, nchan, nsamp,
       dm, beam, npol, ra, dec, rfi_fraction,
       rfi_fft, cal_fits, cal_npz, noise_period_s
```

`cal_fits` 和 `cal_npz` 记录实际使用的定标 FITS 和 Tcal 表，`noise_period_s` 记录噪声管的名义周期，`rfi_fft` 记录 RFI 方法。裁剪模式保存相应的源坐标和裁剪位置。读取程序直接使用当前格式规定的 H5 属性。

数据集保存四个平面，`npol` 记录原始观测产品数。`npol=2` 时，Stokes I 是有效科学产品，Q 平面保存两路功率差，U/V 为零值占位。RM 和偏振测量要求 `npol=4`，此时 I/Q/U/V 均参与分析。

重跑时，已有的 `*_cal.h5` 保持原样并跳过。批量定标加 `--overwrite`，或在单次观测的配置里把 `OVERWRITE` 设为 `True`，会重新定标。新生成的文件里没有标注，随后重新检测、复核和分析。比较不同的定标设置时使用独立的输出目录。

### 检测记录

H5 `attrs["bursts"]` 保存已接受区域的 JSON 列表，每个区域对象包含下列字段。空列表表示复核完成且无 burst。

```json
{
  "time_start": 120,
  "time_end": 180,
  "freq_start": 40,
  "freq_end": 500,
  "confidence": 0.82
}
```

检测输出目录还包含以相对 `--cal-dir` 路径为键的 `detections.json`，以及 `plots/*_det.png`。

自动和半自动模式使用定标后的 Stokes I 推理一次。置信度过滤后，`--max-horizontal-aspect` 移除过宽的横向框，默认阈值为 `3`；正面积重叠的多个框保留面积最大的区域。确认标注后，非 burst 样本用于重算四路输入的 Stokes-I/V RFI 并集或两路输入的 Stokes-I 掩码。检测阶段将结果写入 `burst_rfi_*`，并生成最终的掩码残差图。

续跑以 `detections.json` 为准：相对路径已有记录的文件直接跳过，空的 burst 列表也算复核过。要重新处理某个文件（例如修正标注，或它的定标 H5 重新生成之后），删掉它的键后重跑。

### 分析 CSV

流量性质、DM 和偏振测量都带显式状态：

```text
properties_status, properties_error_reason, valid_channel_count, noise_sample_count
dm, dm_err, dm_status, dm_error_reason
rm, rm_err, rm_status, rm_error_reason, pol_status, pol_error_reason
rm_search_min, rm_search_max, rm_contrast, rm_contrast_threshold, rm_significance
```

流量性质要求标注频带有有效通道、至少两个有限背景样本、正的背景方差和有限的爆发时间轮廓。无效数据保留结果行，`properties_status` 为 `invalid`，测量值为 NaN，同时记录原因并跳过该区域的 DM/偏振搜索。计算完成使用 `ok`，异常使用 `failed`，两路产品的偏振使用 `unavailable`。每项测量分别保留自身状态。

单爆发 RM 检出采用竞争峰对比度 `rm_contrast = (L1 - mean(L2, L3, L4)) / σ_L`。L1 是线偏振度曲线的最大值，`σ_L = 1.4826 × MAD(L)` 由整条曲线计算。L2–L4 取与主峰的 RM 距离至少为一个 RMSF 半高宽的三个最高局部峰，竞争峰之间不限距离。局部峰须高于左邻点且大于等于右邻点，端点只与已有邻点比较。辅助显著性为 `rm_significance = (L1 - median(L)) / σ_L`。

AFTER 先在粗网格上定位主峰并计算对比度和显著性，再在主峰 ±1 个粗网格步长内用 201 个等距点组成的局部细网格精化主峰 RM。细网格范围受搜索上下界限制。

当 `rm_contrast >= rm_contrast_threshold`（1.8）时计算 `rm_err`。达标峰距任一搜索边界不超过半个网格步长时，`rm_status` 记为 `boundary_peak`，需要复核搜索范围。其余达标峰在 `rm_err` 有限且大于零时记为 `detected`。对比度低于阈值时记为 `not_detected`，误差为 NaN。竞争峰不足三个、MAD 为零或对比度为非有限值时记为 `invalid`。`pol_status="ok"` 表示偏振计算已完成。

单爆发 RM 的形式 1σ 误差为 `rm_err = rm_rmsf_fwhm / (2 × S/N_L)`，单位为 rad m⁻²。按最优 RM 退旋后，`S/N_L = sum(L_debiased[burst_mask]) / (sigma_p × sqrt(N))`，N 为时间门内的采样点数。频率平均后的 Q、U 轮廓在脉冲外的标准差给出 `sigma_p = sqrt((sigma_Q² + sigma_U²) / 2)`。去偏 L 和 `sigma_p` 均按同一 Stokes I 峰值归一化。

分析按 Stokes 和频率通道分别估计随时间变化的背景。高斯加权均值只使用有限的非 burst 样本，并以线性插值跨越 burst 区间。默认高斯 σ 为文件总时长的 5%；`--baseline-smooth-fraction 0` 使用非 burst 常数均值。`baseline_profile.csv` 保存 Stokes-I 背景和残差轮廓，清单记录方法及平滑比例。噪声和 RFI 强度估计保留鲁棒的 median/MAD 统计。

分析阶段对四路输入使用 I/Q/U/V 检查 RFI，两路输入使用 I。已有、重算和局部鲁棒统计得到的坏通道取并集，形成默认的通道级掩码；`--rfi-pixel-mask` 增加逐像素掩码。流量和 fluence 使用完整接受时间窗与有效 burst 频带。单 burst RM 和偏振使用检测框内平滑 Stokes-I 轮廓同时高于框内峰值 0.2 倍（`--rm-peak-fraction`）和 3 倍噪声（`--rm-min-time-snr`）的时间样本；没有样本过线时只保留峰值样本。另可进一步限制 RM 频率范围。

`analysis_manifest.json` 记录运行状态、参数、分析过的文件、数量和结果状态。新一轮分析启动时，该输出目录的旧 CSV 失效。所有 H5 都已接受空标注时，输出只有表头的 CSV，清单状态为 `no_bursts`；缺少标注时记录运行失败。面板检查清单的状态，并为零结果或无效测量显示明确摘要。

### 共同 RM 测量

`after.burst_sync_rm` 读取 H5 `attrs["bursts"]`，应用通道级 RFI 掩码，叠加一种与 PA 无关的统计量 `time_pa_power`：每个入选时间采样的法拉第功率 `|F(RM)|^2` 除以所在 burst 单个采样的脉冲外 Q/U 噪声方差，再对采样和 burst 求和。

时间采样只按 Stokes I 选取，规则与单 burst 分析相同：检测框内平滑轮廓达到 `--min-time-snr`（默认 7）的采样入选，峰值低于 `--min-peak-snr`（默认 7）的 burst 不参与。

每次 off-pulse 试验为每个 burst 抽取同样数量的采样，构造同一统计量，并记录整个 RM 范围内的最大鲁棒 z，因此经验 `p = (超过次数 + 1) / (试验次数 + 1)` 已计入搜索范围。`p <= 0.05` 时状态为 `detected`，峰值落在范围边界时为 `boundary_peak`；其余为 `not_detected`（`--n-null 0` 时为 `null_not_run`）。每次运行输出 `burst_sync_rm.png`、`summary.json`、`curves.npz` 和 `selected_bursts.csv`；没有合格 burst 时只写状态为 `no_eligible_components` 的 `summary.json`。在内存中预处理数据的脚本通过 `load_file_components`、`stack_search` 和 `write_plot` 调用同样的步骤。

## 仓库结构

| 路径 | 用途 |
|---|---|
| [`after/`](after/) | 裁切、定标、检测、测量和面板模块，通过 `python -m after.<模块>` 运行。 |
| [`cut_burst_data.py`](cut_burst_data.py)、[`calibration.py`](calibration.py) | 直接启动入口，单观测配置保存在对应的 `after/` 模块中。 |
| [`batch_processing/`](batch_processing/) | 批量裁切和批量定标入口，以及事件表示例 `Burst.example.txt`。 |
| [`models/`](models/)、[`gain_para.csv`](gain_para.csv)、[`highcal_20201014_psr_tny.npz`](highcal_20201014_psr_tny.npz) | 检测模型、FAST beam gain 参数和噪声管定标参考。 |
| [`training/`](training/README.zh-CN.md) | 检测模型训练、验证和预览。 |
| [`skills/fast-frb-observation-processing/`](skills/fast-frb-observation-processing/) | Agent 操作协议、参考文档和辅助脚本。 |
| [`requirements.txt`](requirements.txt)、[`requirements-training.txt`](requirements-training.txt) | 运行依赖和训练附加依赖。 |

[`after/__init__.py`](after/__init__.py) 根据仓库位置解析内置运行资源，资源查找与执行命令时的工作目录无关。

## 模型与运行结果

AFTER 默认使用 `models/best_model_yolo11n_ema.pth` 进行 burst 检测。比较或更新 detector 时，可以通过 `--model-path` 指定其他兼容 checkpoint。对应的训练和验证流程见 [`training/README.zh-CN.md`](training/README.zh-CN.md)。本地训练数据和数据准备辅助文件统一放在被忽略的 `training/data/` 中。

仓库内的二进制资产：

| 资产 | 内容 |
|---|---|
| `models/best_model_yolo11n_ema.pth` | 与 YOLO11n 兼容、含 499 项的 `OrderedDict` state dict。 |
| `highcal_20201014_psr_tny.npz` | 19 beam 定标表，包含 `freq (4096,) float32` 和 `tcal (4096, 2, 19) float64`。 |

## 许可

AFTER 采用 [MIT License](LICENSE)。

---

<div align="center">
  <sub>AFTER · From confirmed FAST transients to calibrated measurements</sub>
</div>
