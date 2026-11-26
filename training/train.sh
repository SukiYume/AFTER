#!/usr/bin/env bash

# 单卡训练的启动脚本：选定 GPU，把环境变量里的设置传给 yolo_train.py。
#   1. 读 GPU 编号和模型名两个参数。
#   2. 其余设置从环境变量读，没有设的用下面的默认值。
#   3. 设 CUDA_VISIBLE_DEVICES，让训练只看到选定的 GPU，再启动 yolo_train.py。
# 模型名直接传给 yolo_train.py，ultralytics 支持的 yolo* 都可以（yolo11n/s/m/l/x、yolo26n/s 等），默认从同名的 <model>.pt 迁移预训练权重。
# 输出：LOG_DIR 下的日志和权重，默认是 ./logs/logs_<model>_multi_hard/。
# 运行：./train.sh "0" yolo11n
#       BATCH_SIZE=32 EPOCHS=200 ./train.sh "1" yolo26s

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$script_dir"

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 \"<gpu_id>\" <model>" >&2
  echo "  gpu_id : 单个 GPU 编号（本脚本是单卡训练，不支持多卡）" >&2
  echo "  model  : yolo* (yolo11n / yolo11s / yolo26n / yolo26s / ...)" >&2
  exit 1
fi

gpu_id=$1
model=$2

# 可以用环境变量改的设置；各项的含义见 python yolo_train.py --help
data_path=${DATA_PATH:-./data/}                        # H5 训练数据目录
batch_size=${BATCH_SIZE:-64}                           # 每个批次的帧数
epochs=${EPOCHS:-100}                                  # 最多训练的 epoch 数
workers=${NUM_WORKERS:-8}                              # DataLoader 的进程数
patience=${PATIENCE:-30}                               # mAP50-95 连续这么多个 epoch 没有提高就停止
mosaic_prob=${MOSAIC_PROB:-0.5}                        # 一帧做拼图增强的概率
ema_decay=${EMA_DECAY:-0.999}                          # EMA 的衰减系数
ema_tau=${EMA_TAU:-1000}                               # EMA 的衰减系数升到 ema_decay 所用的大致步数
eval_conf_thr=${EVAL_CONF_THR:-0.01}                   # 评估时的置信度下限
nms_iou_thr=${NMS_IOU_THR:-0.65}                       # NMS 的 IoU 阈值
match_iou_thr=${MATCH_IOU_THR:-0.5}                    # 算 P/R/F1 时的 IoU 匹配阈值
log_dir=${LOG_DIR:-./logs/logs_${model}_multi_hard/}   # 输出目录

# GPU 按总线顺序编号，与 nvidia-smi 一致；默认的 FASTEST_FIRST 顺序会对不上
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$gpu_id"

mkdir -p "$log_dir"

echo "================================================================"
echo "  Model        : $model"
echo "  GPU          : $gpu_id"
echo "  Log dir      : $log_dir"
echo "  Batch/Epochs : $batch_size / $epochs"
echo "  Patience     : $patience"
echo "  Mosaic prob  : $mosaic_prob"
echo "  EMA decay/tau: $ema_decay / $ema_tau"
echo "  Eval conf    : $eval_conf_thr"
echo "  NMS/Match IoU: $nms_iou_thr / $match_iou_thr"
echo "  Started      : $(date)"
echo "================================================================"

# 训练只能看到选定的那张 GPU，它在进程里的编号是 0
python yolo_train.py "$model" \
  --device         0 \
  --data-path      "$data_path" \
  --log-dir        "$log_dir" \
  --batch-size     "$batch_size" \
  --epochs         "$epochs" \
  --patience       "$patience" \
  --workers        "$workers" \
  --mosaic-prob    "$mosaic_prob" \
  --ema-decay      "$ema_decay" \
  --ema-tau        "$ema_tau" \
  --eval-conf-thr  "$eval_conf_thr" \
  --nms-iou-thr    "$nms_iou_thr" \
  --match-iou-thr  "$match_iou_thr"

echo "[done] $model finished at $(date)"
