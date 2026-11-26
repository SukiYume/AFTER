# fmt: off

# 预览验证集上的检测结果：逐帧推理，把标注框（绿色）和预测框（红色）画在图上，弹出窗口显示。
#   1. 读入权重，建模型。
#   2. 用与训练时相同的 seed 和 val_fraction 重现验证集的划分。
#   3. 逐帧读图、归一化、推理，画出两种框和它们的中心。
# 输出解码和 NMS 用 yolo_eval.decode_raw，与训练时的评估是同一套。
# 运行：python yolo_infer.py yolo11n [--model-path 权重] [--conf 0.3] [--start 0 --end 30]；不给 --model-path 时用仓库自带的权重。

import argparse
from pathlib import Path

import h5py
import numpy as np

import cv2
import matplotlib.pyplot as plt

import torch

from yolo_data import get_train_val, normalize_image
from yolo_eval import decode_raw
from yolo_train import build_yolo_model, setup_criterion

DEVICE             = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 推理设备：有 GPU 用 GPU，否则用 CPU
TRAINING_DIR       = Path(__file__).resolve().parent                                 # 本脚本所在的 training 目录
DEFAULT_DATA_DIR   = TRAINING_DIR / "data"                                           # 默认的数据目录
DEFAULT_MODEL_PATH = TRAINING_DIR.parent / "models" / "best_model_yolo11n_ema.pth"   # 仓库自带的权重


# 建模型并读入权重，返回放在 DEVICE 上、处于推理状态的模型
def load_model(model_name="yolo11n", model_path=None):

    model_path = Path(model_path or DEFAULT_MODEL_PATH)
    if not model_path.is_file(): raise FileNotFoundError(f"找不到模型权重: {model_path}")

    model = build_yolo_model(model_name, nc=1, load_pretrained=False)
    model = setup_criterion(model)
    state = torch.load(model_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model = model.to(DEVICE).eval()
    print(f"[OK] loaded {model_path}")

    return model


# 对一张图做推理
#   img_float32   : (512, 512) 的灰度图，已经归一化到 [0, 1]
#   conf          : 置信度下限
#   iou_threshold : NMS 的 IoU 阈值
#   return        : (置信度 [N], 框 [N, 4])，框是像素单位的 [cx, cy, w, h]；没有检测时是 (None, None)
def predict_single(model, img_float32, conf=0.25, iou_threshold=0.5):

    img_t = torch.from_numpy(img_float32).float().unsqueeze(0).expand(3, -1, -1)
    img_t = img_t.contiguous().unsqueeze(0).to(DEVICE)  # [1, 3, H, W]

    with torch.no_grad():
        decoded = decode_raw(model(img_t), conf_thr=conf, nms_iou_thr=iou_threshold)

    return decoded[0]


# 画一帧：标注框绿色，预测框红色，框的中心各画一个十字；预测框的置信度打印在终端
#   img        : 归一化后的灰度图
#   bboxes     : 标注框 [N, 4]，像素单位的 [x, y, w, h]（左上角加宽高）
#   pred_conf  : 预测的置信度，没有检测时是 None
#   pred_boxes : 预测框，像素单位的 [cx, cy, w, h]，没有检测时是 None
#   sample_idx : 这一帧在验证集里的序号，写在标题上
def draw_preview(img, bboxes, pred_conf, pred_boxes, sample_idx):

    image_np  = (img * 255).astype(np.uint8)
    image_vis = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)

    # 标注框
    if isinstance(bboxes, np.ndarray) and bboxes.ndim == 2 and len(bboxes) > 0:
        for x, y, w, h in bboxes.astype(np.int32):
            cv2.rectangle(image_vis, (x, y), (x + w, y + h), (0, 255, 0), 1)
            cv2.drawMarker(image_vis, (int(x + w / 2), int(y + h / 2)), (0, 255, 0), cv2.MARKER_CROSS, 6, 1)

    # 预测框
    if pred_boxes is not None:
        for bi, (cx, cy, w, h) in enumerate(pred_boxes.astype(np.int32)):
            x1, y1 = int(cx - w / 2), int(cy - h / 2)
            cv2.rectangle(image_vis, (x1, y1), (x1 + w, y1 + h), (0, 0, 255), 1)
            cv2.drawMarker(image_vis, (int(cx), int(cy)), (0, 0, 255), cv2.MARKER_CROSS, 6, 1)
            print(f"  pred {bi}: conf={pred_conf[bi]:.3f}")

    plt.figure(figsize=(5, 5))
    plt.title(f"Validation Sample {sample_idx}")
    plt.imshow(cv2.cvtColor(image_vis, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.show()


if __name__ == "__main__":

    # 1. 命令行参数
    parser = argparse.ArgumentParser(description="预览验证集上的检测结果")
    parser.add_argument("model", type=str, nargs="?", default="yolo11n", help="模型名（yolo11n/s/m/l/x、yolo26* 等），默认 yolo11n")
    parser.add_argument("--model-path", type=str, default=str(DEFAULT_MODEL_PATH), help="权重路径；默认用仓库自带的权重")
    parser.add_argument("--data-path", type=str, default=str(DEFAULT_DATA_DIR), help="H5 数据集目录")
    parser.add_argument("--seed", type=int, default=42, help="划分数据集的随机种子；与训练时一致才能得到同一个验证集")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="验证集的目标比例；与训练时一致才能得到同一个验证集")
    parser.add_argument("--conf", type=float, default=0.3, help="置信度下限")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="NMS 的 IoU 阈值")
    parser.add_argument("--start", type=int, default=0, help="预览的第一帧在验证集里的序号")
    parser.add_argument("--end", type=int, default=30, help="预览到这个序号之前为止")
    args = parser.parse_args()

    # 2. 读入模型，重现训练时的验证集
    model     = load_model(args.model, model_path=args.model_path)
    _, val_df = get_train_val(args.data_path, val_fraction=args.val_fraction, seed=args.seed)

    # 3. 逐帧推理并显示；关掉一个窗口后显示下一帧
    h5_cache = {}  # 已打开的 H5 文件
    try:
        for sample_idx in range(args.start, min(args.end, len(val_df))):
            row     = val_df.iloc[sample_idx]
            h5_path = row["h5_path"]
            if h5_path not in h5_cache: h5_cache[h5_path] = h5py.File(h5_path, "r")

            # H5 里按 (time, freq) 保存，转置成模型输入的 (freq, time)，框的列随之交换
            img    = h5_cache[h5_path]["images"][row["img_idx"]].T.copy()
            img    = normalize_image(img)
            bboxes = row["bboxes"][:, [1, 0, 3, 2]].copy()

            pred_conf, pred_boxes = predict_single(model, img, conf=args.conf, iou_threshold=args.iou_threshold)
            n_pred                = 0 if pred_conf is None else len(pred_conf)
            print(f"Sample {sample_idx}: {n_pred} predictions")
            draw_preview(img, bboxes, pred_conf, pred_boxes, sample_idx)
    finally:
        for f in h5_cache.values(): f.close()

# fmt: on
