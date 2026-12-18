# fmt: off

# 训练 YOLO 爆发检测模型（单卡）。
#   1. 读命令行参数，选设备，准备输出目录。
#   2. 按观测日期划分数据集，建训练集和验证集的 DataLoader。
#   3. 建 ultralytics DetectionModel，迁移预训练权重，另建一份 EMA 权重；学习率用带预热的余弦调度。
#   4. 逐 epoch 训练：算验证集的损失，对 EMA 权重和原始权重各算一遍检测指标，写日志，保存最好的权重。
# 连续 patience 个 epoch 的 EMA mAP50-95 没有提高就停止。
# 模型名直接传给 ultralytics（yolo11n/s/m/l/x、yolo26* 等），需要 ultralytics 里有对应的 <model>.yaml 和 <model>.pt。
# 输出：--log-dir 下，默认是 training/logs/logs_<model>_multi_hard/（multi_hard 指训练集对多目标的帧做了重复采样）。
#   logs_<model>.json   : 每个 epoch 的损失和检测指标
#   best_model.pth      : EMA mAP50-95 最高的那个 epoch 的原始权重；best_model_ema.pth 是同一 epoch 的 EMA 权重
#   best_loss_model.pth : 验证损失最低的那个 epoch 的原始权重；best_loss_model_ema.pth 是同一 epoch 的 EMA 权重
# 运行：python yolo_train.py yolo11n [--data-path 数据目录] [--device 0]；也可以用 ./train.sh "0" yolo11n。

import os, json, argparse
from pathlib import Path

import torch
from tqdm import tqdm
from timm.scheduler import CosineLRScheduler
from ultralytics.utils.torch_utils import ModelEMA

from yolo_data import IMAGE_SIZE, H5YOLODataset, get_train_val, yolo_collate_fn
from yolo_eval import METRIC_KEYS, evaluate_metrics

LOSS_KEYS        = ("loss", "box", "cls", "dfl")    # 日志里的损失字段：总损失和三个分项
TRAINING_DIR     = Path(__file__).resolve().parent  # 本脚本所在的 training 目录
DEFAULT_DATA_DIR = TRAINING_DIR / "data"            # 默认的训练数据目录


# 由 --device 的取值选设备："cpu"、单张 GPU 的编号，或空字符串（有 GPU 用 GPU，否则用 CPU）
def select_device(device_arg):

    if not device_arg: return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg.lower() == "cpu": return torch.device("cpu")
    if not torch.cuda.is_available(): raise RuntimeError(f"--device 指定了 GPU {device_arg}，但当前环境没有可用的 CUDA")
    try:
        device_idx = int(device_arg)
    except ValueError as exc:
        raise ValueError(f"--device 需要是单张 GPU 的编号或 cpu，当前是 {device_arg}") from exc
    if not 0 <= device_idx < torch.cuda.device_count(): raise ValueError(f"GPU 编号 {device_idx} 不在 0 到 {torch.cuda.device_count() - 1} 之间")

    return torch.device(f"cuda:{device_idx}")


# 建 DetectionModel，输入 3 通道（数据集把灰度图复制成 3 通道）
#   model_name      : ultralytics 的模型名，例如 yolo11n
#   nc              : 类别数
#   load_pretrained : True 时从 <model_name>.pt 迁移预训练权重
#   return          : DetectionModel
def build_yolo_model(model_name="yolo11n", nc=1, load_pretrained=True):

    from ultralytics.nn.tasks import DetectionModel

    model = DetectionModel(f"{model_name}.yaml", ch=3, nc=nc, verbose=False)

    if load_pretrained:
        from ultralytics import YOLO

        print(f"[Model] Loading {model_name}.pt ...")
        pre_dict   = YOLO(f"{model_name}.pt").model.state_dict()
        model_dict = model.state_dict()
        # 只迁移名字和形状都对得上的权重；对不上的层（例如类别数不同的检测头）保持随机初始化
        valid_dict = {k: v for k, v in pre_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(valid_dict)
        model.load_state_dict(model_dict)
        print(f"[Model] Loaded {len(valid_dict)}/{len(model_dict)} layers.")

    return model


# 设置 box、cls、dfl 三项损失的权重，并初始化 DetectionModel 自带的损失函数
def setup_criterion(model):

    from ultralytics.cfg import get_cfg

    if not hasattr(model, "args") or model.args is None: model.args = get_cfg()
    model.args.box = 7.5
    model.args.cls = 0.5
    model.args.dfl = 1.5
    model.init_criterion()

    return model


# 跑一个 epoch 的训练或验证，返回各项损失按帧的平均值
#   model     : DetectionModel，输入一个批次的字典，返回 (损失, 分项损失)
#   loader    : 训练集或验证集的 DataLoader
#   device    : 计算用的设备
#   optimizer : 给了就是训练，None 就是验证
#   ema       : 训练时每一步之后更新的 EMA 权重；None 时不更新
#   return    : 字典，键是 LOSS_KEYS
def run_epoch(model, loader, device, optimizer=None, ema=None):

    is_train = optimizer is not None
    model.train(is_train)

    totals        = dict.fromkeys(LOSS_KEYS, 0.0)
    total_samples = 0
    tag           = "Train" if is_train else "Valid"
    pbar          = tqdm(loader, dynamic_ncols=True, ascii=True)

    with torch.set_grad_enabled(is_train):
        for batch in pbar:
            device_batch       = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            current_batch_size = device_batch["img"].shape[0]
            total_samples     += current_batch_size

            if is_train: optimizer.zero_grad()
            loss, loss_items = model(device_batch)
            if loss.ndim > 0: loss = loss.sum()
            if is_train:
                loss.backward()
                optimizer.step()
                if ema is not None: ema.update(model)

            # loss 是批内各帧损失之和；loss_items 是批内平均的 [box, cls, dfl]，有的模型会给出更多项，多出的不记
            totals["loss"] += loss.item()
            n_items         = len(loss_items) if hasattr(loss_items, "__len__") else 0
            if n_items >= 1: totals["box"] += loss_items[0].item() * current_batch_size
            if n_items >= 2: totals["cls"] += loss_items[1].item() * current_batch_size
            if n_items >= 3: totals["dfl"] += loss_items[2].item() * current_batch_size

            pbar.set_description(
                f"{tag} [loss={totals['loss'] / total_samples:.3f}][box={totals['box'] / total_samples:.4f}]"
                f"[cls={totals['cls'] / total_samples:.4f}][dfl={totals['dfl'] / total_samples:.4f}]"
            )

    return {k: totals[k] / total_samples for k in LOSS_KEYS}


# 把一组检测指标排成终端里的两行；tag 标明是 EMA 权重还是原始权重（RAW）
def format_eval_metrics(tag, metrics):

    return (
        f"  [{tag}] IoU@{metrics['match_iou_thr']:.2f}  F1={metrics['f1']:.4f} @ conf={metrics['f1_conf']:.3f}  "
        f"P={metrics['precision']:.4f}  R={metrics['recall']:.4f}\n"
        f"        AP50={metrics['ap50']:.4f}  mAP50-95={metrics['map50_95']:.4f}"
    )


# 保存原始权重 <stem>.pth 和 EMA 权重 <stem>_ema.pth
def save_model_pair(log_dir, model, ema, stem):

    torch.save(model.state_dict(), os.path.join(log_dir, f"{stem}.pth"))
    torch.save(ema.ema.state_dict(), os.path.join(log_dir, f"{stem}_ema.pth"))


if __name__ == "__main__":

    # 1. 命令行参数
    parser = argparse.ArgumentParser(description="训练 YOLO 爆发检测模型（单卡）")
    parser.add_argument("model", type=str, nargs="?", default="yolo11n", help="模型名（yolo11n/s/m/l/x、yolo26* 等），默认 yolo11n")
    parser.add_argument("--data-path", type=str, default=str(DEFAULT_DATA_DIR), help=f"H5 训练数据目录，默认 {DEFAULT_DATA_DIR}")
    parser.add_argument("--log-dir", type=str, default="", help="输出目录；不给时用 training/logs/logs_<model>_multi_hard/")
    parser.add_argument("--device", type=str, default="0", help="单张 GPU 的编号（如 0）或 cpu")
    parser.add_argument("--workers", type=int, default=8, help="DataLoader 的进程数")
    parser.add_argument("--batch-size", type=int, default=64, help="每个批次的帧数")
    parser.add_argument("--seed", type=int, default=42, help="划分训练集和验证集的随机种子")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="验证集占总帧数的目标比例，按观测日期划分")
    parser.add_argument("--mosaic-prob", type=float, default=0.5, help="训练时一帧做拼图增强的概率")
    parser.add_argument("--repeat-policy", type=int, nargs=3, default=[1, 3, 6], metavar=("EMPTY", "SINGLE", "MULTI"), help="训练集的重复采样次数：没有标注的帧、单目标的帧、多目标的帧")
    parser.add_argument("--epochs", type=int, default=100, help="最多训练的 epoch 数")
    parser.add_argument("--patience", type=int, default=30, help="EMA mAP50-95 连续这么多个 epoch 没有提高就停止")
    parser.add_argument("--lr", type=float, default=5e-4, help="预热结束时的学习率，也是余弦调度的起点")
    parser.add_argument("--lr-min", type=float, default=1e-6, help="余弦调度的最低学习率")
    parser.add_argument("--weight-decay", type=float, default=5e-4, help="AdamW 的权重衰减")
    parser.add_argument("--warmup-epochs", type=int, default=5, help="学习率预热的 epoch 数")
    parser.add_argument("--warmup-lr", type=float, default=1e-5, help="预热开始时的学习率")
    parser.add_argument("--ema-decay", type=float, default=0.999, help="EMA 的衰减系数")
    parser.add_argument("--ema-tau", type=int, default=1000, help="EMA 的衰减系数从 0 升到 ema-decay 所用的大致步数；越小，EMA 权重跟得越快")
    parser.add_argument("--eval-conf-thr", type=float, default=0.01, help="评估时的置信度下限；取得低，PR 曲线上才有足够多的点")
    parser.add_argument("--nms-iou-thr", type=float, default=0.65, help="同一张图内 NMS 的 IoU 阈值")
    parser.add_argument("--match-iou-thr", type=float, default=0.5, help="算 P/R/F1 时预测框与标注框匹配的 IoU 阈值；AP50 和 mAP50-95 固定用标准阈值")
    args = parser.parse_args()

    # 2. 设备和输出目录
    device  = select_device(args.device)
    log_dir = os.path.abspath(args.log_dir) if args.log_dir else str(TRAINING_DIR / "logs" / f"logs_{args.model}_multi_hard")
    os.makedirs(log_dir, exist_ok=True)
    print(f"[Setup] device={device}  log_dir={log_dir}")

    # 3. 数据：按观测日期划分，训练集按目标数重复采样；验证集不做拼图和增强
    empty_repeat, single_repeat, multi_repeat = args.repeat_policy
    train_df, val_df = get_train_val(
        args.data_path, val_fraction=args.val_fraction, seed=args.seed,
        empty_repeat=empty_repeat, single_burst_repeat=single_repeat, multi_burst_repeat=multi_repeat,
    )
    print(f"[Data] train={len(train_df)} rows  |  val={len(val_df)} rows")
    print(f"[Data] train repeat policy: empty={empty_repeat}, single={single_repeat}, multi={multi_repeat}")
    train_data    = H5YOLODataset(train_df, val=False, mosaic_prob=args.mosaic_prob)
    val_data      = H5YOLODataset(val_df, val=True)
    loader_kwargs = dict(num_workers=args.workers, pin_memory=device.type == "cuda", collate_fn=yolo_collate_fn)
    train_loader  = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    val_loader    = torch.utils.data.DataLoader(val_data, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

    # 4. 模型、EMA 权重、优化器和学习率调度
    model     = build_yolo_model(args.model, nc=1, load_pretrained=True)
    model     = setup_criterion(model).to(device)
    ema       = ModelEMA(model, decay=args.ema_decay, tau=args.ema_tau)  # 实际的衰减系数在最初约 tau 步内从 0 升到 ema_decay
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineLRScheduler(
        optimizer, t_initial=args.epochs, lr_min=args.lr_min,
        warmup_t=args.warmup_epochs, warmup_lr_init=args.warmup_lr, warmup_prefix=True,
    )

    # 5. 训练循环
    logs               = []                                             # 每个 epoch 一条日志
    best_map           = -float("inf")                                  # 目前最高的 EMA mAP50-95
    best_val           = float("inf")                                   # 目前最低的验证损失
    early_stop_counter = 0                                              # EMA mAP50-95 连续没有提高的 epoch 数
    log_path           = os.path.join(log_dir, f"logs_{args.model}.json")
    eval_kwargs        = dict(imgsz=IMAGE_SIZE, conf_thr=args.eval_conf_thr, nms_iou_thr=args.nms_iou_thr, match_iou_thr=args.match_iou_thr)
    for epoch in range(1, args.epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch {epoch}/{args.epochs}  |  LR {current_lr:.6f}")

        # 5.1 训练一遍，算验证损失，再对 EMA 权重和原始权重各算一遍检测指标；选权重看 EMA 的指标，原始权重的指标只作对照
        train_m     = run_epoch(model, train_loader, device, optimizer=optimizer, ema=ema)
        val_m       = run_epoch(model, val_loader, device)
        metrics     = evaluate_metrics(ema.ema, val_loader, device, **eval_kwargs)
        metrics_raw = evaluate_metrics(model, val_loader, device, **eval_kwargs)
        print(f"Epoch {epoch}/{args.epochs}  TrainLoss {train_m['loss']:.5f}  ValLoss {val_m['loss']:.5f}")
        print(format_eval_metrics("EMA", metrics))
        print(format_eval_metrics("RAW", metrics_raw))

        # 5.2 日志每个 epoch 重写一次：损失加 _train、_val 后缀，EMA 权重的指标用原名，原始权重的指标加 _raw 后缀
        logs.append({
            "epoch": epoch, "lr": current_lr,
            **{f"{k}_train": train_m[k] for k in LOSS_KEYS}, **{f"{k}_val": val_m[k] for k in LOSS_KEYS},
            **{k: metrics[k] for k in METRIC_KEYS}, **{f"{k}_raw": metrics_raw[k] for k in METRIC_KEYS},
            "match_iou_thr": metrics["match_iou_thr"],
        })
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(logs, f, indent=2)

        # 5.3 保存权重：best_loss_model 看验证损失，best_model 看 EMA mAP50-95；后者连续 patience 个 epoch 没有提高就停止
        if val_m["loss"] <= best_val:
            best_val = val_m["loss"]
            save_model_pair(log_dir, model, ema, "best_loss_model")
            print(f"  val_loss new best = {best_val:.5f}, saved best_loss_model.pth / best_loss_model_ema.pth")

        if metrics["map50_95"] > best_map:
            best_map           = metrics["map50_95"]
            early_stop_counter = 0
            save_model_pair(log_dir, model, ema, "best_model")
            print(f"  ★ EMA mAP50-95 new best = {best_map:.5f}, saved best_model.pth / best_model_ema.pth")
        else:
            early_stop_counter += 1
            print(f"  (no improvement; patience {early_stop_counter}/{args.patience})")
            if early_stop_counter >= args.patience:
                print("[Early Stop] patience exhausted, stopping.")
                break

        scheduler.step(epoch)

# fmt: on
