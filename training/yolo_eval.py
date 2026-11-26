# fmt: off

# 检测指标：把模型输出解码成预测框，与标注框按 IoU 匹配，计算验证集上的 P/R/F1 和 AP。
#   1. 解码：YOLO11 这类输出是 [B, 4 + nc, anchors]，按置信度过滤后做 NMS；YOLO26 的端到端输出已经是检测框 [B, N, 6]，只按置信度过滤和排序。
#   2. 匹配：每张图的预测框按置信度从高到低，与还没有被匹配的标注框做一对一的 IoU 贪心匹配。
#   3. 指标：P/R/F1 取 match_iou_thr 下 F1 最高的置信度工作点；AP 是 PR 曲线包络下的面积，mAP50-95 是十个 IoU 阈值上 AP 的平均，训练时用它选 checkpoint。
# 使用：yolo_train.py 每个 epoch 调用 evaluate_metrics，yolo_infer.py 调用 decode_raw。

import numpy as np

import torch
from tqdm import tqdm
from torchvision.ops import box_iou, nms

METRIC_KEYS        = ("precision", "recall", "f1", "f1_conf", "ap50", "map50_95")         # 训练日志里的指标字段；EMA 权重用原名，原始权重加 _raw 后缀
MAP_IOU_THRESHOLDS = tuple(float(x) for x in np.round(np.arange(0.50, 0.96, 0.05), 2))  # mAP50-95 用的 IoU 阈值：0.50, 0.55, ..., 0.95

_DECODE_PATH_LOGGED = False  # 解码方式是否已经打印过；只在第一次解码时打印


# 框从 [cx, cy, w, h] 转成 [x1, y1, x2, y2]；boxes 形状 [N, 4]
def cxcywh_to_xyxy(boxes):

    cx, cy, w, h = boxes.unbind(1)

    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


# 框从 [x1, y1, x2, y2] 转成 [cx, cy, w, h]；boxes 形状 [N, 4]
def xyxy_to_cxcywh(boxes):

    x1, y1, x2, y2 = boxes.unbind(1)

    return torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], 1)


# 一张图的 YOLO11 输出：按置信度过滤后做 NMS
#   boxes_cxcywh : [anchors, 4]，像素
#   scores       : [anchors]，置信度
#   conf_thr     : 置信度下限
#   nms_iou_thr  : NMS 的 IoU 阈值
#   return       : (置信度 [K], xyxy 框 [K, 4])，按置信度从高到低排列
def conf_filter_nms(boxes_cxcywh, scores, conf_thr, nms_iou_thr):

    keep                 = scores > conf_thr
    boxes_cxcywh, scores = boxes_cxcywh[keep], scores[keep]
    if scores.numel() == 0: return scores, boxes_cxcywh.new_zeros((0, 4))
    xyxy     = cxcywh_to_xyxy(boxes_cxcywh)
    nms_keep = nms(xyxy, scores, nms_iou_thr)

    return scores[nms_keep], xyxy[nms_keep]


# 一张图的 YOLO26 端到端输出：每行是 [x1, y1, x2, y2, conf, cls]，按置信度过滤后从高到低排序，返回 (置信度 [K], xyxy 框 [K, 4])
def conf_filter_e2e(dets_xyxy_conf_cls, conf_thr):

    scores       = dets_xyxy_conf_cls[:, 4]
    keep         = scores > conf_thr
    scores, xyxy = scores[keep], dets_xyxy_conf_cls[keep, :4]
    if scores.numel() == 0: return scores, xyxy.new_zeros((0, 4))
    order = torch.argsort(scores, descending=True)

    return scores[order], xyxy[order]


# 把一个批次的模型输出解码成每张图一个 (置信度, xyxy 框)；由输出的形状判断走哪种解码
def decode_to_xyxy_batches(raw, conf_thr, nms_iou_thr):

    global _DECODE_PATH_LOGGED
    if isinstance(raw, (list, tuple)): raw = raw[0]
    if raw.ndim != 3: raise ValueError(f"模型输出的形状不在预期内: {tuple(raw.shape)}")

    is_e2e = raw.shape[-1] >= 6 and raw.shape[1] > raw.shape[-1]
    if not _DECODE_PATH_LOGGED:
        _DECODE_PATH_LOGGED = True
        path                = "YOLO26 e2e (no NMS)" if is_e2e else "YOLO11 traditional (with NMS)"
        print(f"[YOLO decode] raw shape={tuple(raw.shape)} -> {path}")

    if is_e2e: return [conf_filter_e2e(raw[i], conf_thr) for i in range(raw.shape[0])]

    preds = raw.permute(0, 2, 1)

    return [conf_filter_nms(preds[i, :, :4], preds[i, :, 4], conf_thr, nms_iou_thr) for i in range(preds.shape[0])]


# 解码模型输出，供 yolo_infer.py 画图；返回每张图一个 (置信度数组, cxcywh 框数组)，没有检测时是 (None, None)
def decode_raw(raw, conf_thr, nms_iou_thr):

    results = []
    for scores, xyxy in decode_to_xyxy_batches(raw, conf_thr, nms_iou_thr):
        if scores.numel() == 0:
            results.append((None, None))
        else:
            results.append((scores.cpu().numpy(), xyxy_to_cxcywh(xyxy).cpu().numpy()))

    return results


# 一张图内按置信度顺序做一对一的贪心匹配：每个预测最多匹配一个标注框，匹配过的标注框不再参与
#   iou_matrix : [预测数, 标注数]，预测已按置信度从高到低排好
#   threshold  : IoU 达到这个值才算匹配上
#   return     : [预测数] float32，匹配上的是 1，其余是 0
def greedy_iou_tp(iou_matrix, threshold):

    n_pred, n_gt = iou_matrix.shape
    tp           = np.zeros(n_pred, dtype=np.float32)
    if n_pred == 0 or n_gt == 0: return tp

    taken = set()
    for pi in range(n_pred):
        candidates = iou_matrix[pi].clone()
        if taken: candidates[list(taken)] = -1
        best_iou, gi = candidates.max(0)
        gi           = int(gi)
        if best_iou.item() >= threshold:
            tp[pi] = 1.0
            taken.add(gi)

    return tp


# 由全部预测的匹配结果算整个验证集的 PR 曲线
#   all_tp   : 每张图一个匹配标记数组
#   all_conf : 每张图一个置信度数组，与 all_tp 一一对应
#   total_gt : 标注框总数
#   return   : (precision, recall, f1, conf)，按置信度从高到低排列；没有预测或没有标注时是四个空数组
def pr_curve(all_tp, all_conf, total_gt):

    if not all_tp or total_gt == 0:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty, empty, empty

    tp       = np.concatenate(all_tp)
    conf     = np.concatenate(all_conf)
    order    = np.argsort(-conf)
    tp, conf = tp[order], conf[order]

    cum_tp    = np.cumsum(tp)
    cum_fp    = np.cumsum(1 - tp)
    recall    = cum_tp / total_gt
    precision = cum_tp / (cum_tp + cum_fp + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)

    return precision, recall, f1, conf


# 插值 AP：PR 曲线的精度包络下的面积。在召回率 0 和 1 处补上端点，没有检出的标注框贡献的面积是 0
def average_precision(precision, recall):

    if precision.size == 0: return 0.0

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1): mpre[i - 1] = max(mpre[i - 1], mpre[i])
    changed = np.where(mrec[1:] != mrec[:-1])[0]

    return float(np.sum((mrec[changed + 1] - mrec[changed]) * mpre[changed + 1]))


# 一个 IoU 阈值下，F1 最高的置信度工作点上的 P/R/F1；f1_conf 是这个工作点的置信度
def pr_metrics_at_threshold(all_tp, all_conf, total_gt, iou_thr):

    precision, recall, f1, conf = pr_curve(all_tp, all_conf, total_gt)
    if precision.size == 0: return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "f1_conf": 0.0, "match_iou_thr": float(iou_thr)}

    best = int(np.argmax(f1))

    return {"precision": float(precision[best]), "recall": float(recall[best]), "f1": float(f1[best]), "f1_conf": float(conf[best]), "match_iou_thr": float(iou_thr)}


# 由一个 IoU 阈值下的匹配结果算插值 AP
def ap_from_matches(all_tp, all_conf, total_gt):

    precision, recall, _, _ = pr_curve(all_tp, all_conf, total_gt)

    return average_precision(precision, recall)


# 在验证集上算检测指标
#   model         : 已放到 device 上的 DetectionModel
#   loader        : 验证集的 DataLoader，标注框是归一化的 [cx, cy, w, h]
#   device        : 推理用的设备
#   imgsz         : 图像边长，像素；用来把标注框还原成像素
#   conf_thr      : 置信度下限；取得低，PR 曲线上才有足够多的点
#   nms_iou_thr   : 同一张图内 NMS 的 IoU 阈值
#   match_iou_thr : 算 P/R/F1 时预测框与标注框匹配的 IoU 阈值
#   return        : 字典，含 precision、recall、f1、f1_conf、match_iou_thr、ap50、map50_95
@torch.no_grad()
def evaluate_metrics(model, loader, device, imgsz, conf_thr=0.01, nms_iou_thr=0.65, match_iou_thr=0.5):

    model.eval()
    eval_thresholds = tuple(sorted(set(MAP_IOU_THRESHOLDS + (float(match_iou_thr),))))  # 要做匹配的 IoU 阈值：mAP 的十个，加上 match_iou_thr
    all_tp          = {thr: [] for thr in eval_thresholds}                              # IoU 阈值 -> 每张图一个匹配标记数组
    all_conf        = []                                                                # 每张图一个置信度数组
    total_gt        = 0

    # 1. 逐批推理和解码；每张有预测的图，在每个 IoU 阈值下记一组匹配标记
    for batch in tqdm(loader, dynamic_ncols=True, ascii=True, desc="yolo eval"):
        imgs                    = batch["img"].to(device, non_blocking=True)
        gt_bboxes, gt_batch_idx = batch["bboxes"], batch["batch_idx"]

        raw     = model(imgs)
        decoded = decode_to_xyxy_batches(raw, conf_thr, nms_iou_thr)

        for i in range(imgs.shape[0]):
            gt_i      = gt_bboxes[gt_batch_idx == i]
            total_gt += gt_i.shape[0]

            scores, pred_xyxy = decoded[i]
            n_pred            = scores.shape[0]
            if n_pred == 0: continue

            all_conf.append(scores.cpu().numpy())
            if gt_i.shape[0] > 0:
                gt_cxcywh = gt_i.to(device) * imgsz
                gt_xyxy   = cxcywh_to_xyxy(gt_cxcywh)
                iou_mat   = box_iou(pred_xyxy, gt_xyxy)
                for thr in eval_thresholds: all_tp[thr].append(greedy_iou_tp(iou_mat, thr))
            else:
                zeros = np.zeros(n_pred, dtype=np.float32)
                for thr in eval_thresholds: all_tp[thr].append(zeros)

    # 2. 汇总：P/R/F1 用 match_iou_thr，AP 在十个阈值上各算一次
    match_thr           = float(match_iou_thr)
    metrics             = pr_metrics_at_threshold(all_tp[match_thr], all_conf, total_gt, match_thr)
    ap_by_thr           = {thr: ap_from_matches(all_tp[thr], all_conf, total_gt) for thr in MAP_IOU_THRESHOLDS}
    metrics["ap50"]     = float(ap_by_thr[0.50])
    metrics["map50_95"] = float(np.mean(list(ap_by_thr.values()))) if ap_by_thr else 0.0

    return metrics

# fmt: on
