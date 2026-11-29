# fmt: off

# 训练数据：读 H5 数据集，按观测日期划分训练集和验证集，做数据增强，产出 ultralytics DetectionModel 能直接用的批次。
#   1. get_train_val：扫描目录下的 H5，同一观测日期的帧只进训练集或验证集之一；训练集按一帧里的目标数重复采样。
#   2. H5YOLODataset：逐帧读图，训练时做拼图和 albumentations 增强，再按分位数归一化，复制成 3 通道。
#   3. yolo_collate_fn：把多帧拼成一个批次。
# 数据格式：H5 的 images 是 (N, 512, 512)，每帧按 (time, freq) 保存；annotations 每行是 (img_idx, x_freq, y_time, w_freq, h_time)，x = -1 的行是占位，表示这一帧没有标注。
# 坐标约定：读入时转成 (freq, time) 的图像，与 after.burst_detect 的模型输入一致；模型框的 x 轴是时间，y 轴是频率。
# 重复采样：多目标的帧通常是相邻的爆发、重叠的候选框，或一个大框吞掉多个信号，重复次数最多，让模型更常见到一图多目标；验证集保持原始分布。
# 使用：由 yolo_train.py 和 yolo_infer.py 导入。

import os, random

import h5py
import numpy as np
import pandas as pd

import albumentations as A

import torch

IMAGE_SIZE = 512  # 模型输入的边长，像素；数据集里的图也是这个尺寸


# 按分位数截断后线性拉伸到 [0, 1]
#   img    : 二维图像
#   pmin   : 下截断分位数，百分数
#   pmax   : 上截断分位数，百分数
#   return : 同形状的图像，取值在 [0, 1]
def normalize_image(img, pmin=1, pmax=99.5):

    vmin, vmax = np.percentile(img, (pmin, pmax))
    img        = np.clip(img, vmin, vmax)

    return (img - img.min()) / (img.max() - img.min() + 1e-8)


# 扫描 data_folder 下的 H5，按观测日期划分训练集和验证集，再对训练集按目标数重复采样
#   data_folder         : 放 H5 数据集的目录
#   val_fraction        : 验证集占总帧数的目标比例；按整个观测日期划分，实际比例取能凑到的最接近的值
#   seed                : 划分和打乱用的随机种子
#   empty_repeat        : 没有标注的帧在训练集里的重复次数
#   single_burst_repeat : 只有一个目标的帧的重复次数
#   multi_burst_repeat  : 有两个及以上目标的帧的重复次数
#   return              : (train_df, val_df)，每行一帧，列为 h5_path、img_idx、original_date、bboxes、n_bboxes
def get_train_val(data_folder, val_fraction=0.2, seed=42, empty_repeat=1, single_burst_repeat=3, multi_burst_repeat=6):

    if not 0 < val_fraction < 1: raise ValueError(f"val_fraction 需要在 0 和 1 之间，当前是 {val_fraction}")

    h5_files = sorted(os.path.join(data_folder, f) for f in os.listdir(data_folder) if f.endswith(".h5"))
    if not h5_files: raise FileNotFoundError(f"{data_folder} 下没有 .h5 文件")

    # 1. 读每个 H5 的标注和观测日期，每帧一条记录
    records = []
    for h5_path in h5_files:
        with h5py.File(h5_path, "r") as f:
            total_images    = f["images"].shape[0]
            all_annotations = f["annotations"][:]
            original_dates  = f["original_date"][:]
        if len(original_dates) != total_images: raise ValueError(f"{h5_path} 的 original_date 条数与图像数不一致")
        for img_idx in range(total_images):
            # annotations 的列是 (img_idx, x, y, w, h)：先取这一帧的行，再去掉 x < 0 的占位行
            img_ann       = all_annotations[all_annotations[:, 0] == img_idx, 1:]
            bboxes        = img_ann[img_ann[:, 0] >= 0]
            original_date = original_dates[img_idx]
            if isinstance(original_date, bytes): original_date = original_date.decode("utf-8")
            records.append({"h5_path": h5_path, "img_idx": img_idx, "original_date": str(original_date), "bboxes": bboxes, "n_bboxes": len(bboxes)})

    # 2. 按 original_date 划分：日期打乱后逐个考察，加入后验证集帧数更接近目标的就加入；第一个日期总是加入，至少留一个日期给训练集
    df     = pd.DataFrame(records)
    groups = np.array(sorted(df["original_date"].unique()), dtype=object)
    if len(groups) < 2: raise ValueError("至少需要两个不同的 original_date 才能划分训练集和验证集")

    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    group_counts     = df["original_date"].value_counts()
    target_val_count = max(1, int(round(len(df) * val_fraction)))
    val_groups       = []
    val_count        = 0
    for group in groups:
        if len(val_groups) >= len(groups) - 1: break
        next_count = val_count + int(group_counts[group])
        if not val_groups or abs(next_count - target_val_count) < abs(val_count - target_val_count):
            val_groups.append(group)
            val_count = next_count

    is_val     = df["original_date"].isin(val_groups)
    train_base = df[~is_val].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val_df     = df[is_val].sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # 3. 训练集按一帧的目标数分三档重复采样，再打乱；允许某档设为 0 以跳过该类样本
    n               = train_base["n_bboxes"].to_numpy()
    repeats         = np.full(len(train_base), empty_repeat, dtype=int)
    repeats[n == 1] = single_burst_repeat
    repeats[n >= 2] = multi_burst_repeat
    repeats         = np.maximum(repeats, 0)
    if repeats.sum() == 0: raise ValueError(f"repeat_policy=({empty_repeat}, {single_burst_repeat}, {multi_burst_repeat}) 使训练集为空")

    train_df = train_base.loc[train_base.index.repeat(repeats)].copy()
    train_df = train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return train_df, val_df


# 数据集：逐帧产出一个字典，格式与 ultralytics DetectionModel 的训练输入一致
#   img       : [3, 512, 512] float32，灰度图复制成 3 通道
#   cls       : [N, 1]，类别号；只有一类，全是 0
#   bboxes    : [N, 4]，归一化的 [cx, cy, w, h]
#   batch_idx : [N]，批内序号，由 yolo_collate_fn 填入
class H5YOLODataset(torch.utils.data.Dataset):

    # dataframe 是 get_train_val 返回的表；val 为 True 时不做拼图和增强；mosaic_prob 是训练时做拼图的概率
    def __init__(self, dataframe, imgsz=IMAGE_SIZE, val=False, mosaic_prob=0.5):

        if int(imgsz) != IMAGE_SIZE: raise ValueError(f"模型输入的边长固定为 {IMAGE_SIZE}，当前是 {imgsz}")
        self.dataframe       = dataframe
        self.imgsz           = IMAGE_SIZE
        self.val             = bool(val)
        self.mosaic_prob     = 0.0 if self.val else float(mosaic_prob)
        self.h5_files        = {}  # 已打开的 H5 文件；每个 DataLoader 进程各自持有
        self.train_transform = None if self.val else self.build_train_transform()

    def __len__(self):

        return len(self.dataframe)

    # 取一帧：读图（训练时可能拼图）、按分位数归一化、增强，整理成张量
    def __getitem__(self, idx):

        # 1. 读图；训练时按 mosaic_prob 的概率做拼图
        if not self.val and random.random() < self.mosaic_prob:
            img, bboxes = self.load_mosaic(idx)
        else:
            img, bboxes = self.load_single(idx)

        # 2. 归一化到 [0, 1]：放在 albumentations 之前，高斯噪声、亮度对比度与旋转黑边才与 [0, 1] 尺度一致
        if self.val:
            pmin, pmax = 1.0, 99.5
        else:
            pmin = random.uniform(0.0, 2.0)
            pmax = random.uniform(98.0, 100.0)
        img = normalize_image(img, pmin, pmax).astype(np.float32)

        # 3. albumentations 增强，只在训练时做；像素增强后裁回 [0, 1]
        if not self.val:
            img, bboxes = self.augment(img, bboxes)
            img         = np.clip(img, 0.0, 1.0)

        # 4. 灰度图 (H, W) 复制成 (3, H, W) 的张量，框转成归一化的 [cx, cy, w, h]
        img_tensor  = torch.from_numpy(img).float().unsqueeze(0).expand(3, -1, -1).contiguous()
        cls, bboxes = self.format_targets(bboxes)

        return {"img": img_tensor, "cls": cls, "bboxes": bboxes, "batch_idx": torch.zeros(cls.shape[0], dtype=torch.long)}

    # 读一帧，返回 (freq, time) 的图像和像素框 [x_time, y_freq, w_time, h_freq]
    def load_single(self, idx):

        row     = self.dataframe.iloc[idx]
        h5_path = row["h5_path"]
        if h5_path not in self.h5_files: self.h5_files[h5_path] = h5py.File(h5_path, "r")

        # H5 里按 (time, freq) 保存，转置成模型输入的 (freq, time)，框的列随之交换
        img    = self.h5_files[h5_path]["images"][row["img_idx"]].T.copy()
        bboxes = row["bboxes"][:, [1, 0, 3, 2]].copy()

        return img, bboxes

    # 随机取 1 到 5 帧拼成一张图；只取到 1 帧或数据集只有 1 帧时不拼。全部使用 random（PyTorch 会为每个 worker 重置种子），不抽重复帧
    def load_mosaic(self, idx):

        total    = len(self.dataframe)
        comb_num = min(random.randint(1, 5), total)
        if comb_num == 1: return self.load_single(idx)

        # 从除 idx 外的其余帧中不放回抽取 comb_num - 1 帧，不构造完整候选列表
        sampled  = random.sample(range(total - 1), comb_num - 1)
        comb_idx = [idx] + [i + 1 if i >= idx else i for i in sampled]

        imgs, boxes_list = [], []
        for i in comb_idx:
            img, bboxes = self.load_single(i)
            imgs.append(img)
            boxes_list.append(bboxes)

        # 4 帧时有一半概率排成 2×2；其余情况横排或竖排各一半
        if comb_num == 4 and random.random() > 0.5:
            rows, cols = 2, 2
        elif random.random() > 0.5:
            rows, cols = 1, comb_num
        else:
            rows, cols = comb_num, 1

        return self.mosaic(imgs, boxes_list, rows, cols)

    # 把 rows × cols 张图拼成大图，再按格子取平均缩回 512 × 512；框先加上所在格子的偏移，再按同样的倍率缩小
    @staticmethod
    def mosaic(imgs, boxes_list, rows, cols):

        canvas    = np.zeros((IMAGE_SIZE * rows, IMAGE_SIZE * cols), dtype=np.float32)
        bbox_data = []
        for i in range(rows * cols):
            r, c = divmod(i, cols)  # 这张图所在的行和列

            canvas[IMAGE_SIZE * r : IMAGE_SIZE * (r + 1), IMAGE_SIZE * c : IMAGE_SIZE * (c + 1)] = imgs[i]
            if boxes_list[i].size:
                b        = boxes_list[i].copy()
                b[:, 0] += IMAGE_SIZE * c
                b[:, 1] += IMAGE_SIZE * r
                bbox_data.append(b)

        img = canvas.reshape(IMAGE_SIZE, rows, IMAGE_SIZE, cols).mean(axis=(1, 3))
        if bbox_data:
            boxes             = np.vstack(bbox_data)
            boxes[:, [0, 2]] /= cols  # x 和宽度
            boxes[:, [1, 3]] /= rows  # y 和高度
        else:
            boxes = np.empty((0, 4), dtype=np.float32)

        return img, boxes

    # albumentations 增强，框随几何变换同步更新
    def augment(self, img, bboxes):

        augmented  = self.train_transform(image=img, bboxes=bboxes.tolist())
        bboxes_aug = augmented["bboxes"]

        return augmented["image"], np.asarray(bboxes_aug, dtype=np.float32).reshape(-1, 4) if bboxes_aug else np.empty((0, 4), dtype=np.float32)

    # 训练用的增强组合：几何变换同步更新框，像素变换不动框
    def build_train_transform(self):

        return A.Compose(
            [
                # 几何变换
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Rotate(limit=30, p=0.5),
                # 像素变换
                A.OneOf([A.GaussNoise(std_range=(0, 0.4), p=1), A.GaussianBlur(blur_limit=(3, 7), p=1), A.MotionBlur(blur_limit=5, p=1)], p=0.4),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            ],
            bbox_params=A.BboxParams(format="coco", min_visibility=0.1, label_fields=[]),
        )

    # 像素框 [x, y, w, h]（左上角加宽高）转成归一化的 [cx, cy, w, h]，丢掉太小的框；返回 (cls [N, 1], boxes [N, 4])
    def format_targets(self, bboxes):

        cls_list, bbox_list = [], []
        for bx, by, bw, bh in bboxes:
            cx = np.clip((bx + bw / 2) / self.imgsz, 0, 1)
            cy = np.clip((by + bh / 2) / self.imgsz, 0, 1)
            nw = np.clip(bw / self.imgsz, 0, 1)
            nh = np.clip(bh / self.imgsz, 0, 1)
            if nw > 0.002 and nh > 0.002:  # 丢掉不足约 1 个像素的极小框，避免损失数值不稳定
                cls_list.append(0)
                bbox_list.append([cx, cy, nw, nh])

        n     = len(cls_list)
        cls   = torch.tensor(cls_list, dtype=torch.float32).reshape(n, 1) if n else torch.zeros((0, 1))
        boxes = torch.tensor(bbox_list, dtype=torch.float32) if n else torch.zeros((0, 4))

        return cls, boxes


# 把多帧拼成一个批次；batch_idx 记录每个框属于批内第几帧
def yolo_collate_fn(batch):

    imgs = torch.stack([b["img"] for b in batch])
    cls_list, bbox_list, bidx_list = [], [], []
    for i, b in enumerate(batch):
        n = b["cls"].shape[0]
        if n > 0:
            cls_list.append(b["cls"])
            bbox_list.append(b["bboxes"])
            bidx_list.append(torch.full((n,), i, dtype=torch.long))

    if cls_list: return {"img": imgs, "cls": torch.cat(cls_list), "bboxes": torch.cat(bbox_list), "batch_idx": torch.cat(bidx_list)}

    return {"img": imgs, "cls": torch.zeros((0, 1)), "bboxes": torch.zeros((0, 4)), "batch_idx": torch.zeros(0, dtype=torch.long)}

# fmt: on
