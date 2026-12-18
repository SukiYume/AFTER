# fmt: off

# 爆发检测：在定标后的 *_cal.h5 中用 YOLO 定位爆发，经人工复核后把区域写回 H5。
#   1. 递归找出 --cal-dir 下的 *_cal.h5；detections.json 里已有记录的文件跳过。
#   2. auto、semi-auto 模式：Stokes I 下采样并切成 512×512 的图块，逐块推理，再把模型框换算回保存数据的采样点和通道。
#   3. semi-auto、manual 模式：弹出复核窗口，接受模型框、标为无爆发，或用鼠标重新画框。
#   4. 确认的区域写入 H5 的 attrs["bursts"]；用非 burst 时段重新标记 RFI 并写入 burst_rfi_*；保存诊断图。
# 复核一个文件时，后台线程读入下一个文件并跑模型，另一个后台线程完成上一个文件的写回，窗口不用等待。
# 输出：默认在 <cal-dir>/detections 下，detections.json 是每个文件的爆发区域和续跑记录，plots/ 是每个文件的诊断图。
# 运行：python -m after.burst_detect --cal-dir 定标目录 [--mode auto|semi-auto|manual] [--conf 0.25]
#       要重新复核某个文件，删掉它在 detections.json 中的键后重跑。

import os, glob, json, argparse
from collections import deque
from functools import partial
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import h5py
from scipy.ndimage import zoom

import seaborn  # noqa: F401  导入时注册 mako 色表
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backend_bases import MouseButton

import torch
from ultralytics.nn.tasks import DetectionModel
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from . import DEFAULT_DETECTOR_MODEL
from .rfi import cal_rfi

TILE_SIZE                     = 512       # 模型输入图块的边长，像素
NORMALIZE_PERCENTILES         = (5, 95)   # 模型输入归一化时裁剪的上下百分位
DEFAULT_MAX_HORIZONTAL_ASPECT = 3.0       # 模型框的宽高比超过这个值视为横向的 RFI 伪框
TWO_PANEL_FIGSIZE             = (5, 5)    # 诊断图的画布大小，与定标的快视图相同，英寸
REFERENCE_REVIEW_FIGSIZE      = (11, 6)   # 复核窗口右侧带定标快视图时的画布大小，英寸
REVIEW_EDGE_GRAB_PX           = 15        # 在动态谱边框外这么近处按下也开始画框，起点贴到边框上；逻辑像素，使用时乘系统缩放比例
REVIEW_EDGE_SNAP_PX           = 4         # 框角离边框不足这么多时吸附到边框；逻辑像素
REVIEW_MIN_BOX_PX             = 5         # 宽或高小于这么多的拖拽视为单击，不产生框；逻辑像素
MAX_PENDING_WRITES            = 2         # 后台写回最多排队的文件数；排队文件的四路数据要留在内存里，标得比写得快时在这里等
TITLE_REVIEW                  = "Enter: accept | x: no burst | drag: redraw\nright-click: undo drawn box | q/Esc: quit"
TITLE_DRAW                    = "Drag: add box | right-click: undo | x: no burst\nEnter: finish | q/Esc: quit"


# 构建 YOLO 并加载训练好的权重，返回放在 device 上、处于推理模式的模型；model_name 要与权重匹配
def load_yolo_model(model_path, model_name="yolo11n"):

    model = DetectionModel(f"{model_name}.yaml", ch=3, nc=1, verbose=False)  # nc=1：只有爆发一个类别
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    print(f"[OK] 模型已加载: {model_path}")

    return model


# 把 (时间, 频率) 的动态谱归一化成模型输入：每个通道除以自己的时间均值，按百分位裁剪后线性映射到 [0, 1]
def normalize_image(data):

    # 均值接近 0 的通道改用各通道均值的中位数做除数
    denom    = np.mean(data, axis=0, keepdims=True)
    valid    = np.abs(denom) > 1e-8
    fallback = float(np.median(denom[valid])) if np.any(valid) else 1.0
    if abs(fallback) <= 1e-8: fallback = 1.0
    img        = data / np.where(valid, denom, fallback)
    vmin, vmax = np.percentile(img, NORMALIZE_PERCENTILES)
    if vmax <= vmin: return np.zeros_like(img, dtype=np.float32)
    img = (np.clip(img, vmin, vmax) - vmin) / (vmax - vmin + 1e-8)

    return img.astype(np.float32)


# 把 Stokes I 下采样并沿时间轴切成若干 TILE_SIZE × TILE_SIZE 的模型输入
# 长数据直接压到 512 列会把窄爆发糊掉，所以先按画图倍率下采样，再每 512 列切一块，各块独立推理
#   stokes_I    : (时间, 频率) 的 Stokes I
#   time_factor : 时间轴的块均值倍率，即一个像素对应多少个保存采样点
#   return      : tiles 是 (频率, 时间) 的 float32 图块列表，offsets 是各块起点的保存采样点号，
#                 time_factor、freq_factor 是实际的像素到保存采样点、通道的换算倍率
def prepare_image_tiles(stokes_I, time_factor):

    # 非有限值用有限值的中值补齐
    nsamp, nchan = stokes_I.shape
    data         = np.asarray(stokes_I, dtype=np.float32).copy()
    bad          = ~np.isfinite(data)
    if np.any(bad): data[bad] = float(np.median(data[~bad])) if np.any(~bad) else 0.0

    # 频率轴：块均值到整数倍，结果不是 TILE_SIZE 时再线性插值对齐
    freq_factor = max(1, nchan // TILE_SIZE)
    nc_keep     = (nchan // freq_factor) * freq_factor
    if freq_factor > 1:
        data = data[:, :nc_keep].reshape(nsamp, nc_keep // freq_factor, freq_factor).mean(axis=2)
    if data.shape[1] != TILE_SIZE:
        data        = np.asarray(zoom(data, (1, TILE_SIZE / data.shape[1]), order=1))
        freq_factor = nc_keep / TILE_SIZE

    # 时间轴：块均值下采样，不足 TILE_SIZE 列时线性插值补齐
    time_factor = max(1, min(int(time_factor), nsamp))
    nt_keep     = (nsamp // time_factor) * time_factor
    nt_ds       = nt_keep // time_factor
    data        = np.asarray(data[:nt_keep].reshape(nt_ds, time_factor, TILE_SIZE).mean(axis=1) if time_factor > 1 else data[:nt_keep])
    if nt_ds < TILE_SIZE:
        data        = np.asarray(zoom(data, (TILE_SIZE / nt_ds, 1), order=1))
        time_factor = nt_keep / TILE_SIZE
        nt_ds       = TILE_SIZE

    # 每 TILE_SIZE 列切一块，末尾不足的用全图中值填充
    med            = float(np.median(data))
    tiles, offsets = [], []
    for k in range(int(np.ceil(nt_ds / TILE_SIZE))):
        start, end = k * TILE_SIZE, (k + 1) * TILE_SIZE
        tile       = data[start:end] if end <= nt_ds else np.concatenate([data[start:nt_ds], np.full((end - nt_ds, TILE_SIZE), med, dtype=data.dtype)], axis=0)
        tiles.append(normalize_image(tile).T)
        offsets.append(start * time_factor)

    return tiles, offsets, time_factor, freq_factor


# 去掉无效框和横向伪框；互相重叠的框按面积从大到小只保留最大的
#   scores                : (N,) 的置信度
#   boxes                 : (N, 4) 的 [cx, cy, w, h]，像素
#   max_horizontal_aspect : 允许的最大宽高比
#   return                : 留下的 scores 和 boxes；一个都不剩时是 (None, None)
def filter_inference_boxes(scores, boxes, max_horizontal_aspect=DEFAULT_MAX_HORIZONTAL_ASPECT):

    width, height = boxes[:, 2], boxes[:, 3]
    valid         = np.isfinite(scores) & np.all(np.isfinite(boxes), axis=1) & (width > 0) & (height > 0) & (width <= max_horizontal_aspect * height)
    scores, boxes = scores[valid], boxes[valid]
    if not len(boxes): return None, None

    half_width, half_height = boxes[:, 2] / 2, boxes[:, 3] / 2
    xyxy                    = np.column_stack([boxes[:, 0] - half_width, boxes[:, 1] - half_height, boxes[:, 0] + half_width, boxes[:, 1] + half_height])
    order                   = sorted(range(len(boxes)), key=lambda i: (float(boxes[i, 2] * boxes[i, 3]), float(scores[i])), reverse=True)
    keep                    = []
    for index in order:
        candidate = xyxy[index]
        overlaps  = any(
            min(candidate[2], xyxy[kept][2]) > max(candidate[0], xyxy[kept][0])
            and min(candidate[3], xyxy[kept][3]) > max(candidate[1], xyxy[kept][1])
            for kept in keep
        )
        if not overlaps: keep.append(index)

    return scores[keep], boxes[keep]


# 对一张 TILE_SIZE × TILE_SIZE 的灰度图做推理并过滤模型框
#   img_float32 : (TILE_SIZE, TILE_SIZE) 的 float32，取值 [0, 1]
#   conf        : 置信度阈值
#   return      : 按置信度从高到低排列的 scores (N,) 和 boxes (N, 4) [cx, cy, w, h]；没有检测时是 (None, None)
def predict_single(model, img_float32, conf=0.25, max_horizontal_aspect=DEFAULT_MAX_HORIZONTAL_ASPECT):

    img_t = torch.from_numpy(img_float32).float().unsqueeze(0).expand(3, -1, -1).contiguous().unsqueeze(0).to(device)  # 灰度复制成三通道，(1, 3, H, W)
    with torch.no_grad():
        preds = model(img_t)
    pred  = (preds[0] if isinstance(preds, (list, tuple)) else preds).permute(0, 2, 1)  # (1, 候选框数, 4 个坐标 + 1 个置信度)
    box   = pred[0, :, :4]
    score = pred[0, :, 4]
    keep  = score > conf

    score_np, box_np = filter_inference_boxes(score[keep].cpu().numpy(), box[keep].cpu().numpy(), max_horizontal_aspect)
    if score_np is None: return None, None
    order = np.argsort(-score_np, kind="stable")

    return score_np[order], box_np[order]


# 把各图块的模型框换算成保存数据坐标下的爆发区域
#   tile_results : [(boxes, scores, 该图块起点的保存采样点号)]
#   time_factor  : 像素到保存采样点的倍率
#   freq_factor  : 像素到保存通道的倍率
#   nsamp, nchan : 保存数据的时间和频率长度，用来裁剪边界
#   return       : 区域字典的列表，键是 time_start、time_end、freq_start、freq_end、confidence
def boxes_to_regions_tiled(tile_results, time_factor, freq_factor, nsamp, nchan):

    regions = []
    for boxes, scores, t_offset in tile_results:
        if boxes is None: continue
        for (cx, cy, w, h), score in zip(boxes, scores):
            t_start = max(0, int((cx - w / 2) * time_factor) + int(t_offset))
            t_end   = min(nsamp, int((cx + w / 2) * time_factor) + int(t_offset))
            f_start = max(0, int((cy - h / 2) * freq_factor))
            f_end   = min(nchan, int((cy + h / 2) * freq_factor))
            if t_end <= t_start or f_end <= f_start: continue  # 末尾图块填充区里的伪框裁完会变成空区间
            regions.append({"time_start": t_start, "time_end": t_end, "freq_start": f_start, "freq_end": f_end, "confidence": float(score)})

    return regions


# 准备复核窗口显示的动态谱：每个通道除以自己的时间均值，再按画图倍率下采样；不屏蔽 RFI，不改原数组
#   return : 显示用的 (时间, 频率) 数组、对应的频率轴和采样间隔
def prepare_review_display(stokes_I, freq, time_reso, time_factor=1, freq_factor=1):

    plot_I       = np.asarray(stokes_I, dtype=np.float32).copy()
    plot_freq    = np.asarray(freq)
    plot_I      /= np.nanmean(plot_I, axis=0, keepdims=True) + 1e-8
    nsamp, nchan = plot_I.shape
    if time_factor > 1:
        nsamp  = nsamp // time_factor
        plot_I = np.nanmean(plot_I[: nsamp * time_factor].reshape(nsamp, time_factor, nchan), axis=1)
    if freq_factor > 1:
        nc        = nchan // freq_factor
        plot_I    = np.nanmean(plot_I[:, : nc * freq_factor].reshape(nsamp, nc, freq_factor), axis=2)
        plot_freq = plot_freq[: nc * freq_factor].reshape(nc, freq_factor).mean(axis=1)

    return plot_I, plot_freq, time_reso * time_factor


# 计算两面板图的显示数组和色标范围；大图的百分位要算数百毫秒，所以只用 NumPy，可以在后台线程里提前算好
#   return : 字典：image (频率, 时间)、profile (时间,)、vmin、vmax、freq、time_reso
def panel_data(stokes_I, freq, time_reso):

    image   = np.asarray(stokes_I, dtype=np.float32).T
    profile = np.nanmean(stokes_I, axis=1)
    finite  = image[np.isfinite(image)]
    if finite.size:
        vmin, vmax = np.percentile(finite, [5, 95])
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            vmin, vmax = float(np.median(finite)) - 1.0, float(np.median(finite)) + 1.0
    else:
        image      = np.zeros_like(image, dtype=np.float32)
        vmin, vmax = 0, 1

    return {"image": image, "profile": profile, "vmin": vmin, "vmax": vmax, "freq": np.asarray(freq), "time_reso": time_reso}


# 在 fig 上画标准的两面板：上面是时间轮廓，下面是动态谱；返回 (ax_profile, ax_spec)，不画爆发框
#   panel         : panel_data 的结果
#   profile_label : 时间轮廓的纵轴标签
#   interpolation : 动态谱的插值方式；复核窗口用 bilinear 减轻屏幕上的颗粒感，保存的图用默认值
#   subplot_spec  : 给出时把两面板嵌进这个区域，复核窗口用它在右侧并排放定标快视图
def render_two_panel(fig, panel, profile_label, interpolation=None, subplot_spec=None):

    nsamp       = panel["image"].shape[1]
    time_end_ms = nsamp * panel["time_reso"] * 1e3
    gs          = fig.add_gridspec(4, 1, hspace=0) if subplot_spec is None else subplot_spec.subgridspec(4, 1, hspace=0)
    ax_prof     = fig.add_subplot(gs[0, 0])
    ax_prof.step(np.arange(nsamp) * panel["time_reso"] * 1e3, panel["profile"], where="mid", color="royalblue", lw=0.8)
    ax_prof.set_xlim(0, time_end_ms)
    ax_prof.set_xticks([])
    ax_prof.set_ylabel(profile_label)
    ax_spec = fig.add_subplot(gs[1:, 0])
    ax_spec.imshow(
        panel["image"], aspect="auto", origin="lower", cmap="mako", vmin=panel["vmin"], vmax=panel["vmax"],
        extent=[0, time_end_ms, panel["freq"][0], panel["freq"][-1]], interpolation=interpolation,
    )
    ax_spec.set_xlabel("Time (ms)")
    ax_spec.set_ylabel("Frequency (MHz)")

    return ax_prof, ax_spec


# 在两个面板上画一个框：动态谱上的虚线矩形和时间轮廓上的阴影，返回 (rect, span)；两个角的先后顺序不限，单位是 ms 和 MHz
def draw_burst_box(ax_profile, ax_spec, t0_ms, t1_ms, f0_mhz, f1_mhz, edge, face, lw):

    t_lo, t_hi = (t0_ms, t1_ms) if t0_ms <= t1_ms else (t1_ms, t0_ms)
    f_lo, f_hi = (f0_mhz, f1_mhz) if f0_mhz <= f1_mhz else (f1_mhz, f0_mhz)
    rect       = patches.Rectangle((t_lo, f_lo), t_hi - t_lo, f_hi - f_lo, linewidth=lw, edgecolor=edge, facecolor="none", linestyle="--")
    ax_spec.add_patch(rect)

    return rect, ax_profile.axvspan(t_lo, t_hi, alpha=0.2, facecolor=face)


# 把一组爆发区域画到两个面板上，返回与 burst_regions 一一对应的 [(rect, span)]；label_conf=True 时在框上方写出置信度
def add_region_patches(ax_profile, ax_spec, burst_regions, freq, time_reso, label_conf=False, linewidth=1.0):

    nchan   = len(freq)
    artists = []
    for r in burst_regions:
        t0 = r["time_start"] * time_reso * 1e3
        t1 = r["time_end"] * time_reso * 1e3
        f0 = freq[np.clip(r["freq_start"], 0, nchan - 1)]
        f1 = freq[np.clip(r["freq_end"] - 1, 0, nchan - 1)]
        artists.append(draw_burst_box(ax_profile, ax_spec, t0, t1, f0, f1, edge="lime", face="steelblue", lw=linewidth))
        if label_conf: ax_spec.text(t0, max(f0, f1), f"{r['confidence']:.2f}", color="lime", fontsize=8, va="bottom")

    return artists


# 把鼠标拖出的矩形（时间 ms、频率 MHz，两个角的先后顺序不限）换算成爆发区域字典
def bbox_to_region(x0, y0, x1, y1, freq, time_reso, nsamp):

    t_end_ms   = nsamp * time_reso * 1e3
    f_lo, f_hi = min(freq[0], freq[-1]), max(freq[0], freq[-1])
    t_min      = np.clip(min(x0, x1), 0, t_end_ms)
    t_max      = np.clip(max(x0, x1), 0, t_end_ms)
    f_min      = np.clip(min(y0, y1), f_lo, f_hi)
    f_max      = np.clip(max(y0, y1), f_lo, f_hi)
    if freq[0] <= freq[-1]:
        f_start = int(np.searchsorted(freq, f_min, side="left"))
        f_end   = int(np.searchsorted(freq, f_max, side="right"))
    else:
        f_start = len(freq) - int(np.searchsorted(freq[::-1], f_max, side="right"))
        f_end   = len(freq) - int(np.searchsorted(freq[::-1], f_min, side="left"))

    return {
        "time_start" : int(t_min / (time_reso * 1e3)),
        "time_end"   : min(nsamp, int(np.ceil(t_max / (time_reso * 1e3)))),
        "freq_start" : f_start,
        "freq_end"   : f_end,
        "confidence" : 1.0,
    }


# 保存一张诊断图：动态谱加检测框。在后台写回线程里调用，所以直接用 Figure，不经过 pyplot，碰不到复核窗口所在的 GUI 后端
def plot_detection(stokes_I, freq, time_reso, burst_regions, save_path):

    fig              = Figure(figsize=TWO_PANEL_FIGSIZE)
    ax_prof, ax_spec = render_two_panel(fig, panel_data(stokes_I, freq, time_reso), "Flux (Jy)")
    add_region_patches(ax_prof, ax_spec, burst_regions, freq, time_reso, label_conf=True)
    fig.align_labels()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")


# 复核窗口的回调。ui 是 review_interactive 里建的字典，保存图窗对象和交互状态

# 把显示像素坐标限制在动态谱坐标轴内，离边框不足 REVIEW_EDGE_SNAP_PX 时吸附到边框
def snap_to_spec(ui, x, y):

    bbox    = ui["ax_spec"].bbox
    tol     = REVIEW_EDGE_SNAP_PX * ui["canvas"].device_pixel_ratio
    snapped = []
    for value, lo, hi in ((x, bbox.x0, bbox.x1), (y, bbox.y0, bbox.y1)):
        value = min(max(value, lo), hi)
        if value - lo <= tol: value = lo
        elif hi - value <= tol: value = hi
        snapped.append(value)

    return tuple(snapped)


# 重画用户框所在的叠加层：恢复缓存的底图再叠画，不重新渲染整幅动态谱
def refresh_user_boxes(ui):

    if ui["background"] is None:  # 后端不支持 blit 时没有底图缓存，直接完整重绘
        ui["canvas"].draw_idle()
        return
    ui["canvas"].restore_region(ui["background"])
    for _, rect, span in ui["user_boxes"]:
        ui["fig"].draw_artist(rect)
        ui["fig"].draw_artist(span)
    ui["canvas"].blit(ui["fig"].bbox)  # blit 整幅画布：刷新起点在画布原点，系统缩放不是整数倍时也不会错位


# 每次完整重绘（首次显示、缩放窗口等）之后：更新底图缓存，并补画用户框
def on_draw(event, ui):

    ui["background"] = ui["canvas"].copy_from_bbox(ui["fig"].bbox)
    for _, rect, span in ui["user_boxes"]:
        ui["fig"].draw_artist(rect)
        ui["fig"].draw_artist(span)


# 按下鼠标：右键撤销最近画的一个用户框；左键在动态谱内或边框外侧附近按下时开始拖框
def on_mouse_press(event, ui):

    if event.button == MouseButton.RIGHT:
        if not ui["user_boxes"]: return
        _, rect, span = ui["user_boxes"].pop()
        rect.remove()
        span.remove()
        refresh_user_boxes(ui)
        return
    if event.button != MouseButton.LEFT or ui["canvas"].widgetlock.locked(): return  # 工具栏处于平移或缩放模式时不拦截左键

    # 起点按显示像素判断，按在刻度区或上面板底边附近也能从边框起画
    grab = REVIEW_EDGE_GRAB_PX * ui["canvas"].device_pixel_ratio
    if ui["ax_spec"].bbox.padded(grab).contains(event.x, event.y): ui["drag_start"] = snap_to_spec(ui, event.x, event.y)


# 拖动鼠标：刷新橡皮筋预览框，鼠标拖出坐标轴时预览框停在边框上
def on_mouse_move(event, ui):

    if ui["drag_start"] is None or ui["toolbar"] is None: return
    ui["toolbar"].draw_rubberband(event, *ui["drag_start"], *snap_to_spec(ui, event.x, event.y))


# 松开左键：收起预览框；拖出的范围足够大时记为一个用户框并立即回显
def on_mouse_release(event, ui):

    if event.button != MouseButton.LEFT or ui["drag_start"] is None: return
    start, end       = ui["drag_start"], snap_to_spec(ui, event.x, event.y)
    ui["drag_start"] = None
    if ui["toolbar"] is not None: ui["toolbar"].remove_rubberband()
    min_px = REVIEW_MIN_BOX_PX * ui["canvas"].device_pixel_ratio
    if abs(end[0] - start[0]) < min_px or abs(end[1] - start[1]) < min_px: return

    # 显示像素换成 (ms, MHz)：未缩放时坐标轴端点对齐到保存数据的完整范围，贴边拖拽不会因画图下采样丢掉边缘通道
    bbox   = ui["ax_spec"].bbox
    xa, xb = ui["full_xlim"] if np.allclose(ui["ax_spec"].get_xlim(), ui["plot_xlim"]) else ui["ax_spec"].get_xlim()
    ya, yb = ui["full_ylim"] if np.allclose(ui["ax_spec"].get_ylim(), ui["plot_ylim"]) else ui["ax_spec"].get_ylim()
    x0, x1 = (xa * (1 - fx) + xb * fx for fx in ((start[0] - bbox.x0) / bbox.width, (end[0] - bbox.x0) / bbox.width))
    y0, y1 = (ya * (1 - fy) + yb * fy for fy in ((start[1] - bbox.y0) / bbox.height, (end[1] - bbox.y0) / bbox.height))

    # 第一次拖框：清掉模型框，切到手动重画。模型框和标题是常规图元，这一次要完整重绘，之后只刷新叠加层
    switch_from_model = ui["showing_model"]
    if switch_from_model:
        for rect, span in ui["model_artists"]:
            rect.remove()
            span.remove()
        ui["showing_model"] = False
        ui["ax_prof"].set_title(TITLE_DRAW, fontsize=10, pad=6)

    # 用户框用黄色虚线和金色阴影，与模型框的绿色、蓝色区分；设为 animated 后不参与常规重绘
    rect, span = draw_burst_box(ui["ax_prof"], ui["ax_spec"], x0, x1, y0, y1, edge="yellow", face="gold", lw=1.5)
    rect.set_animated(ui["use_blit"])
    span.set_animated(ui["use_blit"])
    ui["user_boxes"].append(((x0, y0, x1, y1), rect, span))
    if switch_from_model: ui["canvas"].draw_idle()
    else: refresh_user_boxes(ui)


# 按键：Enter 接受当前的框，x 记为无爆发，q 或 Esc 退出整批处理；只记下指令并结束事件循环，怎么保存由 review_interactive 决定
def on_key(event, ui):

    command = {"enter": "accept", "return": "accept", "x": "empty", "q": "quit", "escape": "quit"}.get((event.key or "").lower())
    if command is not None:
        ui["command"] = command
        ui["canvas"].stop_event_loop()


# 关闭窗口：视为接受当前结果，误关不会中断整批处理
def on_close(event, ui):

    if ui["command"] is None:
        ui["command"] = "accept"
        ui["canvas"].stop_event_loop()


# 显示动态谱，供人工确认或重新标注爆发位置
#   panel                : panel_data 的结果，复核窗口显示的数据
#   freq, time_reso      : 保存数据的频率轴和采样间隔，用来画模型框、把拖框结果换算回采样点和通道
#   nsamp                : 保存数据的时间长度
#   burst_regions        : 模型给出的区域；None 或空表示纯手工标注
#   reference_image_path : 配套的定标快视图，显示在窗口右侧作只读参考
#   window_title         : 窗口标题，用来显示批处理进度
#   return               : 确认的区域列表；[] 表示这个文件没有爆发；None 表示用户要求退出整批处理
# 操作：Enter 接受当前的框；x 标为无爆发；左键拖拽画框（第一次拖拽会清掉模型框，可以连续画多个）；右键撤销最近画的框；q 或 Esc 退出；关闭窗口等同 Enter
def review_interactive(panel, freq, time_reso, nsamp, burst_regions=None, reference_image_path=None, window_title=None):

    # 1. 布局：有参考图时只横向加宽窗口，左侧交互面板大小不变
    burst_regions   = burst_regions or []
    reference_image = None
    if reference_image_path is not None:
        try:
            reference_image = plt.imread(reference_image_path)
        except (OSError, ValueError) as exc:
            print(f"  [警告] 无法读取参考图 {reference_image_path}: {exc}")
    if reference_image is None:
        fig        = plt.figure(figsize=(6, 6), dpi=110)
        panel_area = None
    else:
        fig        = plt.figure(figsize=REFERENCE_REVIEW_FIGSIZE, dpi=110, constrained_layout=True)  # 嵌套布局交给 constrained layout，tight_layout 会挤压右侧参考图
        outer      = fig.add_gridspec(1, 2, width_ratios=(1.08, 0.92), wspace=0.08)
        panel_area = outer[0]
    ax_prof, ax_spec = render_two_panel(fig, panel, "Normalized I", interpolation="bilinear", subplot_spec=panel_area)
    if reference_image is not None:
        ax_reference = fig.add_subplot(outer[1])
        ax_reference.imshow(reference_image)
        ax_reference.set_axis_off()
        ax_reference.set_title("Calibration reference\n" + os.path.basename(reference_image_path), fontsize=8, pad=6)
    ax_prof.set_title(TITLE_REVIEW if burst_regions else TITLE_DRAW, fontsize=10, pad=6)  # 标题挂在上面板，才会出现在窗口顶端

    # 2. 交互状态和图窗对象，回调都从这里读写
    canvas = fig.canvas
    if window_title is not None and canvas.manager is not None: canvas.manager.set_window_title(window_title)
    ui = {
        "fig"           : fig,
        "canvas"        : canvas,
        "ax_prof"       : ax_prof,
        "ax_spec"       : ax_spec,
        "plot_xlim"     : ax_spec.get_xlim(),
        "plot_ylim"     : ax_spec.get_ylim(),
        "full_xlim"     : (0.0, float(nsamp * time_reso * 1e3)),
        "full_ylim"     : (float(freq[0]), float(freq[-1])),
        "toolbar"       : getattr(canvas.manager, "toolbar", None),  # 拖拽预览用工具栏的原生橡皮筋框，由 GUI 直接画在画布上方，不触发 Matplotlib 重绘
        "use_blit"      : canvas.supports_blit,                      # 支持 blit 时用户框不参与常规重绘，增删框只恢复底图再叠画
        "model_artists" : add_region_patches(ax_prof, ax_spec, burst_regions, freq, time_reso, linewidth=1.5),  # 模型框的图元，第一次拖框时整体清掉
        "command"       : None,                                      # 结束指令：accept、empty 或 quit
        "showing_model" : bool(burst_regions),                       # 当前显示的还是不是模型框
        "user_boxes"    : [],                                        # 用户画的框：((x0, y0, x1, y1), 矩形, 阴影)，坐标是 ms 和 MHz
        "drag_start"    : None,                                      # 拖拽起点的显示像素坐标，没在拖拽时是 None
        "background"    : None,                                      # 最近一次完整重绘后、不含用户框的画布缓存
    }
    handlers = {
        "key_press_event": on_key, "close_event": on_close,
        "button_press_event": on_mouse_press, "motion_notify_event": on_mouse_move, "button_release_event": on_mouse_release,
    }
    if ui["use_blit"]: handlers["draw_event"] = on_draw
    cids = [canvas.mpl_connect(name, partial(func, ui=ui)) for name, func in handlers.items()]

    # 3. 显示窗口并等待指令。首次绘制在 pause 里完成，这期间已经按键或关窗时不能再进入事件循环，否则窗口关掉后会一直卡住
    if reference_image is None:
        fig.tight_layout(pad=0.8)
        fig.subplots_adjust(hspace=0)  # tight_layout 会覆盖 GridSpec 的 hspace=0，重新贴紧上下两个面板
    plt.show(block=False)
    window = getattr(canvas.manager, "window", None)
    try:  # Windows/Qt 下把窗口提到前台；后端不支持或窗口已关时跳过
        for method in ("showNormal", "raise_", "activateWindow"):
            if hasattr(window, method): getattr(window, method)()
    except Exception:
        pass
    plt.pause(0.2)
    try:
        if ui["command"] is None: canvas.start_event_loop(timeout=0)
    finally:
        for cid in cids: canvas.mpl_disconnect(cid)
    plt.close(fig)

    # 4. 按指令返回：没拖过框就接受模型结果；拖过框就用用户画的框，允许一个都没有
    if ui["command"] == "quit": return None
    if ui["command"] == "empty": return []
    if ui["showing_model"]: return burst_regions

    return [bbox_to_region(*box, freq, time_reso, nsamp) for box, _, _ in ui["user_boxes"]]


# 读入一个定标 H5，按模式跑模型，并准备复核窗口的显示数据。只读文件和做数组计算，不碰 GUI，可以在后台线程里预取下一个文件
#   mode   : auto 全自动，semi-auto 模型加人工复核，manual 纯手工；manual 不跑模型，model 可以是 None
#   return : 字典：iquv (4, 时间, 频率)、freq、time_reso、npol、burst_regions（manual 为 None）、panel 和 reference_image_path（auto 为 None）
def load_detection_input(h5_path, model, conf, mode, max_horizontal_aspect):

    with h5py.File(h5_path, "r") as f:
        iquv             = f["data"][...]
        freq             = f["freq"][...]
        time_reso        = float(f.attrs["time_reso"])
        npol             = int(f.attrs["npol"])
        plot_time_factor = max(1, int(f.attrs["plot_down_time"]) // int(f.attrs["down_time"]))  # 定标快视图相对保存数据的下采样倍率
        plot_freq_factor = max(1, int(f.attrs["plot_down_freq"]) // int(f.attrs["down_freq"]))
    stokes_I     = iquv[0]
    nsamp, nchan = stokes_I.shape

    # 检测的时间下采样与定标快视图一致
    burst_regions = None
    if mode != "manual":
        tiles, offsets, time_factor, freq_factor = prepare_image_tiles(stokes_I, plot_time_factor)
        if len(tiles) > 1: print(f"    [{os.path.basename(h5_path)}] 长数据: 分 {len(tiles)} 个 tile 推理 (time_factor={time_factor}, freq_factor={freq_factor})")
        tile_results = []
        for tile, offset in zip(tiles, offsets):
            scores, boxes = predict_single(model, tile, conf=conf, max_horizontal_aspect=max_horizontal_aspect)
            tile_results.append((boxes, scores, offset))
        burst_regions = boxes_to_regions_tiled(tile_results, time_factor, freq_factor, nsamp, nchan)

    # 复核窗口的显示数据在这里算好，复核时只剩绘图。配套的快视图与 H5 同目录：name_cal.h5 对应 name.jpg，也接受 name_cal.jpg
    panel = reference_image_path = None
    if mode != "auto":
        panel                = panel_data(*prepare_review_display(stokes_I, freq, time_reso, plot_time_factor, plot_freq_factor))
        stem                 = os.path.splitext(h5_path)[0]
        reference_image_path = next((path for path in (stem.removesuffix("_cal") + ".jpg", stem + ".jpg") if os.path.isfile(path)), None)

    return {
        "iquv": iquv, "freq": freq, "time_reso": time_reso, "npol": npol,
        "burst_regions": burst_regions, "panel": panel, "reference_image_path": reference_image_path,
    }


# 把确认的爆发区域写进 H5，并用非 burst 时段重新标记 RFI
#   iquv          : (4, 时间, 频率) 的定标数据
#   burst_regions : 确认的区域列表，采样点范围已经裁剪到 [0, 时间长度]
#   rfi_fft       : True 用 FFT 方法，False 用熵方法
#   npol          : 原始观测的偏振路数；四路时在 Stokes I 和 V 上各找一遍 RFI 取并集，两路时只用 Stokes I
#   return        : rfi_channel (频率,)、RFI 像素比例、抹掉 RFI 并减去基线的 Stokes I（画诊断图用）
def write_detection_results(h5_path, iquv, burst_regions, rfi_fft=False, npol=4):

    # 非 burst 采样点作为噪声；整段都被标成 burst 时退回到全部采样点
    work            = np.asarray(iquv, dtype=np.float32)
    _, nsamp, nchan = work.shape
    noise_mask      = np.ones(nsamp, dtype=bool)
    for region in burst_regions: noise_mask[max(0, region["time_start"]) : min(nsamp, region["time_end"])] = False
    if not np.any(noise_mask): noise_mask[:] = True

    # 各通道减去噪声时段的中值后找 RFI
    work                       = work - np.nanmedian(work[:, noise_mask, :], axis=1, keepdims=True)
    rfi_channel_i, rfi_pixel_i = cal_rfi(work[0], noise_mask, down_time=1, down_freq=1, fft=rfi_fft)
    if npol == 4:
        rfi_channel_v, rfi_pixel_v = cal_rfi(work[3], noise_mask, down_time=1, down_freq=1, fft=rfi_fft)
    else:
        rfi_channel_v, rfi_pixel_v = np.zeros(nchan, dtype=bool), np.zeros((nsamp, nchan), dtype=bool)
    rfi_channel              = rfi_channel_i | rfi_channel_v
    rfi_mask                 = rfi_pixel_i | rfi_pixel_v
    rfi_mask[:, rfi_channel] = True
    rfi_fraction             = float(rfi_mask.mean())
    plot_I                   = work[0].copy()
    plot_I[rfi_mask]         = np.nan

    # 写回 H5；定标阶段的 rfi_mask、rfi_channel 保持不动
    with h5py.File(h5_path, "a") as f:
        f.attrs["bursts"] = json.dumps(burst_regions, ensure_ascii=False)
        for name, data in (("burst_rfi_mask", rfi_mask), ("burst_rfi_channel", rfi_channel)):
            if name in f: del f[name]
            f.create_dataset(name, data=data)
        f.attrs["burst_rfi_fraction"]           = rfi_fraction
        f.attrs["burst_rfi_channel_count"]      = int(np.sum(rfi_channel))
        f.attrs["burst_rfi_noise_sample_count"] = int(np.sum(noise_mask))
        f.attrs["burst_rfi_method"]             = "fft" if rfi_fft else "entropy"
        f.attrs["burst_rfi_source"]             = "burst_detect"

    return rfi_channel, rfi_fraction, plot_I


# 完成一个已确认的文件：写回 H5、保存诊断图、把记录落盘到 detections.json
#   在后台写回线程里运行；处理期间 detections 和 done_keys 只由这个线程修改，主线程等写回全部结束后才读
def write_back(h5_path, record_key, file_input, burst_regions, plot_dir, rfi_fft, detections, done_keys, det_path):

    rfi_channel, rfi_fraction, plot_I = write_detection_results(h5_path, file_input["iquv"], burst_regions, rfi_fft=rfi_fft, npol=file_input["npol"])
    os.makedirs(plot_dir, exist_ok=True)
    plot_detection(
        plot_I, file_input["freq"], file_input["time_reso"], burst_regions,
        os.path.join(plot_dir, os.path.splitext(os.path.basename(h5_path))[0] + "_det.png"),
    )
    print(f"  [{os.path.basename(h5_path)}] 检测后 RFI: {int(np.sum(rfi_channel))} 通道, {rfi_fraction * 100:.1f}% mask")

    # 每个文件落盘一次，先写临时文件再改名；中途中断不会丢已经标好的进度
    detections[record_key] = {"bursts": burst_regions, "has_burst": len(burst_regions) > 0}
    done_keys.add(record_key)
    with open(det_path + ".tmp", "w") as f:
        json.dump(detections, f, indent=2)
    os.replace(det_path + ".tmp", det_path)


if __name__ == "__main__":

    # 1. 命令行参数
    parser = argparse.ArgumentParser(description="YOLO 爆发检测")
    parser.add_argument("--cal-dir", default="./cal/", help="定标 h5 文件目录，递归查找 *_cal.h5")
    parser.add_argument("--model-path", default=str(DEFAULT_DETECTOR_MODEL), help="YOLO 权重文件路径")
    parser.add_argument("--model-name", default="yolo11n", help="YOLO 模型配置名")
    parser.add_argument("--output-dir", default=None, help="输出目录；默认写到 <cal-dir>/detections")
    parser.add_argument("--conf", default=0.25, type=float, help="置信度阈值")
    parser.add_argument("--max-horizontal-aspect", default=DEFAULT_MAX_HORIZONTAL_ASPECT, type=float, help="过滤 width/height 超过该值的横向模型框")
    parser.add_argument("--mode", default="semi-auto", choices=["auto", "semi-auto", "manual"], help="auto=全自动; semi-auto=YOLO+人工审查（默认）; manual=纯手工标记")
    parser.add_argument("--max-files", default=None, type=int, help="最多处理多少个文件（调试用）")
    parser.add_argument("--rfi-fft", action="store_true", help="检测确认后写入 H5 的 RFI 改用 FFT 法")
    args = parser.parse_args()
    if args.max_horizontal_aspect <= 0: parser.error("--max-horizontal-aspect 必须大于 0")
    if args.output_dir is None: args.output_dir = os.path.join(args.cal_dir, "detections")

    # 2. 加载模型（manual 模式不需要），找出定标文件
    model    = None if args.mode == "manual" else load_yolo_model(args.model_path, args.model_name)
    h5_files = sorted(glob.glob(os.path.join(args.cal_dir, "**", "*_cal.h5"), recursive=True))
    if args.max_files is not None: h5_files = h5_files[: args.max_files]
    if not h5_files:
        print(f"未找到 *_cal.h5 文件: {args.cal_dir}")
        raise SystemExit(0)
    print(f"找到 {len(h5_files)} 个定标文件")

    # 3. 读入已有记录：detections.json 里有键的文件直接跳过，空的爆发列表也算复核过
    os.makedirs(args.output_dir, exist_ok=True)
    plot_dir   = os.path.join(args.output_dir, "plots")
    det_path   = os.path.join(args.output_dir, "detections.json")
    detections = {}  # 文件相对 --cal-dir 的路径 -> {"bursts": 区域列表, "has_burst": 是否有爆发}
    if os.path.exists(det_path):
        with open(det_path) as f:
            detections = json.load(f)
        print(f"  已载入 {len(detections)} 条历史记录")
    pending, done_keys = [], set()
    for h5_path in h5_files:
        record_key = os.path.relpath(h5_path, args.cal_dir).replace(os.sep, "/")
        if record_key in detections:
            done_keys.add(record_key)
            print(f"  [{os.path.basename(h5_path)}] 跳过 (已有记录)")
        else:
            pending.append((h5_path, record_key))
    print(f"共 {len(h5_files)} 个文件: 已完成 {len(done_keys)} 个, 待{'检测' if args.mode == 'auto' else '标记'} {len(pending)} 个")
    if args.mode == "semi-auto": print("  图窗内按 Enter 接受模型框, 按 x 标为无爆发, 鼠标左键拖拽即重画 (右键撤销), q/Esc 退出。")
    if args.mode == "manual": print("  在图窗中拖拽鼠标左键画爆发框, 按 x 标为无爆发, 右键撤销最近一框, 画完按 Enter, q/Esc 退出。")

    # 4. 逐个文件检测和复核。loader 预取下一个文件，writer 完成上一个文件的写回；各只有一个线程，文件按顺序处理，内存里最多多留一个预取文件
    quit_requested = False
    with ThreadPoolExecutor(max_workers=1) as loader, ThreadPoolExecutor(max_workers=1) as writer:
        loading = deque(loader.submit(load_detection_input, h5_path, model, args.conf, args.mode, args.max_horizontal_aspect) for h5_path, _ in pending[:1])
        writing = deque()
        for index, (h5_path, record_key) in enumerate(pending, start=1):
            if index < len(pending):
                loading.append(loader.submit(load_detection_input, pending[index][0], model, args.conf, args.mode, args.max_horizontal_aspect))
            fname    = os.path.basename(h5_path)
            progress = f"[{index}/{len(pending)}] {fname}"
            print(f"  {progress}")
            file_input = loading.popleft().result()
            if args.mode == "auto":
                burst_regions = file_input["burst_regions"] or []
            else:
                burst_regions = review_interactive(
                    file_input["panel"], file_input["freq"], file_input["time_reso"], file_input["iquv"].shape[1],
                    file_input["burst_regions"],
                    reference_image_path=file_input["reference_image_path"], window_title=progress,
                )
                if burst_regions is None:  # 用户要求退出：当前文件不提交写回，下次从它继续；已提交的照常写完
                    quit_requested = True
                    break
            print(f"  [{fname}] 检测到 {len(burst_regions)} 个爆发")
            while writing and (len(writing) >= MAX_PENDING_WRITES or writing[0].done()): writing.popleft().result()  # 排队已满时等最早的写回结束，顺带抛出已完成写回里的异常
            writing.append(writer.submit(write_back, h5_path, record_key, file_input, burst_regions, plot_dir, args.rfi_fft, detections, done_keys, det_path))
        for future in writing: future.result()

    # 5. 汇总
    n_with = sum(bool(detections[key]["has_burst"]) for key in done_keys)
    if quit_requested:
        print(f"\n[退出] 当前进度已保存: {det_path}")
        print(f"已处理 {len(done_keys)}/{len(h5_files)} 个文件，其中 {n_with} 个检测到爆发")
    else:
        print(f"[OK] 检测结果已保存: {det_path}")
        print(f"\n完成: {n_with}/{len(h5_files)} 个文件检测到爆发")

# fmt: on
