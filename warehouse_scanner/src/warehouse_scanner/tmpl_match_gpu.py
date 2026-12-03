"""GPU（torch FFT）版掩码模板匹配，语义对齐 cv2.matchTemplate(mask=..., TM_CCOEFF_NORMED)。

对齐依据 OpenCV templmatch.cpp（TM_CCOEFF 分支）：
- 8U 掩码先 threshold(>0) 二值化，单通道掩码复制到每个通道
- t̄_c = Σ(M·T_c)/ΣM（逐通道），num = Σ_c corr(I_c, M·(T_c - t̄_c))
- norm_templx = ‖M·(T_c - t̄_c)‖₂（跨通道）
- norm_imgx = sqrt(Σ_c [corr(I_c², M) - corr(I_c, M)²/ΣM])
- res = num / (norm_templx · norm_imgx)

每个尺度的取峰、抑制邻域、阈值判定与 tmpl_annotate.match_template 一致；NMS 与标签写出复用 tmpl_annotate。
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from warehouse_scanner.tmpl_annotate import (
    DEFAULT_CLASSES_JSON,
    load_classes,
    nms,
    resolve_template_path,
)

SMOOTH_LIMIT = 2_000_000


def next_smooth(n: int) -> int:
    """返回 >= n 的最小 5-光滑数（只含因子 2/3/5），cuFFT 在这种长度上最快。"""
    candidates = []
    p2 = 1
    while p2 <= SMOOTH_LIMIT:
        p3 = p2
        while p3 <= SMOOTH_LIMIT:
            p5 = p3
            while p5 <= SMOOTH_LIMIT:
                if p5 >= n:
                    candidates.append(p5)
                p5 *= 5
            p3 *= 3
        p2 *= 2
    return min(candidates)


class GpuMatcher:
    def __init__(self, image_bgr: np.ndarray, device: str = "cuda") -> None:
        self.height, self.width = image_bgr.shape[:2]
        self.device = device
        self.image = torch.from_numpy(np.ascontiguousarray(image_bgr)).permute(2, 0, 1).float().to(device)
        self.image_sq = self.image * self.image
        self._cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def image_spectra(self, kh: int, kw: int) -> tuple[torch.Tensor, torch.Tensor]:
        hp, wp = next_smooth(self.height + kh - 1), next_smooth(self.width + kw - 1)
        if (hp, wp) not in self._cache:
            pad = (0, wp - self.width, 0, hp - self.height)
            fi = torch.fft.rfft2(torch.nn.functional.pad(self.image[None], pad), s=(hp, wp))[0]
            fi2 = torch.fft.rfft2(torch.nn.functional.pad(self.image_sq[None], pad), s=(hp, wp))[0]
            self._cache[(hp, wp)] = (fi, fi2)
            if len(self._cache) > 4:  # 频域缓存很占显存，只保留最近几种尺度
                self._cache.pop(next(iter(self._cache)))
        return self._cache[(hp, wp)]

    def match(self, kernels: torch.Tensor, masks: torch.Tensor, sum_m: torch.Tensor,
              norm_templx: torch.Tensor, kh: int, kw: int) -> torch.Tensor:
        """返回 (n, H-kh+1, W-kw+1) 的 NCC 响应图。"""
        hp, wp = next_smooth(self.height + kh - 1), next_smooth(self.width + kw - 1)
        pad = (0, wp - kw, 0, hp - kh)
        fk = torch.fft.rfft2(torch.nn.functional.pad(kernels[None], pad), s=(hp, wp))[0]
        fm = torch.fft.rfft2(torch.nn.functional.pad(masks[None], pad), s=(hp, wp))[0]
        fi, fi2 = self.image_spectra(kh, kw)
        num = torch.fft.irfft2((fi[None] * torch.conj(fk)).sum(1), s=(hp, wp))
        corr_i2m = torch.fft.irfft2(fi2[None] * torch.conj(fm), s=(hp, wp))
        corr_im = torch.fft.irfft2(fi[None] * torch.conj(fm), s=(hp, wp))
        variance = (corr_i2m - corr_im * corr_im / sum_m[:, None, None, None]).sum(1)
        valid = variance > 1e-6
        denominator = torch.sqrt(variance.clamp_min(0)) * norm_templx[:, None, None]
        result = torch.where(valid, num / denominator.clamp_min(1e-12), torch.tensor(-1.0, device=self.device))
        out_h, out_w = self.height - kh + 1, self.width - kw + 1
        return result[:, :out_h, :out_w]


def extract_peaks(result: torch.Tensor, width: int, height: int, threshold: float) -> list[tuple[int, int, int, float]]:
    """复刻 match_template 的取峰循环：取最大值、达标则记录并把 ±半尺寸的邻域置 -1。"""
    count, rows, cols = result.shape
    peaks: list[tuple[int, int, int, float]] = []
    active = torch.ones(count, dtype=torch.bool, device=result.device)
    row_axis = torch.arange(rows, device=result.device)[:, None]
    col_axis = torch.arange(cols, device=result.device)[None, :]
    while bool(active.any()):
        values, indices = result.reshape(count, -1).max(dim=1)
        chosen = torch.nonzero(active & (values >= threshold)).flatten()
        if chosen.numel() == 0:
            break
        for index in chosen.tolist():
            flat = int(indices[index])
            y, x = flat // cols, flat % cols
            peaks.append((index, x, y, float(values[index])))
            suppress = ((row_axis - y).abs() <= height // 2) & ((col_axis - x).abs() <= width // 2)
            result[index] = torch.where(suppress, torch.tensor(-1.0, device=result.device), result[index])
        active = values >= threshold
    return peaks


def build_kernels(resized: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """按 OpenCV 语义生成 M·(T - t̄_c) 核、M 核，以及 ΣM 与 ‖M(T-t̄)‖。"""
    mask = (resized[:, :, 3] > 0).astype(np.float32)
    bgr = resized[:, :, :3].astype(np.float32)
    sum_m = float(mask.sum())
    if sum_m == 0:
        return np.zeros((3, *mask.shape), np.float32), mask[None], 0.0, 0.0
    mask3 = mask[:, :, None]
    mean_per_channel = (mask3 * bgr).reshape(-1, 3).sum(0) / sum_m
    centered = mask3 * (bgr - mean_per_channel)
    norm_templx = float(np.sqrt((centered * centered).sum()))
    return centered.transpose(2, 0, 1), mask[None], sum_m, norm_templx


def exact_ncc_at(image_bgr: np.ndarray, resized: np.ndarray, x: int, y: int) -> float:
    """在掩码像素上用 float64 直接算一次 NCC，复核 GPU(float32 FFT) 的峰值。

    平坦窗口的方差来自 E[x^2]-E[x]^2 的大数相减，float32 下会完全抵消并虚增得分；
    这里按 OpenCV 的逐通道去均值定义精确重算，作为是否过阈值的最终依据。
    """
    mask = resized[:, :, 3] > 0
    window = image_bgr[y:y + resized.shape[0], x:x + resized.shape[1]][mask].astype(np.float64)
    template = resized[:, :, :3][mask].astype(np.float64)
    if window.shape[0] == 0:
        return -1.0
    centered_window = window - window.mean(axis=0)
    centered_template = template - template.mean(axis=0)
    denominator = float(np.sqrt((centered_window * centered_window).sum()
                                * (centered_template * centered_template).sum()))
    if denominator <= 1e-12:
        return -1.0
    return float((centered_window * centered_template).sum()) / denominator


def annotate_gpu(image_path: Path, templates: list[Path], labels_dir: Path,
                 threshold: float = 0.7, scale_range: tuple[float, float] = (0.25, 1.05),
                 scale_step: float = 0.01, nms_iou: float = 0.3,
                 classes_json: Path = DEFAULT_CLASSES_JSON, chunk: int = 16,
                 verify_margin: float = 0.05, device: str = "cuda") -> list[dict]:
    """与 tmpl_annotate.annotate 同参数同输出的 GPU 版本，结果写入 labels_dir/<stem>.txt。"""
    id_by_name, name_by_id = load_classes(classes_json)
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"无法读取目标图片: {image_path}")
    img_h, img_w = image_bgr.shape[:2]

    by_size: dict[tuple[int, int], list[tuple[Path, np.ndarray]]] = defaultdict(list)
    for template_path in templates:
        resolved = resolve_template_path(template_path)
        if resolved.name not in id_by_name:
            raise ValueError(f"模板不在 {classes_json.name} 中: {template_path}")
        data = cv2.imread(str(resolved), cv2.IMREAD_UNCHANGED)
        if data is None:
            raise FileNotFoundError(f"无法读取模板图片: {resolved}")
        if data.ndim != 3 or data.shape[2] != 4:
            raise ValueError(f"模板必须为带 Alpha 通道的 BGRA 图像: {resolved}")
        by_size[(data.shape[0], data.shape[1])].append((resolved, data))

    matcher = GpuMatcher(image_bgr, device=device)
    candidates: list[dict] = []
    scales = np.arange(scale_range[0], scale_range[1] + 1e-9, scale_step)
    for scale in scales:
        for (base_h, base_w), items in by_size.items():
            width = max(1, round(base_w * scale))
            height = max(1, round(base_h * scale))
            if width > img_w or height > img_h:
                continue
            for start in range(0, len(items), chunk):
                group = items[start:start + chunk]
                centered_list, mask_list, sums, norms, kept, raws = [], [], [], [], [], []
                for index, (template_file, data) in enumerate(group):
                    resized = cv2.resize(data, (width, height),
                                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
                    centered, mask, sum_m, norm_templx = build_kernels(resized)
                    if sum_m == 0:
                        continue
                    if norm_templx < 1e-4:
                        # OpenCV 在这种零方差模板下会把整张响应图置 1，等价实现无从判定，直接跳过
                        warnings.warn(f"跳过零方差模板: {template_file.name} scale={scale:.2f}")
                        continue
                    centered_list.append(centered)
                    mask_list.append(mask)
                    sums.append(sum_m)
                    norms.append(norm_templx)
                    kept.append(index)
                    raws.append(resized)
                if not centered_list:
                    continue
                kernels = torch.from_numpy(np.stack(centered_list)).to(device)
                masks = torch.from_numpy(np.stack(mask_list)).to(device)
                sum_tensor = torch.tensor(sums, dtype=torch.float32, device=device)
                norm_tensor = torch.tensor(norms, dtype=torch.float32, device=device)
                result = matcher.match(kernels, masks, sum_tensor, norm_tensor, height, width)
                peaks = extract_peaks(result, width, height, max(-1.0, threshold - verify_margin))
                for kernel_index, x, y, _ in peaks:
                    exact = exact_ncc_at(image_bgr, raws[kernel_index], x, y)
                    if exact < threshold:
                        continue
                    source = group[kept[kernel_index]]
                    class_id = id_by_name[source[0].name]
                    candidates.append({
                        "x": x, "y": y, "width": width, "height": height,
                        "score": exact, "scale": float(scale),
                        "class_id": class_id, "name": name_by_id[class_id],
                    })
                del kernels, masks, result

    detections = nms(candidates, nms_iou)
    labels_dir = Path(labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for detection in detections:
        cx = (detection["x"] + detection["width"] / 2) / img_w
        cy = (detection["y"] + detection["height"] / 2) / img_h
        w = detection["width"] / img_w
        h = detection["height"] / img_h
        lines.append(f"{detection['class_id']} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    (labels_dir / f"{Path(image_path).stem}.txt").write_text(
        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
    )
    return detections


def main() -> None:
    import argparse
    import time

    parser = argparse.ArgumentParser(description="GPU 版模板匹配标注（对齐 cv2 masked TM_CCOEFF_NORMED）")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--templates", type=Path, nargs="+", required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--classes-json", type=Path, default=DEFAULT_CLASSES_JSON)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--scale-min", type=float, default=0.25)
    parser.add_argument("--scale-max", type=float, default=1.05)
    parser.add_argument("--scale-step", type=float, default=0.01)
    parser.add_argument("--nms-iou", type=float, default=0.3)
    parser.add_argument("--chunk", type=int, default=16)
    parser.add_argument("--verify-margin", type=float, default=0.05,
                        help="GPU 取峰阈值下探幅度，峰值再用 float64 精确复核到 --threshold")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    started = time.monotonic()
    detections = annotate_gpu(
        args.image, args.templates, args.labels_dir, threshold=args.threshold,
        scale_range=(args.scale_min, args.scale_max), scale_step=args.scale_step,
        nms_iou=args.nms_iou, classes_json=args.classes_json, chunk=args.chunk,
        verify_margin=args.verify_margin, device=args.device,
    )
    print(f"RESULT elapsed={time.monotonic() - started:.1f}s boxes={len(detections)}")


if __name__ == "__main__":
    main()
