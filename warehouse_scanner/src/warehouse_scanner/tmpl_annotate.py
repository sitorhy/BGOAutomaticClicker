import argparse
import json
import os
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# .venv/bin/python src/warehouse_scanner/tmpl_annotate.py \
#   --templates res/徽标/金卡Saber.png res/徽标/银卡Saber.png \
#   --image res/input_chain_01/Screenshot_20261120-023123.png \
#   --labels-dir temp/xx_labels \
#   --marked-dir temp/xx_marked

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLASSES_JSON = ROOT / "res" / "emblem_classes.json"

LABEL_FONT_SIZE = 20
FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
)


def load_cjk_font() -> ImageFont.FreeTypeFont | None:
    if sys.platform.startswith('linux'):
        for path in FONT_CANDIDATES:
            if Path(path).is_file():
                return ImageFont.truetype(path, LABEL_FONT_SIZE)
    return None


def class_color(class_id: int) -> tuple[int, int, int]:
    hue = (class_id * 29) % 180
    color = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(channel) for channel in color)


def load_classes(
    classes_json: Path = DEFAULT_CLASSES_JSON,
) -> tuple[dict[str, int], dict[int, str]]:
    data = json.loads(classes_json.read_text(encoding="utf-8"))
    id_by_name: dict[str, int] = {}
    name_by_id: dict[int, str] = {}
    for entry in data:
        name_by_id[entry["id"]] = entry["name"]
        for image in entry["images"]:
            id_by_name[Path(image).name] = entry["id"]
    return id_by_name, name_by_id


def resolve_template_path(path: Path) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = ROOT / resolved
    return resolved.resolve()


def match_one_template(
    image: np.ndarray,
    template_path: Path,
    classes_json: Path,
    id_by_name: dict[str, int],
    name_by_id: dict[int, str],
    threshold: float,
    scale_range: tuple[float, float],
    scale_step: float,
    method = cv2.TM_CCOEFF_NORMED
) -> list[dict]:
    resolved = resolve_template_path(template_path)
    if resolved.name not in id_by_name:
        raise ValueError(f"模板不在 {classes_json.name} 中: {template_path}")
    template = cv2.imread(str(resolved), cv2.IMREAD_UNCHANGED)
    if template is None:
        raise FileNotFoundError(f"无法读取模板图片: {resolved}")
    if template.ndim != 3 or template.shape[2] != 4:
        raise ValueError(f"模板必须为带 Alpha 通道的 BGRA 图像: {resolved}")
    print(f"正在匹配：{template_path}")
    class_id = id_by_name[resolved.name]
    detections = [
        {**detection, "class_id": class_id, "name": name_by_id[class_id]}
        for detection in match_template(image, template, threshold, scale_range, scale_step, method)
    ]

    if len(detections) > 0:
        if method == cv2.TM_SQDIFF:
            print(json.dumps(detections))
            best = min(detections, key=lambda d: d["score"])
        else:
            best = max(detections, key=lambda d: d["score"])
        if not best is None:
            print(f"{template_path} 最佳参考匹配度：{best}")
    else:
        print(f"{template_path} 最佳参考匹配度：无匹配结果")

    return detections


def match_template(
    image: np.ndarray,
    template: np.ndarray,
    threshold: float,
    scale_range: tuple[float, float],
    scale_step: float,
    method = cv2.TM_CCOEFF_NORMED
) -> list[dict]:
    img_h, img_w = image.shape[:2]
    detections = []
    for scale in np.arange(scale_range[0], scale_range[1] + 1e-9, scale_step):
        width = max(1, round(template.shape[1] * scale))
        height = max(1, round(template.shape[0] * scale))
        if width > img_w or height > img_h:
            continue
        resized = cv2.resize(
            template,
            (width, height),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )

        # Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGRA2RGBA)).save(ROOT / "temp" / f"tmpl_{scale}.png")

        result = cv2.matchTemplate(
            image, resized[:, :, :3], method, mask=resized[:, :, 3]
        )
        # 掩码覆盖不足/零方差区域产生 NaN/inf，会污染 minMaxLoc 并卡死 while 循环
        if method == cv2.TM_SQDIFF:
            result = np.nan_to_num(result, nan=np.inf, posinf=np.inf)
        else:
            result = np.nan_to_num(result, nan=-1.0, posinf=-1.0, neginf=-1.0)
        while True:
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
            if method == cv2.TM_SQDIFF:
                x, y = min_loc
                detections.append(
                    {
                        "x": x,
                        "y": y,
                        "width": width,
                        "height": height,
                        "score": float(min_val),
                        "scale": float(scale),
                    }
                )
                break
            if max_val < threshold:
                break
            x, y = max_loc
            if np.isfinite(max_val):
                detections.append(
                    {
                        "x": x,
                        "y": y,
                        "width": width,
                        "height": height,
                        "score": float(max_val),
                        "scale": float(scale),
                    }
                )
            result[
                max(0, y - height // 2):y + height // 2 + 1,
                max(0, x - width // 2):x + width // 2 + 1,
            ] = -1
    return detections


def nms(detections: list[dict], iou_threshold: float, lower_better: bool = False) -> list[dict]:
    if not detections:
        return []
    ordered = sorted(
        detections,
        key=lambda d: (d["score"], d["name"], d["x"], d["y"]),
        reverse=not lower_better,
    )
    sign = -1.0 if lower_better else 1.0
    boxes = [[d["x"], d["y"], d["width"], d["height"]] for d in ordered]
    scores = np.asarray([sign * d["score"] for d in ordered], dtype=np.float32)
    scores -= scores.min()
    indices = cv2.dnn.NMSBoxes(boxes, scores.tolist(), score_threshold=0.0, nms_threshold=iou_threshold)
    if indices is None or len(indices) == 0:
        return []
    if indices.ndim == 2:
        indices = indices.flatten()
    return [ordered[int(i)] for i in indices]


def save_marked_image(image: np.ndarray, detections: Sequence[dict],
                      marked_dir: Path, image_path: Path) -> Path:
    marked_dir = Path(marked_dir)
    marked_dir.mkdir(parents=True, exist_ok=True)
    annotated = image.copy()
    for detection in detections:
        color = class_color(detection["class_id"])
        cv2.rectangle(
            annotated,
            (detection["x"], detection["y"]),
            (detection["x"] + detection["width"], detection["y"] + detection["height"]),
            color,
            2,
        )
    font = load_cjk_font()
    if font is not None:
        pil_image = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)
        for detection in detections:
            color = class_color(detection["class_id"])
            label = f"{detection['name']} {detection['score']:.2f}"
            draw.text(
                (detection["x"], max(4, detection["y"] - LABEL_FONT_SIZE - 6)), label,
                font=font, fill=color[::-1], stroke_width=2, stroke_fill=(0, 0, 0),
            )
        annotated = cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)
    else:
        for detection in detections:
            color = class_color(detection["class_id"])
            fallback = f"class {detection['class_id']} {detection['score']:.2f}"
            cv2.putText(
                annotated, fallback, (detection["x"], max(18, detection["y"] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA,
            )
    marked_path = marked_dir / f"{Path(image_path).stem}_marked.png"
    if not cv2.imwrite(str(marked_path), annotated):
        raise OSError(f"无法保存标记图: {marked_path}")
    return marked_path


def annotate(
    image_path: Path,
    templates: Sequence[Path],
    labels_dir: Path,
    marked_dir: Path | None = None,
    threshold: float = 0.8,
    scale_range: tuple[float, float] = (0.25, 1.0),
    scale_step: float = 0.01,
    nms_iou: float = 0.3,
    classes_json: Path = DEFAULT_CLASSES_JSON,
    workers: int | None = None,
    method: int = cv2.TM_CCOEFF_NORMED,
) -> list[dict]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"无法读取目标图片: {image_path}")
    img_h, img_w = image.shape[:2]
    id_by_name, name_by_id = load_classes(classes_json)

    if workers is None:
        workers = os.cpu_count() or 1
    if workers < 1:
        raise ValueError(f"workers 必须为正整数: {workers}")

    def match_one(template_path: Path) -> list[dict]:
        return match_one_template(
            image, template_path, classes_json, id_by_name, name_by_id,
            threshold, scale_range, scale_step, method=method
        )

    if workers == 1:
        candidate_lists = [match_one(template_path) for template_path in templates]
    else:
        prev_threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                candidate_lists = list(pool.map(match_one, templates))
        finally:
            cv2.setNumThreads(prev_threads)
    candidates = [detection for lst in candidate_lists for detection in lst]

    detections = nms(candidates, nms_iou, lower_better=method == cv2.TM_SQDIFF)

    labels_dir = Path(labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for detection in detections:
        cx = (detection["x"] + detection["width"] / 2) / img_w
        cy = (detection["y"] + detection["height"] / 2) / img_h
        w = detection["width"] / img_w
        h = detection["height"] / img_h
        lines.append(f"{detection['class_id']} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    (labels_dir / f"{image_path.stem}.txt").write_text(
        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
    )

    if marked_dir is not None:
        save_marked_image(image, detections, marked_dir, image_path)

    return detections


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="使用模板匹配自动生成 YOLO 标注")
    parser.add_argument("--templates", nargs="+", type=Path, required=True, help="模板图片列表")
    parser.add_argument("--image", type=Path, required=True, help="目标图片")
    parser.add_argument("--labels-dir", type=Path, required=True, help="标签文本输出目录")
    parser.add_argument("--marked-dir", type=Path, help="标记图输出目录，缺省时不输出")
    parser.add_argument("--classes-json", type=Path, default=DEFAULT_CLASSES_JSON)
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--scale-min", type=float, default=0.25)
    parser.add_argument("--scale-max", type=float, default=1.0)
    parser.add_argument("--scale-step", type=float, default=0.01)
    parser.add_argument("--nms-iou", type=float, default=0.3)
    parser.add_argument("--workers", type=int, default=None,
                        help="匹配线程数，缺省为 CPU 核数；1 表示单线程")
    parser.add_argument("--method", choices=["ccoeff", "ccorr", "sqdiff"], default="ccoeff",
                        help="模板匹配算法，缺省 ccoeff")
    args = parser.parse_args()

    methods = {
        "ccoeff": cv2.TM_CCOEFF_NORMED,
        "ccorr": cv2.TM_CCORR_NORMED,
        "sqdiff": cv2.TM_SQDIFF,
    }
    detections = annotate(
        args.image,
        args.templates,
        labels_dir=args.labels_dir,
        marked_dir=args.marked_dir,
        threshold=args.threshold,
        scale_range=(args.scale_min, args.scale_max),
        scale_step=args.scale_step,
        nms_iou=args.nms_iou,
        classes_json=args.classes_json,
        workers=args.workers,
        method=methods[args.method],
    )
    print(f"模板 {len(args.templates)} 张，输出标注框 {len(detections)} 个")
    for detection in sorted(detections, key=lambda d: d["name"]):
        print(
            f"{detection['name']}: ({detection['x']}, {detection['y']}), "
            f"{detection['width']}x{detection['height']}, score={detection['score']:.6f}"
        )
