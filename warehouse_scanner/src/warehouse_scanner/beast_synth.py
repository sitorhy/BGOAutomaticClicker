import argparse
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BACKGROUND_DIR = ROOT / "res" / "background"
DEFAULT_TEMPLATE = ROOT / "res" / "冠位徽标" / "冠位Beast.png"
DEFAULT_OUT_DIR = ROOT / "temp" / "beast_synth"
DEFAULT_NEGATIVES_DIRS = [
    ROOT / "temp" / "beast_test_yolo_train" / "probe" / "crops2",
    ROOT / "temp" / "beast_test_yolo_train" / "probe" / "crops",
]
TARGET_W, TARGET_H = 1600, 900
CLASS_ID = 42

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def load_backgrounds(bg_dir: Path, rng: random.Random) -> list[tuple[str, np.ndarray]]:
    backgrounds = []
    for path in sorted(bg_dir.iterdir()):
        if path.suffix.lower() not in IMG_EXTS:
            continue
        image = cv2.imread(str(path))
        if image is None:
            print(f"[跳过] 无法读取背景: {path}")
            continue
        h, w = image.shape[:2]
        if w >= TARGET_W and h >= TARGET_H:
            x = rng.randrange(w - TARGET_W + 1)
            y = rng.randrange(h - TARGET_H + 1)
            image = image[y:y + TARGET_H, x:x + TARGET_W]
        else:
            image = cv2.resize(image, (TARGET_W, TARGET_H))
        backgrounds.append((path.stem, image))
    return backgrounds


def make_variants(
    template: np.ndarray,
    scale_range: tuple[float, float],
    scale_step: float,
    crop_range: tuple[float, float],
    rng: random.Random,
) -> tuple[list[dict], list[dict]]:
    normal, defect = [], []
    for scale in np.arange(scale_range[0], scale_range[1] + 1e-9, scale_step):
        w = max(1, round(template.shape[1] * scale))
        h = max(1, round(template.shape[0] * scale))
        scaled = cv2.resize(template, (w, h), interpolation=cv2.INTER_AREA)
        normal.append({"name": f"{round(scale * 100)}pct", "image": scaled,
                       "full_size": (w, h), "offset": (0, 0)})
        for direction in ("U", "D", "L", "R"):
            ratio = rng.uniform(crop_range[0], crop_range[1])
            if direction in ("U", "D"):
                cut = min(h - 1, max(1, round(h * ratio)))
            else:
                cut = min(w - 1, max(1, round(w * ratio)))
            if direction == "U":
                cropped, offset = scaled[cut:, :], (0, -cut)
            elif direction == "D":
                cropped, offset = scaled[:-cut, :], (0, 0)
            elif direction == "L":
                cropped, offset = scaled[:, cut:], (-cut, 0)
            else:
                cropped, offset = scaled[:, :-cut], (0, 0)
            defect.append({
                "name": f"{round(scale * 100)}pct_{direction}{round(ratio * 100)}",
                "image": cropped,
                "full_size": (w, h),
                "offset": offset,
            })
    return normal, defect


def paste(bg: np.ndarray, emblem: np.ndarray, px: int, py: int) -> None:
    h, w = emblem.shape[:2]
    roi = bg[py:py + h, px:px + w]
    alpha = emblem[:, :, 3:4].astype(np.float32) / 255.0
    fg = emblem[:, :, :3].astype(np.float32)
    bg[py:py + h, px:px + w] = (fg * alpha + roi * (1 - alpha)).astype(np.uint8)


def random_position(variant: dict, rng: random.Random) -> tuple[int, int]:
    ew, eh = variant["image"].shape[1], variant["image"].shape[0]
    tw, th = variant["full_size"]
    ox, oy = variant["offset"]
    min_x = max(0, -ox)
    max_x = TARGET_W - tw - max(0, ox)
    min_y = max(0, -oy)
    max_y = TARGET_H - th - max(0, oy)
    px = rng.randint(min_x, max_x)
    py = rng.randint(min_y, max_y)
    return px, py


def load_negatives(neg_dirs: list[Path]) -> list[np.ndarray]:
    negatives = []
    for neg_dir in neg_dirs:
        if not neg_dir.is_dir():
            continue
        for path in sorted(neg_dir.glob("*.png")):
            image = cv2.imread(str(path))
            if image is not None:
                negatives.append(image)
    return negatives


def intersects(x1, y1, w1, h1, x2, y2, w2, h2, margin: int = 8) -> bool:
    return not (
        x1 + w1 + margin <= x2 or x2 + w2 + margin <= x1
        or y1 + h1 + margin <= y2 or y2 + h2 + margin <= y1
    )


def compose(
    backgrounds: list[tuple[str, np.ndarray]],
    variants: list[dict],
    step: str,
    images_dir: Path,
    labels_dir: Path,
    rng: random.Random,
    negatives: list[np.ndarray] | None = None,
    neg_prob: float = 0.0,
    neg_count: tuple[int, int] = (1, 2),
) -> tuple[int, int]:
    count = 0
    neg_count_total = 0
    for stem, bg in backgrounds:
        for variant in variants:
            composite = bg.copy()
            tw, th = variant["full_size"]
            ox, oy = variant["offset"]
            px, py = random_position(variant, rng)
            paste(composite, variant["image"], px, py)
            label_x, label_y = px + ox, py + oy
            name = f"{step}_{stem}_{variant['name']}"
            if negatives and rng.random() < neg_prob:
                for _ in range(rng.randint(*neg_count)):
                    decoy = rng.choice(negatives)
                    scale = rng.uniform(0.8, 1.2)
                    dw = max(1, round(decoy.shape[1] * scale))
                    dh = max(1, round(decoy.shape[0] * scale))
                    decoy_resized = cv2.resize(decoy, (dw, dh))
                    for _ in range(20):
                        dx = rng.randint(0, TARGET_W - dw)
                        dy = rng.randint(0, TARGET_H - dh)
                        if not intersects(dx, dy, dw, dh, label_x, label_y, tw, th):
                            composite[dy:dy + dh, dx:dx + dw] = decoy_resized
                            neg_count_total += 1
                            break
                name += "_neg"
            if not cv2.imwrite(str(images_dir / f"{name}.png"), composite):
                raise OSError(f"无法保存合成图: {name}")
            cx = (label_x + tw / 2) / TARGET_W
            cy = (label_y + th / 2) / TARGET_H
            nw, nh = tw / TARGET_W, th / TARGET_H
            (labels_dir / f"{name}.txt").write_text(
                f"{CLASS_ID} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n", encoding="utf-8"
            )
            count += 1
    return count, neg_count_total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="冠位Beast 徽标合成训练数据")
    parser.add_argument("--background-dir", type=Path, default=DEFAULT_BACKGROUND_DIR)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--scale-min", type=float, default=0.75)
    parser.add_argument("--scale-max", type=float, default=1.7)
    parser.add_argument("--scale-step", type=float, default=0.05)
    parser.add_argument("--crop-min", type=float, default=0.10)
    parser.add_argument("--crop-max", type=float, default=0.30)
    parser.add_argument("--negatives-dir", nargs="*", type=Path, default=None,
                        help="误报裁剪目录，作为无标注干扰随机贴入合成图")
    parser.add_argument("--neg-prob", type=float, default=0.5,
                        help="单张合成图贴入干扰的概率")
    parser.add_argument("--neg-count", type=int, nargs=2, default=(1, 2), metavar=("MIN", "MAX"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    template = cv2.imread(str(args.template), cv2.IMREAD_UNCHANGED)
    if template is None or template.ndim != 3 or template.shape[2] != 4:
        raise SystemExit(f"模板必须为带 Alpha 通道的图像: {args.template}")

    backgrounds = load_backgrounds(args.background_dir, rng)
    normal, defect = make_variants(
        template,
        (args.scale_min, args.scale_max),
        args.scale_step,
        (args.crop_min, args.crop_max),
        rng,
    )

    images_dir = args.out_dir / "images"
    labels_dir = args.out_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    if args.negatives_dir is None:
        args.negatives_dir = DEFAULT_NEGATIVES_DIRS
    negatives = load_negatives(args.negatives_dir)
    if negatives:
        print(f"负样本 {len(negatives)} 张，贴入概率 {args.neg_prob}，每张 {args.neg_count[0]}-{args.neg_count[1]} 个")
    else:
        print(f"[跳过] 未找到负样本: {args.negatives_dir}")

    n1, neg1 = compose(backgrounds, normal, "step1", images_dir, labels_dir, rng,
                       negatives, args.neg_prob, args.neg_count)
    n2, neg2 = compose(backgrounds, defect, "step2", images_dir, labels_dir, rng,
                       negatives, args.neg_prob, args.neg_count)
    print(f"背景 {len(backgrounds)} 张，正常徽标 {len(normal)} 种，缺陷徽标 {len(defect)} 种")
    print(f"step1 合成 {n1} 张，step2 合成 {n2} 张，共 {n1 + n2} 张，贴入负样本 {neg1 + neg2} 个")
    print(f"输出: {args.out_dir} (images/ + labels/)")
