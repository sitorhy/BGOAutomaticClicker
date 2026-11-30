import argparse
import os
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LABELS_DIR = ROOT / "temp" / "beast_test"
DEFAULT_SYNTH_DIR = ROOT / "temp" / "beast_synth"
DEFAULT_OUT_DIR = ROOT / "temp" / "beast_test_yolo_train"
SOURCE_LABELS_TXT = "绝对坐标.txt"
CLASS_ID = 42
CLASS_NAME = "冠位Beast"

PROBE_DIRS = [ROOT / "res" / "input_chain_01", ROOT / "res" / "input_chain_02"]


def find_image(stem: str) -> Path | None:
    for pattern in ("input_chain_01", "input_chain_02", "**"):
        for path in (ROOT / "res").glob(f"{pattern}/{stem}.png"):
            return path
    return None


def build_dataset(
    labels_dir: Path,
    out_dir: Path,
    val_fraction: float,
    seed: int,
    synth_dir: Path | None = None,
    synth_samples: int | None = None,
) -> dict[str, Path]:
    sources: list[tuple[Path, Path | None]] = []
    if labels_dir.is_dir():
        sources.append((labels_dir, None))
    if synth_dir is not None and (synth_dir / "labels").is_dir() and (synth_dir / "images").is_dir():
        sources.append((synth_dir / "labels", synth_dir / "images"))
    elif synth_dir is not None:
        print(f"[跳过] 未找到合成数据集: {synth_dir}")
    if not sources:
        raise SystemExit(f"没有可用的标注目录: {labels_dir}")

    entries: list[tuple[str, Path, Path | None]] = []
    for source_labels, source_images in sources:
        count = 0
        for label_path in sorted(source_labels.glob("*.txt")):
            if label_path.name == SOURCE_LABELS_TXT:
                continue
            entries.append((label_path.stem, label_path, source_images))
            count += 1
        print(f"标注来源 {source_labels}: {count} 张")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True)
        (out_dir / "labels" / split).mkdir(parents=True)

    if synth_samples is not None:
        gt_entries = [e for e in entries if e[2] is None]
        synth_entries = [e for e in entries if e[2] is not None]
        if len(synth_entries) > synth_samples:
            rng = random.Random(seed)
            synth_entries = rng.sample(synth_entries, synth_samples)
            print(f"合成样本抽样: {len(entries) - len(gt_entries)} -> {synth_samples}")
        entries = gt_entries + synth_entries

    entries.sort(key=lambda item: item[0])
    random.Random(seed).shuffle(entries)
    n_val = max(1, round(len(entries) * val_fraction))
    split_by_stem = {stem: ("val" if i < n_val else "train") for i, (stem, _, _) in enumerate(entries)}

    total_boxes = 0
    seen: set[str] = set()
    used = 0
    for stem, label_path, source_images in entries:
        if stem in seen:
            print(f"[警告] 重复标注名跳过: {stem}")
            continue
        seen.add(stem)
        lines = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            class_id = int(parts[0])
            if class_id != CLASS_ID:
                print(f"[警告] {label_path.name} 跳过非 {CLASS_NAME} 标注: {line}")
                continue
            lines.append(" ".join(["0", *parts[1:5]]))
            total_boxes += 1
        if not lines:
            print(f"[警告] {stem} 无有效标注，跳过")
            continue
        if source_images is not None:
            image = source_images / f"{stem}.png"
            if not image.is_file():
                raise FileNotFoundError(f"找不到图片: {image}")
        else:
            image = find_image(stem)
            if image is None:
                raise FileNotFoundError(f"找不到图片: {stem}.png")
        split = split_by_stem[stem]
        dst = out_dir / "images" / split / f"{stem}.png"
        try:
            os.link(image, dst)
        except OSError:
            shutil.copy2(image, dst)
        (out_dir / "labels" / split / f"{stem}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        used += 1

    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(
        f"path: {out_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: {CLASS_NAME}\n",
        encoding="utf-8",
    )
    print(f"数据集: {used} 图 ({used - n_val} train / {n_val} val), {total_boxes} 框 -> {out_dir}")
    return {
        "data_yaml": data_yaml,
        "train": used - n_val,
        "val": n_val,
        "boxes": total_boxes,
    }


def train(args) -> Path:
    from ultralytics import YOLO

    info = build_dataset(args.labels_dir, args.out_dir, args.val_fraction, args.seed,
                         args.synth_dir, args.synth_samples)
    model = YOLO(args.model)
    t0 = time.perf_counter()
    model.train(
        data=str(info["data_yaml"]),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(args.out_dir / "runs"),
        name="train",
        seed=args.seed,
        exist_ok=True,
        freeze=args.freeze,
        flipud=args.flipud,
        degrees=args.degrees,
        perspective=args.perspective,
        mosaic=args.mosaic,
        scale=args.scale,
    )
    train_time = time.perf_counter() - t0
    print(f"训练耗时: {train_time / 60:.1f} 分钟")
    return args.out_dir / "runs" / "train" / "weights" / "best.pt"


def probe(args, best_pt: Path) -> None:
    from ultralytics import YOLO

    model = YOLO(str(best_pt))
    probe_dir = args.out_dir / "probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(
        image for d in args.probe_dirs for image in d.glob("*.png")
        if image.stat().st_size > 0
    )
    hit_stems = []
    total_boxes = 0
    for image in images:
        result = model.predict(str(image), imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        count = len(result.boxes)
        if count > 0:
            hit_stems.append((image.stem, count))
            total_boxes += count
            result.save(filename=str(probe_dir / f"{image.stem}_pred.jpg"))
    summary = probe_dir / "summary.txt"
    summary.write_text(
        "\n".join(f"{stem}: {count}" for stem, count in hit_stems) + "\n",
        encoding="utf-8",
    )
    print(f"识别: {len(hit_stems)}/{len(images)} 张图检出 {CLASS_NAME}, 共 {total_boxes} 个框 (conf>={args.conf})")
    for stem, count in hit_stems:
        print(f"  {stem}: {count}")
    print(f"标记图目录: {probe_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO 训练并测试冠位Beast徽标识别")
    parser.add_argument("--labels-dir", type=Path, default=DEFAULT_LABELS_DIR)
    parser.add_argument("--synth-dir", type=Path, default=DEFAULT_SYNTH_DIR,
                        help="合成数据集目录，存在时并入训练，否则跳过")
    parser.add_argument("--skip-synth", action="store_true",
                        help="即使存在合成数据集也不使用")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--val-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--synth-samples", type=int, default=None,
                        help="合成样本抽样数量，缺省全量；用于快速迭代")
    parser.add_argument("--freeze", type=int, default=None,
                        help="冻结前 N 层；缺省 None 全量微调")
    parser.add_argument("--flipud", type=float, default=0.0,
                        help="垂直翻转概率，游戏截图默认 0")
    parser.add_argument("--degrees", type=float, default=0.0,
                        help="旋转角度范围，游戏截图默认 0")
    parser.add_argument("--perspective", type=float, default=0.0,
                        help="透视畸变概率，游戏截图默认 0")
    parser.add_argument("--mosaic", type=float, default=0.0,
                        help="马赛克增强概率，游戏截图默认 0")
    parser.add_argument("--scale", type=float, default=0.3,
                        help="尺度抖动幅度")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--probe-dirs", nargs="*", type=Path, default=None,
                        help="训练后识别测试的截图目录，缺省为 res/input_chain_01 和 input_chain_02")
    parser.add_argument("--skip-probe", action="store_true")
    args = parser.parse_args()
    args.out_dir = args.out_dir.resolve()
    if args.skip_synth:
        args.synth_dir = None
    if args.probe_dirs is None:
        args.probe_dirs = PROBE_DIRS
    best_pt = train(args)
    if not args.skip_probe:
        probe(args, best_pt)
