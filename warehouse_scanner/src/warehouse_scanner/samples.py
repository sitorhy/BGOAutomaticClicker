import json
import random
import shutil
from pathlib import Path

from warehouse_scanner.chain import ClassifyChain, BackgroundClipChain, SamplesChain
from warehouse_scanner.config import RES_DIR, ROOT_DIR, TEMP_DIR

CLASSES_JSON = RES_DIR / "emblem_classes.json"
CLASSES = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
EXPECTED_IMAGES = [
    ROOT_DIR / rel
    for entry in CLASSES
    for rel in entry["images"]
    if (ROOT_DIR / rel).is_file()
]

INPUT_IMAGE_DIRS = [RES_DIR / "input_chain_01", RES_DIR / "input_chain_02"]
LABELS_DIR = ROOT_DIR / "labels"
# 负样本：res/neg 为整图负样本，negative 为模板匹配误报切片
NEGATIVE_DIRS = [RES_DIR / "neg", ROOT_DIR / "negative"]
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
VAL_RATIO = 0.15
SPLIT_SEED = 20261206

def make_chain() -> ClassifyChain:
    return ClassifyChain(CLASSES_JSON)

def list_images(directory: Path) -> list[Path]:
    return sorted(p for p in directory.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)

def split_train_val(items: list[Path]) -> tuple[list[Path], list[Path]]:
    """固定种子乱序后切出约 VAL_RATIO 的验证集，不足两张时全部留在训练集。"""
    ordered = list(items)
    random.Random(SPLIT_SEED).shuffle(ordered)
    val_count = round(len(ordered) * VAL_RATIO) if len(ordered) > 1 else 0
    return ordered[val_count:], ordered[:val_count]

def copy_sample(source: Path, split: str, out_dir: Path, label_text: str) -> bool:
    """复制图片到 images/{split} 并写 labels/{split}/{stem}.txt，空文本表示纯负样本。"""
    image_dir = out_dir / "images" / split
    label_dir = out_dir / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    target = image_dir / source.name
    if target.exists():
        print(f"样本重名，覆盖 {target}")
    shutil.copy2(source, target)
    (label_dir / f"{source.stem}.txt").write_text(label_text, encoding="utf-8")
    return True

def copy_split(sources: list[Path], out_dir: Path, labels_dir: Path | None) -> tuple[int, int]:
    """按比例把样本复制进训练/验证集；labels_dir 为 None 时生成空标签。"""
    train, val = split_train_val(sources)
    copied = {"train": 0, "val": 0}
    for split, paths in (("train", train), ("val", val)):
        for source in paths:
            label_text = ""
            if labels_dir is not None:
                label_path = labels_dir / f"{source.stem}.txt"
                if not label_path.is_file():
                    print(f"跳过缺少标注的图片 {source}")
                    continue
                label_text = label_path.read_text(encoding="utf-8")
            copy_sample(source, split, out_dir, label_text)
            copied[split] += 1
    return copied["train"], copied["val"]

def main():
    chain = make_chain()
    chain.output()
    bg_nodes = BackgroundClipChain(bg_dir=RES_DIR / "background", output_size=(640, 640)).output()
    out_dir = TEMP_DIR / "samples"
    shutil.rmtree(out_dir, ignore_errors=True)
    loop = 5

    for classify in CLASSES:
        name = classify['name']
        print(f"处理 [{name}]")

        # 正样本
        SamplesChain(bg_nodes=bg_nodes, name=name, nodes=chain.search([name]),
                     is_train=True, create_label=True, loop=loop, output_dir=out_dir, draw_label=False).output()
        # 反样本
        SamplesChain(bg_nodes=bg_nodes, name=f"{name}_neg", nodes=chain.exclude([name]),
                     is_train=True, create_label=True, loop=loop, output_dir=out_dir, draw_label=False).output()

    # 复制实际截图样本及其标注
    screenshots = [path for directory in INPUT_IMAGE_DIRS for path in list_images(directory)]
    screen_train, screen_val = copy_split(screenshots, out_dir, LABELS_DIR)

    # 负样本按同样比例分配，空标签表示无目标
    negatives = [path for directory in NEGATIVE_DIRS for path in list_images(directory)]
    neg_train, neg_val = copy_split(negatives, out_dir, None)

    print(f"实际截图 train {screen_train} / val {screen_val}，负样本 train {neg_train} / val {neg_val}")

if __name__ == "__main__":
    main()
