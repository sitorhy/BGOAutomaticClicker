import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from tmpl_annotate import ROOT, annotate

DEFAULT_IMAGE = ROOT / "res" / "input_chain_01" / "Screenshot_20261120-023123.png"
# DEFAULT_IMAGE = ROOT / "temp"/ "beast_test" / "clip1.png"
CLASSES_JSON = ROOT / "res" / "emblem_classes.json"


def tmpl_annotate_test(image_path: Path = DEFAULT_IMAGE, threshold: float = 0.8) -> Path:
    data = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))

    # 全量
    # templates = [ROOT / image for entry in data for image in entry["images"]]

    # 单例
    templates = [
        ROOT / "res" / "徽标" / "金卡Saber.png"
    ]

    out_dir = ROOT / "temp" / f"{image_path.stem}_tmpl_annotate"
    detections = annotate(
        image_path,
        templates,
        scale_range=(0.25, 1.05),
        scale_step=0.01,
        labels_dir=out_dir,
        marked_dir=out_dir,
        threshold=threshold,
        classes_json=CLASSES_JSON,
    )
    counts = Counter(detection["name"] for detection in detections)
    print(f"模板 {len(templates)} 张，标注框 {len(detections)} 个")
    for name, count in sorted(counts.items()):
        print(f"  {name}: {count}")
    print(f"标签: {out_dir / f'{image_path.stem}.txt'}")
    print(f"标记图: {out_dir / f'{image_path.stem}_marked.png'}")
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="使用 emblem_classes.json 全量模板标注一幅图片")
    parser.add_argument("image", nargs="?", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--threshold", type=float, default=0.7)
    args = parser.parse_args()
    tmpl_annotate_test(args.image, args.threshold)
