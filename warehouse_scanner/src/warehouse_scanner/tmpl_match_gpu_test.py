import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import cv2

from tmpl_annotate import ROOT, save_marked_image
from tmpl_match_gpu import annotate_gpu

DEFAULT_IMAGE = ROOT / "res" / "input_chain_01" / "Screenshot_20261120-023123.png"
CLASSES_JSON = ROOT / "res" / "emblem_classes.json"


def tmpl_match_gpu_test(image_path: Path = DEFAULT_IMAGE, threshold: float = 0.8) -> Path:
    # 全量
    # templates = [ROOT / image for entry in data for image in entry["images"]]

    # 单例
    templates = [
        ROOT / "res" / "徽标" / "金卡Saber.png"
    ]

    out_dir = ROOT / "temp" / f"{image_path.stem}_tmpl_match_gpu"
    started = time.monotonic()
    detections = annotate_gpu(
        image_path,
        templates,
        scale_range=(0.25, 1.05),
        scale_step=0.01,
        labels_dir=out_dir,
        threshold=threshold,
        classes_json=CLASSES_JSON,
    )
    elapsed = time.monotonic() - started
    marked_path = save_marked_image(cv2.imread(str(image_path)), detections, out_dir, image_path)
    counts = Counter(detection["name"] for detection in detections)
    print(f"模板 {len(templates)} 张，标注框 {len(detections)} 个，耗时 {elapsed:.1f}s")
    for name, count in sorted(counts.items()):
        print(f"  {name}: {count}")
    print(f"标签: {out_dir / f'{image_path.stem}.txt'}")
    print(f"标记图: {marked_path}")
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPU 版：使用模板匹配标注一幅图片")
    parser.add_argument("image", nargs="?", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--threshold", type=float, default=0.7)
    args = parser.parse_args()
    tmpl_match_gpu_test(args.image, args.threshold)
