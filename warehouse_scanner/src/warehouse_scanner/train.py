import json
from pathlib import Path

import yaml
from ultralytics import YOLO

from warehouse_scanner.config import RES_DIR, ROOT_DIR, TEMP_DIR

CLASSES_JSON = RES_DIR / "emblem_classes.json"
SAMPLES_DIR = TEMP_DIR / "samples"
DATASET_YAML = SAMPLES_DIR / "dataset.yaml"
IMG_SIZE = 1280

def write_dataset_yaml() -> Path:
    """按 emblem_classes.json 生成 dataset.yaml。

    标注文件使用 1 起的职阶 id（与模板标注、缓存标签一致），0 位留作 background 占位，
    因此 nc = 最大 id + 1，预测结果的类别 id 可直接对应 emblem_classes.json。
    """
    classes = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
    names = {entry["id"]: entry["name"] for entry in classes}
    names[0] = "background"
    data = {
        "path": str(SAMPLES_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": dict(sorted(names.items())),
    }
    DATASET_YAML.parent.mkdir(parents=True, exist_ok=True)
    DATASET_YAML.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return DATASET_YAML


def main() -> None:
    dataset_yaml = write_dataset_yaml()
    train_images = list((SAMPLES_DIR / "images" / "train").glob("*"))
    val_images = list((SAMPLES_DIR / "images" / "val").glob("*"))
    if not train_images or not val_images:
        raise SystemExit("样本集为空，请先运行 warehouse_scanner.samples 生成 temp/samples")
    print(f"数据集: {SAMPLES_DIR}，train {len(train_images)} 张，val {len(val_images)} 张")

    # 加载预训练模型（按需切换 yolov8n.pt / yolov8s.pt / yolov8m.pt / yolov8l.pt / yolov8x.pt）
    # 参数量：
    # yolov8n.pt  ~3.2M
    # yolov8s.pt  ~11.2M
    base_model = ROOT_DIR / "yolov8n.pt"
    model = YOLO(base_model)

    # 全量微调参数配置（默认不冻结任何层，即所有权重均可更新）
    results = model.train(
        data=str(dataset_yaml),
        epochs=100,
        imgsz=IMG_SIZE,            # 1600x900 截图缩到 1280 后徽标仍有 30+px；须为 32 的倍数
        batch=16,               # 12GB 显存下 1280 的稳妥值；显存不足调小（如 4），或开启自动 batch（如 -1）
        device=0,              # 指定 GPU 编号（如 0 或 "0,1"）；无 GPU 可用 "cpu"
        workers=4,             # 数据加载线程数，Windows 下若报错可设为 0
        optimizer="auto",      # 也可显式指定 "SGD" 或 "AdamW"
        lr0=0.01,              # 初始学习率（全量微调小数据集/细粒度任务可适当调低至 0.001~0.005）
        lrf=0.01,              # 最终学习率系数（lr0 * lrf）
        cos_lr=True,           # 使用余弦退火学习率调度，微调通常更平稳
        weight_decay=0.0005,
        warmup_epochs=3.0,
        patience=20,           # 验证集指标连续 20 个 epoch 无提升则早停
        freeze=None,           # None 或 0 表示不冻结层，执行全量微调
        amp=True,              # 混合精度训练，加快速度并降低显存占用
        project=str(TEMP_DIR / "runs" / f"detect_{IMG_SIZE}"),
        name=f"{base_model.stem}_full_ft_{IMG_SIZE}",
        exist_ok=True,
        verbose=True,
    )

    # 训练完成后，自动加载最佳权重在验证集上评估
    best_weight_path = Path(results.save_dir) / "weights" / "best.pt"
    best_model = YOLO(str(best_weight_path))
    metrics = best_model.val(data=str(dataset_yaml), split="val", imgsz=IMG_SIZE,
                             project=str(results.save_dir), name="val")
    print(f"Best weights saved to: {best_weight_path}")
    print(f"mAP50: {metrics.box.map50:.4f}, mAP50-95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()