import json
import shutil
import unittest

import numpy as np
from PIL import Image

from warehouse_scanner.chain import BackgroundChain, ChainNode, ClassifyChain, ClassifyChainNode, GridChain, \
    SamplesChain, BackgroundClipChain
from warehouse_scanner.config import RES_DIR, ROOT_DIR, TEMP_DIR

CLASSES_JSON = RES_DIR / "emblem_classes.json"
CLASSES = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
EXPECTED_IMAGES = [
    ROOT_DIR / rel
    for entry in CLASSES
    for rel in entry["images"]
    if (ROOT_DIR / rel).is_file()
]
SABER_ID = next(entry["id"] for entry in CLASSES if entry["name"] == "Saber") - 1
OUT_DIR = TEMP_DIR / "徽标_test.py"


def make_chain() -> ClassifyChain:
    return ClassifyChain(CLASSES_JSON)


class TestUnit(unittest.TestCase):

    def test_classify_output(self):
        chain = make_chain()
        nodes = chain.output()
        print(f"\n=== output: 共 {len(nodes)} 个节点 ===")
        for node in nodes:
            self.assertIsInstance(node, ClassifyChainNode)
            self.assertTrue(node.image_path.exists())
            self.assertEqual(node.mark, node.image_path.stem)
            print(f"{node.image_path.parent.name}/{node.image_path.name} -> tags={node.tags} mark={node.mark}")
        self.assertGreater(len(nodes), 0)
        # JSON 中每张存在的图片恰好一个节点（缺失路径跳过），且黑卡带铁卡别名
        self.assertEqual({n.image_path for n in nodes}, set(EXPECTED_IMAGES))
        black = [n for n in nodes if "黑卡" in n.tags]
        self.assertTrue(black)
        for node in black:
            self.assertIn("铁卡", node.tags)

    def test_classify_search(self):
        chain = make_chain()
        for query in (["Archer"], ["黑卡"], ["铁卡"], ["冠位", "Saber"], ["银卡", "Extra1"], ["不存在的标签"]):
            hits = chain.search(query)
            print(f"\n=== search({query}): 命中 {len(hits)} 个 ===")
            for node in hits:
                print(f"{node.image_path.name} -> tags={node.tags}")
        self.assertTrue(chain.search(["Archer"]))
        # 黑卡与铁卡别名命中同一批节点
        self.assertEqual(
            {n.image_path for n in chain.search(["黑卡"])},
            {n.image_path for n in chain.search(["铁卡"])},
        )
        self.assertEqual(chain.search(["不存在的标签"]), [])

    def test_grid_output(self):
        chain = make_chain()
        emblem_nodes = chain.output()
        grid_nodes = GridChain(emblem_nodes, output_dir=OUT_DIR, output_img_prefix="grid").output()

        capacity = 6 * 6
        self.assertEqual(len(grid_nodes), -(-len(emblem_nodes) // capacity))
        for batch_idx, grid in enumerate(grid_nodes):
            self.assertTrue(grid.image_path.exists())
            self.assertEqual(grid.image.size, (640, 640))
            print(f"\n=== batch {batch_idx}: {grid.image_path} ===")

        # 标注坐标写回徽标节点：默认参数下 batch0 首图 金卡ALL 80x80 居中于 (20, 20)
        first = emblem_nodes[0]
        self.assertEqual(Image.open(first.image_path).size, (80, 80))
        self.assertEqual((first.x, first.y, first.width, first.height), (20, 20, 80, 80))
        # 第 2 行第 2 列（idx=7）：x = 10 + 1*(100+4) + (100-w)//2
        node7 = emblem_nodes[7]
        w, h = Image.open(node7.image_path).size
        self.assertEqual(node7.x, 10 + 104 + (100 - w) // 2)
        self.assertEqual(node7.y, 10 + 104 + (100 - h) // 2)
        # 第二批次从画布左上角重新计行计列
        next_batch = emblem_nodes[capacity]
        self.assertEqual(next_batch.x, (100 - next_batch.width) // 2 + 10)
        self.assertEqual(next_batch.y, (100 - next_batch.height) // 2 + 10)
        for node in emblem_nodes:
            print(f"{node.image_path.name} -> x={node.x} y={node.y} w={node.width} h={node.height}")

    def test_grid_white_background(self):
        chain = make_chain()
        emblem_nodes = chain.search(["Saber"])
        self.assertGreater(len(emblem_nodes), 1)
        grid_nodes = GridChain(emblem_nodes, output_dir=OUT_DIR, output_img_prefix="white").output()

        white = ChainNode(Image.new("RGB", (640, 640), "white"))
        bg_out = BackgroundChain([white], grid_nodes).output()
        self.assertEqual(len(bg_out), len(grid_nodes))
        for node in bg_out:
            self.assertEqual(node.image.getpixel((0, 0)), (255, 255, 255, 255))
            self.assertEqual(node.image.getpixel((639, 639)), (255, 255, 255, 255))
            print(f"\n=== 白色背景合成图: {node.image_path} ===")

    def test_grid_draw_label(self):
        chain = make_chain()
        emblem_nodes = chain.search(["ALL"])
        self.assertEqual(len(emblem_nodes), 3)
        grid_nodes = GridChain(emblem_nodes, output_dir=OUT_DIR, output_img_prefix="label", draw_label=True).output()
        white = ChainNode(Image.new("RGB", (640, 640), "white"))
        bg_out = BackgroundChain([white], grid_nodes).output()

        for node in bg_out:
            red = np.array([255, 0, 0])
            mask = (np.asarray(node.image.convert("RGB")) == red).all(axis=2)
            self.assertTrue(mask.any(), "标注边框/文字应绘制到合成图上")
            print(f"\n=== 标注绘制图: {node.image_path} ===")

    def test_samples_output(self):
        chain = make_chain()
        chain.output()
        bg_nodes = BackgroundClipChain(bg_dir=RES_DIR / "background", output_size=(640, 640)).output()
        out_dir = TEMP_DIR / "samples_test"
        shutil.rmtree(out_dir, ignore_errors=True)
        loop = 2

        # 正样本：create_label=True，每张网格图对应一份 YOLO 标签
        SamplesChain(bg_nodes=bg_nodes, name="Saber", nodes=chain.search(["Saber"]),
                     is_train=True, create_label=True, loop=loop, output_dir=out_dir).output()
        # 反样本：create_label=False，只出图不出 txt
        SamplesChain(bg_nodes=bg_nodes, name="Saber", nodes=chain.exclude(["Saber"]),
                     is_train=False, create_label=False, loop=loop, output_dir=out_dir, draw_label=True).output()

        positive_count = len(chain.search(["Saber"]))
        images = sorted((out_dir / "images" / "train").glob("grid_*_Saber_*_train_*.png"))
        self.assertTrue(images)
        for image in images:
            label = out_dir / "labels" / "train" / (image.stem + ".txt")
            self.assertTrue(label.exists(), f"缺少标签 {label}")
            rows = [line.split() for line in label.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), positive_count)
            for row in rows:
                self.assertEqual(len(row), 5)
                self.assertEqual(int(row[0]), SABER_ID)
                values = [float(v) for v in row[1:]]
                self.assertTrue(all(0.0 <= v <= 1.0 for v in values), row)
            print(f"{image.name} -> class={SABER_ID}, {len(rows)} 行 YOLO 标注")

        val_images = sorted((out_dir / "images" / "val").glob("grid_*_Saber_*_val_*.png"))
        self.assertTrue(val_images)
        for image in val_images:
            self.assertFalse((out_dir / "labels" / "val" / (image.stem + ".txt")).exists())


if __name__ == "__main__":
    unittest.main()
