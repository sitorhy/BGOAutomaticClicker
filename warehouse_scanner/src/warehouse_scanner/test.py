import unittest

from warehouse_scanner.chain import ClassifyChain, ClassifyChainNode
from warehouse_scanner.config import RES_DIR

EMBLEM_DIRS = [RES_DIR / "徽标", RES_DIR / "冠位徽标"]


def make_chain() -> ClassifyChain:
    return ClassifyChain(EMBLEM_DIRS)


class TestUnit(unittest.TestCase):

    def test_classify_output(self):
        chain = make_chain()
        nodes = chain.output()
        print(f"\n=== output: 共 {len(nodes)} 个节点 ===")
        for node in nodes:
            self.assertIsInstance(node, ClassifyChainNode)
            self.assertTrue(node.image_path.exists())
            print(f"{node.image_path.parent.name}/{node.image_path.name} -> tags={node.tags}")
        self.assertGreater(len(nodes), 0)
        # 每张图恰好一个节点，且黑卡带铁卡别名
        self.assertEqual(len(nodes), sum(len(list(d.iterdir())) for d in EMBLEM_DIRS))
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


if __name__ == "__main__":
    unittest.main()
