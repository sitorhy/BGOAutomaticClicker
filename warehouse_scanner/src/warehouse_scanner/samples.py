import json
import shutil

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

def make_chain() -> ClassifyChain:
    return ClassifyChain(CLASSES_JSON)

def main():
    chain = make_chain()
    chain.output()
    bg_nodes = BackgroundClipChain(bg_dir=RES_DIR / "background", output_size=(640, 640)).output()
    out_dir = TEMP_DIR / "samples"
    shutil.rmtree(out_dir, ignore_errors=True)
    loop = 5

    for classify in CLASSES:
        name = classify['name']

        # 正样本
        SamplesChain(bg_nodes=bg_nodes, name=name, nodes=chain.search([name]),
                     is_train=True, create_label=True, loop=loop, output_dir=out_dir, draw_label=False).output()
        # 反样本
        SamplesChain(bg_nodes=bg_nodes, name=f"{name}_neg", nodes=chain.exclude([name]),
                     is_train=True, create_label=True, loop=loop, output_dir=out_dir, draw_label=False).output()


for classify in CLASSES:
        print(f"处理 [{classify['name']}]")

if __name__ == "__main__":
    main()
