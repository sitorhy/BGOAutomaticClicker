from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from warehouse_scanner.config import BG_DIR, RES_DIR, ROOT_DIR, TEMP_DIR


ImageInput = Union[Path, np.ndarray, Image.Image]

YELLOW = "\033[93m"
RESET = "\033[0m"


class ChainNode:
    def __init__(self, image: ImageInput, alpha_mask: Union[Path, Image.Image, None] = None):
        if isinstance(image, Path):
            self._image_path = image
            self._image: Image.Image | None = None
        else:
            self._image_path = None
            self._image = self._to_image(image)
        self._image = self._image.convert("RGBA") if self._image is not None else None

        if isinstance(alpha_mask, Path):
            self._mask_path = alpha_mask
            self._mask: Image.Image | None = None
        elif alpha_mask is not None:
            self._mask_path = None
            self._mask = alpha_mask.convert("L")
        else:
            self._mask_path = None
            self._mask = None

        # 标注坐标与尺寸
        self.x = 0
        self.y = 0
        self.width = 0
        self.height = 0
        # 备注文本 跟标注无关，绘制在图片上的额外信息
        self.mark = ""

    @property
    def image_path(self) -> Path | None:
        return self._image_path

    @property
    def image(self) -> Image.Image:
        if self._image is None:
            self._image = Image.open(self._image_path).convert("RGBA")
        return self._image

    @image.setter
    def image(self, value: ImageInput) -> None:
        # 原地覆盖内存图（统一转 RGBA），image_path 仍指向原始文件不变
        self._image = self._to_image(value).convert("RGBA")

    @property
    def alpha_mask(self) -> Image.Image | None:
        if self._mask is None and self._mask_path is not None:
            self._mask = Image.open(self._mask_path).convert("L")
        return self._mask

    @staticmethod
    def _to_image(source: ImageInput) -> Image.Image:
        if isinstance(source, Path):
            return Image.open(source)
        if isinstance(source, np.ndarray):
            return Image.fromarray(source)
        return source

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.image.save(path)  # 触发懒加载

    def merge(self, foreground: ImageInput) -> ChainNode:
        fg_img = self._to_image(foreground).convert("RGBA")
        fg_img = fg_img.resize(self.image.size, Image.Resampling.LANCZOS)

        base = self.image
        if self.alpha_mask is not None:
            mask = self.alpha_mask
            if mask.size != base.size:
                mask = mask.resize(base.size, Image.Resampling.LANCZOS)
            r, g, b, _ = base.split()
            base = Image.merge("RGBA", (r, g, b, mask))

        result = Image.alpha_composite(base, fg_img)
        return ChainNode(result)

class Chain:
    def __init__(self, nodes: list[ChainNode] | None = None):
        self.nodes = nodes or []

    def output(self) -> list[ChainNode]:
        return self.nodes

# 删除输入的序列文件
class UnlinkChain(Chain):
    def __init__(self, nodes: list[ChainNode]):
        super().__init__(nodes)

    def output(self) -> list[ChainNode]:
        for node in self.nodes:
            if node.image_path is not None and isinstance(node.image_path, Path):
                node.image_path.unlink(missing_ok=True)
                print(f"Deleted {node.image_path}")
        self.nodes = []
        return []

class OverlayChain(Chain):
    """图层叠加链的公共骨架：输入图序列 × 叠加图层交叉合成后落盘。

    子类实现 overlay_layers / output_name，按需覆写 prepare_target，
    并用 layer_on_top / skip_existing 声明图层顺序与重复输出策略。
    """

    # 叠加图层在输入图之上；置 False 则作为背景垫在输入图下方
    layer_on_top = True
    # 输出文件已存在时跳过写图，仅复用其路径
    skip_existing = False
    # 本进程内各叠加链已写出的文件，用于发现跨链/跨图层的同名输出
    _produced: set[Path] = set()

    def __init__(self, input_nodes: list[ChainNode], output_dir: Path = TEMP_DIR):
        super().__init__()
        self.input_nodes = input_nodes
        self.output_dir = Path(output_dir)

    def prepare_target(self, target: Image.Image) -> Image.Image:
        return target

    def overlay_layers(self) -> list[Image.Image]:
        raise NotImplementedError

    def output_name(self, stem: str, layer_idx: int, target_idx: int) -> str:
        raise NotImplementedError

    def output(self) -> list[ChainNode]:
        layers = self.overlay_layers()

        nodes = []
        for target_idx, node in enumerate(self.input_nodes):
            target = self.prepare_target(node.image)
            for layer_idx, layer in enumerate(layers):
                top = layer.resize(target.size, Image.Resampling.LANCZOS)
                if self.layer_on_top:
                    result = Image.alpha_composite(target, top)
                else:
                    result = Image.alpha_composite(top, target)

                output_path = self.output_dir / self.output_name(node.image_path.stem, layer_idx, target_idx)
                if output_path in OverlayChain._produced:
                    print(f"{YELLOW}输出文件重名，本次进程已写出过 {output_path}{RESET}")
                OverlayChain._produced.add(output_path)

                if self.skip_existing and output_path.exists():
                    print(f"{YELLOW}跳过已存在的合成图 {output_path}{RESET}")
                else:
                    ChainNode(result).save(output_path)
                nodes.append(ChainNode(output_path))
        return nodes

class BackgroundClipChain(Chain):
    """背景随机裁剪链：把 bg_dir 下每张原图随机裁出 output_size 大小的切片。

    切片只留在内存里（ChainNode 持有图片对象），不落盘。
    """

    def __init__(self, bg_dir: Path = BG_DIR, output_size: tuple[int, int] = (1600, 900)):
        super().__init__()
        self.bg_dir = Path(bg_dir)
        self.output_size = output_size

    def output(self) -> list[ChainNode]:
        clip_w, clip_h = self.output_size
        nodes = []
        for bg_path in sorted(self.bg_dir.iterdir()):
            if not bg_path.is_file() or bg_path.suffix.lower() not in {'.png', '.jpg', '.jpeg'}:
                continue
            with Image.open(bg_path) as bg_img:
                if bg_img.width < clip_w or bg_img.height < clip_h:
                    print(f"{YELLOW}背景图 {bg_path.name} 尺寸 {bg_img.size} 小于切片 {self.output_size}，跳过{RESET}")
                    continue
                left = random.randint(0, bg_img.width - clip_w)
                top = random.randint(0, bg_img.height - clip_h)
                tile = bg_img.crop((left, top, left + clip_w, top + clip_h)).convert("RGBA")
            nodes.append(ChainNode(tile))
        return nodes


class BackgroundChain(Chain):
    """随机背景链：为 chain 里每张图随机挑一张背景切片垫在其后方，覆盖写回 node.image。

    画布尺寸以 node.image 为准：背景切片 resize 到该尺寸铺满底层，node.image 保持原始
    尺寸与透明通道叠在背景之上，因此只有它的透明区域会露出背景。结果原地覆盖，
    方便后续链直接复用同一批节点。
    """

    def __init__(self, bg_nodes: list[ChainNode], chain: list[ChainNode]):
        super().__init__()
        self.bg_nodes = bg_nodes
        self.chain = chain

    def output(self) -> list[ChainNode]:
        if not self.bg_nodes:
            print(f"{YELLOW}BackgroundChain 无可用背景切片，跳过{RESET}")
            return self.chain
        for node in self.chain:
            fg = node.image
            # resize 返回新图，不会污染被复用且带缓存的背景节点
            bg = random.choice(self.bg_nodes).image.resize(fg.size, Image.Resampling.LANCZOS)
            node.image = Image.alpha_composite(bg, fg)
            node.image.save(node.image_path)
        return self.chain

class ClassifyChainNode(ChainNode):
    """带分类标记的合成链节点，tags 默认为 [稀有度, 职阶]，可任意扩充。"""

    def __init__(self, image: ImageInput, alpha_mask: Union[Path, Image.Image, None] = None, tags: list[str] | None = None):
        super().__init__(image, alpha_mask)
        self.tags = list(tags) if tags else []


class ClassifyChain(Chain):
    """分流链：从 emblem_classes.json 读取职阶分类，把每张徽标图转为单节点合成链。

    JSON 每项为 {id, name, desc, images}，images 是相对项目根的路径；职阶取 name，
    稀有度取文件名中文前缀（如 金卡/冠位/剧情）。黑卡附加 "铁卡" 别名，
    Extra1/Extra2 附加 "Extra" 别名。search(tags) 返回 tags 全部命中的节点，
    exclude(tags) 返回其余节点，二者与 output 同类型，可直接作为输出口接入后续链。
    """

    def __init__(self, classes_json: Path = RES_DIR / "emblem_classes.json"):
        super().__init__()
        self.classes_json = Path(classes_json)

    @staticmethod
    def rarity_from_stem(stem: str) -> str:
        # 文件名 = 中文稀有度 + 职阶（首个 ASCII 字母处切开），如 银卡Archer、剧情Beast2
        split = next((i for i, ch in enumerate(stem) if ch.isascii() and ch.isalpha()), len(stem))
        return stem[:split]

    def tags_for(self, image_path: Path, class_name: str) -> list[str]:
        rarity = self.rarity_from_stem(image_path.stem)
        tags = ["黑卡", "铁卡"] if rarity == "黑卡" else [rarity]
        tags.append(class_name)
        if class_name in ("Extra1", "Extra2"):
            tags.append("Extra")
        return tags

    def output(self) -> list[ChainNode]:
        if len(self.nodes) > 0:
            return self.nodes
        classes = json.loads(self.classes_json.read_text(encoding="utf-8"))
        nodes: list[ClassifyChainNode] = []
        for entry in classes:
            for rel_path in entry["images"]:
                image_path = ROOT_DIR / rel_path
                if not image_path.is_file():
                    print(f"{YELLOW}图片 {rel_path} 不存在，跳过{RESET}")
                    continue
                node = ClassifyChainNode(image_path, tags=self.tags_for(image_path, entry["name"]))
                node.mark = image_path.stem
                nodes.append(node)
        self.nodes = nodes
        return nodes

    def search(self, tags: list[str]) -> list[ChainNode]:
        wanted = set(tags)
        return [node for node in self.output() if wanted.issubset(node.tags)]

    def exclude(self, tags: list[str]) -> list[ChainNode]:
        # search 的反方法：只保留未同时命中全部 tags 的节点
        wanted = set(tags)
        return [node for node in self.output() if not wanted.issubset(node.tags)]


class GridChain(Chain):
    """网格合成链：把徽标节点按 row*column 一批合成到网格画布上，可作正/负样本。

    每行从左到右、每列从上到下放置，标注坐标 (x, y, width, height) 写回各徽标节点；
    超出单批容量自动分批，文件名带批次序号避免覆盖。画布默认透明背景，需要纯色
    背景时把输出节点接入 BackgroundChain（bg_nodes 给同尺寸的纯色图）。
    draw_label=True 时在画布上绘制各徽标的标注边框与 mark 文本。
    """

    def __init__(
        self,
        nodes: list[ChainNode],
        output_dir: Path = TEMP_DIR,
        offset_x: int = 10,
        offset_y: int = 10,
        width: int = 640,
        height: int = 640,
        gap: int = 4,
        grid_width: int = 100,
        grid_height: int = 100,
        column: int = 6,
        row: int = 6,
        output_img_suffix: str = "grid",
        output_img_prefix: str = "",
        shuffle: bool = False,
        draw_label: bool = False,
    ):
        super().__init__(nodes)
        self.output_dir = Path(output_dir)
        self.offset_x = offset_x
        self.offset_y = offset_y
        self.width = width
        self.height = height
        self.gap = gap
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.column = column
        self.row = row
        self.output_img_suffix = output_img_suffix
        self.output_img_prefix = output_img_prefix
        self.shuffle = shuffle
        self.draw_label = draw_label

    @staticmethod
    def _label_font(size: int = 12):
        if sys.platform.startswith('linux'):
            for path in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
                if Path(path).exists():
                    return ImageFont.truetype(path, size)
        return ImageFont.load_default()

    def place(self, node: ChainNode, idx: int) -> tuple[Image.Image, int, int]:
        img = node.image
        w, h = img.size
        if w > self.grid_width or h > self.grid_height:
            scale = min(self.grid_width / w, self.grid_height / h)
            w, h = round(w * scale), round(h * scale)
            img = img.resize((w, h), Image.Resampling.LANCZOS)
        r, c = divmod(idx, self.column)
        x = self.offset_x + c * (self.grid_width + self.gap) + (self.grid_width - w) // 2
        y = self.offset_y + r * (self.grid_height + self.gap) + (self.grid_height - h) // 2
        return img, x, y

    def output(self) -> list[ChainNode]:
        nodes = list(self.nodes)
        if self.shuffle:
            random.shuffle(nodes)

        capacity = self.row * self.column
        grid_nodes = []
        for batch_idx, start in enumerate(range(0, len(nodes), capacity)):
            batch = nodes[start:start + capacity]
            canvas = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))
            for idx, node in enumerate(batch):
                img, x, y = self.place(node, idx)
                canvas.alpha_composite(img, (x, y))
                node.x, node.y, node.width, node.height = x, y, img.width, img.height

            if self.draw_label:
                draw = ImageDraw.Draw(canvas)
                font = self._label_font()
                for node in batch:
                    draw.rectangle((node.x, node.y, node.x + node.width - 1, node.y + node.height - 1),
                                   outline=(255, 0, 0, 255))
                    if node.mark:
                        draw.text((node.x, max(0, node.y - 14)), node.mark,
                                  fill=(255, 0, 0, 255), font=font)

            name_parts = [self.output_img_prefix, str(batch_idx), self.output_img_suffix]
            output_path = self.output_dir / ("_".join(p for p in name_parts if p) + ".png")
            ChainNode(canvas).save(output_path)
            grid_nodes.append(ChainNode(output_path))
        return grid_nodes


def _split_list(lst: list[ChainNode]):
    batches: list[list[ChainNode]] = []
    i = 0
    while i < len(lst):
        batches.append(lst[i:i + 6 * 6])
        i += 6 * 6
    return batches


class SamplesChain(Chain):
    """样本合成链：字循环乱序切批，用 GridChain（可选 BackgroundChain 底板）产出
    {output_dir}/images/{train|val} 网格图。

    create_label=True 时同步写出 YOLO 标签 {output_dir}/labels/{train|val}/*.txt
    （与图片同主干），类别序号为 emblem_classes.json 的 id - 1（YOLO 从 0 开始），
    坐标为按画布归一化的中心点与宽高。
    """

    def __init__(self,
                 name: str = '',
                 bg_nodes: list[ChainNode] | None = None,
                 nodes: list[ChainNode] | None = None,
                 is_train: bool = True,
                 create_label: bool = True,
                 loop: int = 5,
                 draw_label: bool = False,
                 output_dir: Path = TEMP_DIR):
        super().__init__(nodes)
        self.name = name
        self.is_train = is_train
        self.create_label = create_label
        self.loop = loop
        self.bg_nodes = bg_nodes
        self.draw_label = draw_label
        self.output_dir = Path(output_dir)
        self.class_id = self._class_id(name) if create_label else -1

    @staticmethod
    def _class_id(name: str) -> int:
        classes = json.loads((RES_DIR / "emblem_classes.json").read_text(encoding="utf-8"))
        for entry in classes:
            if entry["name"] == name:
                return entry["id"] - 1
        raise ValueError(f"emblem_classes.json 中不存在分类 {name}")

    def output(self) -> list[ChainNode]:
        grid_output_dir = self.output_dir / "images" / ("train" if self.is_train else "val")
        label_output_dir = self.output_dir / "labels" / ("train" if self.is_train else "val")

        for i in range(self.loop):
            # 同一个序列乱序后标记数据也会修改，不支持浅拷贝也不支持多线程
            random.shuffle(self.nodes)
            for j, batch in enumerate(_split_list(self.nodes)):
                grid_chain = GridChain(
                    nodes=batch,
                    draw_label=self.draw_label,
                    output_dir=grid_output_dir,
                    offset_x=10,
                    offset_y=10,
                    width=640,
                    height=640,
                    gap=4,
                    grid_width=100,
                    grid_height=100,
                    column=6,
                    row=6,
                    output_img_suffix=f"{self.name}_{i}_{'train' if self.is_train else 'val'}_{j}",
                    output_img_prefix="grid",
                    shuffle=False
                )
                if not self.bg_nodes is None:
                    chain = grid_chain.output()
                    bg_chain = BackgroundChain(bg_nodes=self.bg_nodes, chain=chain)
                    grid_nodes = bg_chain.output()
                else:
                    grid_nodes = grid_chain.output()

                if self.create_label:
                    for grid_node in grid_nodes:
                        self._write_label(grid_node.image_path, batch, grid_chain, label_output_dir)
        return []

    def _write_label(self, image_path: Path, batch: list[ChainNode], grid_chain: GridChain, label_output_dir: Path) -> None:
        lines = []
        for node in batch:
            cx = (node.x + node.width / 2) / grid_chain.width
            cy = (node.y + node.height / 2) / grid_chain.height
            nw = node.width / grid_chain.width
            nh = node.height / grid_chain.height
            lines.append(f"{self.class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        label_path = label_output_dir / (image_path.stem + ".txt")
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote label {label_path}")
