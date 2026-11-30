from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from warehouse_scanner.config import BG_DIR, RES_DIR, TEMP_DIR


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
    """分流链：把输入目录下的徽标图片转为单节点合成链，按文件名打上稀有度+职阶标记。

    黑卡额外带 "铁卡" 别名；search(tags) 返回 tags 全部命中的节点，与 output 同类型，
    可直接作为输出口接入后续链。
    """

    def __init__(self, input_dir_list: list[Path]):
        super().__init__()
        self.input_dir_list = input_dir_list

    @staticmethod
    def tags_from_stem(stem: str) -> list[str]:
        # 文件名 = 中文稀有度 + 职阶（首个 ASCII 字母处切开），如 银卡Archer、冠位Extra1
        split = next((i for i, ch in enumerate(stem) if ch.isascii() and ch.isalpha()), len(stem))
        rarity, servant_class = stem[:split], stem[split:]
        tags = ["黑卡", "铁卡"] if rarity == "黑卡" else [rarity]
        if servant_class:
            tags.append(servant_class)
        if servant_class == "Extra1":
            tags.append("Extra")
        if servant_class == "Extra2":
            tags.append("Extra")
        return tags

    def output(self) -> list[ChainNode]:
        if len(self.nodes) > 0:
            return self.nodes
        nodes: list[ClassifyChainNode] = []
        for input_dir in self.input_dir_list:
            input_dir = Path(input_dir)
            if not input_dir.is_dir():
                print(f"{YELLOW}输入目录 {input_dir} 不存在，跳过{RESET}")
                continue
            for image_path in sorted(input_dir.iterdir()):
                if image_path.is_file() and image_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    nodes.append(ClassifyChainNode(image_path, tags=self.tags_from_stem(image_path.stem)))
        self.nodes = nodes
        return nodes

    def search(self, tags: list[str]) -> list[ChainNode]:
        wanted = set(tags)
        return [node for node in self.output() if wanted.issubset(node.tags)]
