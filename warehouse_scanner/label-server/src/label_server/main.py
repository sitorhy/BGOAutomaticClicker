import ctypes
import json
import os
import threading
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel

from warehouse_scanner.config import RES_DIR, ROOT_DIR
from warehouse_scanner.tmpl_annotate import annotate
from warehouse_scanner.tmpl_match_gpu import annotate_gpu

app = FastAPI(title="label-server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

INPUT_DIRS = [ RES_DIR / "input_chain_01", RES_DIR / "input_chain_02" ]
EMBLEM_CLASSES_PATH = RES_DIR / "emblem_classes.json"
LABELS_DIR = ROOT_DIR / "labels"
NEGATIVE_DIR = ROOT_DIR / "negative"

# 自动检测的模板范围：徽标 + 冠位徽标两个目录，外加扩展徽标的其他Union
DETECT_TEMPLATE_DIRS = [RES_DIR / "徽标", RES_DIR / "冠位徽标"]
DETECT_TEMPLATE_FILES = [RES_DIR / "扩展徽标" / "其他Union.png"]


def detect_templates() -> list[Path]:
    templates = [
        path
        for directory in DETECT_TEMPLATE_DIRS
        for path in sorted(directory.iterdir())
        if path.is_file() and path.suffix.lower() == ".png"
    ]
    return [*templates, *DETECT_TEMPLATE_FILES]


@app.get("/api/emblem-classes")
def list_emblem_classes() -> list[dict[str, Any]]:
    """返回默认职阶定义 res/emblem_classes.json。"""
    return json.loads(EMBLEM_CLASSES_PATH.read_text(encoding="utf-8"))


_AT_FDCWD = -100
_STATX_BTIME = 0x800


class _StatxTimestamp(ctypes.Structure):
    _fields_ = [
        ("tv_sec", ctypes.c_int64),
        ("tv_nsec", ctypes.c_uint32),
        ("reserved", ctypes.c_int32),
    ]


class _Statx(ctypes.Structure):
    _fields_ = [
        ("mask", ctypes.c_uint32),
        ("blksize", ctypes.c_uint32),
        ("attributes", ctypes.c_uint64),
        ("nlink", ctypes.c_uint32),
        ("uid", ctypes.c_uint32),
        ("gid", ctypes.c_uint32),
        ("mode", ctypes.c_uint16),
        ("spare0", ctypes.c_uint16),
        ("ino", ctypes.c_uint64),
        ("size", ctypes.c_uint64),
        ("blocks", ctypes.c_uint64),
        ("attributes_mask", ctypes.c_uint64),
        ("atime", _StatxTimestamp),
        ("btime", _StatxTimestamp),
        ("ctime", _StatxTimestamp),
        ("mtime", _StatxTimestamp),
        ("rdev_major", ctypes.c_uint32),
        ("rdev_minor", ctypes.c_uint32),
        ("dev_major", ctypes.c_uint32),
        ("dev_minor", ctypes.c_uint32),
        ("mnt_id", ctypes.c_uint64),
        ("dio_mem_align", ctypes.c_uint32),
        ("dio_offset_align", ctypes.c_uint32),
        ("spare3", ctypes.c_uint64 * 12),
    ]


_libc = ctypes.CDLL(None, use_errno=True)
_statx = getattr(_libc, "statx", None)
if _statx is not None:
    _statx.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint, ctypes.POINTER(_Statx)]
    _statx.restype = ctypes.c_int


def file_birth_time(path: Path) -> float:
    """文件创建时间；statx 不可用或文件系统不记录 btime 时退回 ctime。"""
    if _statx is not None:
        buf = _Statx()
        if _statx(_AT_FDCWD, os.fsencode(path), 0, _STATX_BTIME, ctypes.byref(buf)) == 0 and buf.mask & _STATX_BTIME:
            return buf.btime.tv_sec + buf.btime.tv_nsec / 1e9
    return path.stat().st_ctime


@app.get("/api/input-files")
def list_input_files() -> list[dict[str, str]]:
    """列出 INPUT_DIRS 下的待标注文件，按文件创建时间递增排序。"""
    files = [
        path
        for input_dir in INPUT_DIRS
        for path in input_dir.iterdir()
        if path.is_file()
    ]
    files.sort(key=lambda path: (file_birth_time(path), path.name))
    return [
        {"file": path.name, "type": path.suffix.lstrip("."), "path": str(path)}
        for path in files
    ]


def resolve_input_file(path: str) -> Path:
    target = Path(path).resolve()
    if not any(target.is_relative_to(root.resolve()) for root in INPUT_DIRS):
        raise HTTPException(status_code=403, detail="path is not inside INPUT_DIRS")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="file not found")
    return target


@app.get("/api/input-files/content")
def read_input_file(path: str) -> FileResponse:
    """按物理路径返回 INPUT_DIRS 内文件的内容，供前端图片直接引用。"""
    return FileResponse(resolve_input_file(path))


def resolve_res_file(path: str) -> Path:
    target = (ROOT_DIR / path).resolve()
    if not target.is_relative_to(RES_DIR.resolve()):
        raise HTTPException(status_code=403, detail="path is not inside RES_DIR")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="file not found")
    return target


@app.get("/api/emblem-classes/image")
def read_emblem_class_image(path: str) -> FileResponse:
    """按仓库相对路径返回 res/ 下的职阶模板图片，供前端类别下拉显示。"""
    return FileResponse(resolve_res_file(path))


class DetectRequest(BaseModel):
    path: str


class SaveLabelsRequest(BaseModel):
    path: str
    text: str


def labels_path_of(target: Path) -> Path:
    return LABELS_DIR / f"{target.stem}.txt"


def read_labels(labels_path: Path) -> list[str]:
    return [
        line.strip()
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def label_result(target: Path, labels: list[str]) -> dict[str, Any]:
    with Image.open(target) as image:
        width, height = image.size
    return {"width": width, "height": height, "labels": labels}


def parse_label_line(line: str) -> tuple[int, float, float, float, float]:
    fields = line.split()
    if len(fields) != 5:
        raise ValueError(f"字段数应为 5：{line}")
    class_id = int(fields[0])
    values = [float(field) for field in fields[1:]]
    if not all(0.0 <= value <= 1.0 for value in values):
        raise ValueError(f"归一化数值应在 [0, 1]：{line}")
    return class_id, *values


@app.get("/api/detect-cache")
def detect_cache_state(path: str) -> dict[str, bool]:
    """查询指定图片的检测缓存是否已存在。"""
    return {"exists": labels_path_of(resolve_input_file(path)).is_file()}


@app.get("/api/detect-cache/labels")
def read_detect_cache(path: str) -> dict[str, Any]:
    """读取缓存的 YOLO 标签，缓存不存在时返回 404。"""
    target = resolve_input_file(path)
    labels_path = labels_path_of(target)
    if not labels_path.is_file():
        raise HTTPException(status_code=404, detail="detect cache not found")
    return label_result(target, read_labels(labels_path))


@app.post("/api/detect-cache")
def save_detect_cache(request: SaveLabelsRequest) -> dict[str, Any]:
    """用前端提交的标记文件文本覆盖缓存，返回更新后的标签。"""
    target = resolve_input_file(request.path)
    lines = [line.strip() for line in request.text.splitlines() if line.strip()]
    try:
        parsed = [parse_label_line(line) for line in lines]
    except ValueError as error:
        raise HTTPException(status_code=400, detail=f"非法标签：{error}")
    labels = [" ".join([str(class_id)] + [f"{value:.6f}" for value in values]) for class_id, *values in parsed]
    labels_path = labels_path_of(target)
    labels_path.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
    return label_result(target, labels)


@app.delete("/api/detect-cache")
def delete_detect_cache(path: str) -> dict[str, bool]:
    """删除指定图片的检测缓存，便于重新检测。返回删除后的缓存状态。"""
    target = resolve_input_file(path)
    labels_path = labels_path_of(target)
    labels_path.unlink(missing_ok=True)
    return {"exists": labels_path.is_file()}


@app.post("/api/auto-detect")
def auto_detect(request: DetectRequest) -> dict[str, Any]:
    """用 detect_templates() 的模板检测指定图片，返回 YOLO 标签。

    类别 id 仍由 emblem_classes.json 按模板文件名解析，模板必须已登记在该 JSON 中。
    结果持久化在 labels/<图片名>.txt，命中缓存时直接返回文件内容，不再重跑匹配。
    """
    target = resolve_input_file(request.path)
    labels_path = labels_path_of(target)
    if not labels_path.is_file():
        annotate(
            target,
            detect_templates(),
            labels_dir=LABELS_DIR,
            threshold=0.7,
            scale_range=(0.25, 1.05),
            scale_step=0.01,
            classes_json=EMBLEM_CLASSES_PATH,
        )
    return label_result(target, read_labels(labels_path))


GPU_DETECT_LOCK = threading.Lock()


@app.post("/api/auto-detect-gpu")
def auto_detect_gpu(request: DetectRequest) -> dict[str, Any]:
    """auto_detect 的 GPU 版（约 20s/张），缓存语义与 CPU 版完全相同。

    峰值显存约 7GB，加锁串行化，避免并发请求叠加显存导致 OOM。
    """
    if not torch.cuda.is_available():
        raise HTTPException(status_code=503, detail="CUDA 不可用，无法使用 GPU 检测")
    target = resolve_input_file(request.path)
    labels_path = labels_path_of(target)
    with GPU_DETECT_LOCK:
        if not labels_path.is_file():
            annotate_gpu(
                target,
                detect_templates(),
                labels_dir=LABELS_DIR,
                threshold=0.7,
                scale_range=(0.25, 1.05),
                scale_step=0.01,
                classes_json=EMBLEM_CLASSES_PATH,
            )
    return label_result(target, read_labels(labels_path))


class NegativeRequest(BaseModel):
    path: str
    x: int
    y: int
    width: int
    height: int


@app.get("/api/negatives")
def list_negatives(
    page: int = Query(1, ge=1),
    page_size: int = Query(9, ge=1, le=99, alias="pageSize"),
) -> dict[str, Any]:
    """按修改时间倒序分页返回 negative/ 下的反样本图片名。"""
    if not NEGATIVE_DIR.is_dir():
        return {"total": 0, "page": page, "pageSize": page_size, "items": []}
    files = sorted(
        (
            path
            for path in NEGATIVE_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        ),
        key=lambda path: (path.stat().st_mtime, path.name),
        reverse=True,
    )
    start = (page - 1) * page_size
    return {
        "total": len(files),
        "page": page,
        "pageSize": page_size,
        "items": [path.name for path in files[start:start + page_size]],
    }


@app.get("/api/negatives/content")
def read_negative_image(name: str) -> FileResponse:
    """按文件名返回 negative/ 下的反样本图片，供前端网格预览。"""
    if Path(name).name != name:
        raise HTTPException(status_code=403, detail="invalid file name")
    target = NEGATIVE_DIR / name
    if not target.is_file():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(target)


@app.post("/api/negatives")
def add_negative(request: NegativeRequest) -> dict[str, Any]:
    """裁剪输入图片的指定区域，保存为 negative/ 下的反样本切片。"""
    target = resolve_input_file(request.path)
    NEGATIVE_DIR.mkdir(parents=True, exist_ok=True)
    with Image.open(target) as image:
        image = image.convert("RGB")
        left = min(max(0, request.x), image.width - 1)
        top = min(max(0, request.y), image.height - 1)
        right = min(max(left + 1, request.x + request.width), image.width)
        bottom = min(max(top + 1, request.y + request.height), image.height)
        crop = image.crop((left, top, right, bottom))
        name = f"{target.stem}_{left}_{top}_{right - left}x{bottom - top}.png"
        crop.save(NEGATIVE_DIR / name, format="PNG")
    return {"file": name}


def run() -> None:
    import uvicorn

    uvicorn.run("label_server.main:app", reload=True)
