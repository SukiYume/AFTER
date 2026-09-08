"""记录处理输入及参数，供产物复用和运行清单核验。"""

import hashlib
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np


def file_sha256(path):
    """流式计算文件内容摘要，内存用量与文件大小无关。"""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(values):
    """同时核对数值、数据类型和维度。"""
    values = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(f"{values.dtype.str}:{values.shape}".encode("ascii"))
    digest.update(memoryview(values).cast("B"))
    return digest.hexdigest()


def signature(payload):
    """为由普通 JSON 类型构成的处理配置生成稳定摘要。"""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def code_signature(*paths):
    """记录当前源码内容，包含尚未提交的代码改动。"""
    return signature({Path(path).name: file_sha256(path) for path in paths})


def dependency_versions(*names):
    """记录执行环境中的包版本。"""
    versions = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "unavailable"
    return versions


def file_identity(path, *, content=False):
    """记录文件位置；小文件和切片可选内容摘要，原始 FITS 使用大小与时间。"""
    path = Path(path).expanduser().resolve()
    result = {"path": str(path)}
    if path.is_file():
        stat = path.stat()
        result.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        if content:
            result["sha256"] = file_sha256(path)
    return result


def write_json_atomic(path, payload):
    """完成临时文件后原子替换运行清单。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
