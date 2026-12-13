import re
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Sequence

import joblib
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, training=False):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.num_heads = num_heads
        self.training = training

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        # 1. 一次性投影得到 Q, K, V
        qkv = self.qkv_proj(x).reshape(batch_size, seq_len, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_output = F.scaled_dot_product_attention(
            q, k, v, 
            is_causal=True,
            dropout_p=0.1 if self.training else 0.0
        )
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, seq_len, -1)
        return self.out_proj(attn_output)
    
    
@contextmanager
def export_dir(model_path: Path | str):
    """创建并交出 ONNX 导出目录（兼容传入 str）：导出失败时仅回收本次产生的文件，已有内容不受影响"""
    model_path = Path(model_path)
    existed = model_path.is_dir()
    before = set(model_path.iterdir()) if existed else set()
    try:
        model_path.mkdir(parents=True, exist_ok=True)
        yield model_path
    except BaseException:
        if model_path.is_dir():
            for leftover in sorted(model_path.rglob("*"), reverse=True):
                if leftover in before:
                    continue
                if leftover.is_dir():
                    shutil.rmtree(leftover, ignore_errors=True)
                else:
                    leftover.unlink(missing_ok=True)
        if not existed:
            shutil.rmtree(model_path, ignore_errors=True)
        raise


def dump_joblib(obj, model_path: Path | str) -> None:
    """保存 joblib 模型文件；写入失败时清理本次新建的文件，避免留下可被误加载的半成品"""
    model_path = Path(model_path)
    created = not model_path.exists()
    try:
        joblib.dump(obj, model_path)
    except BaseException:
        if created:
            model_path.unlink(missing_ok=True)
        raise


FEATURES_NAME_PREFIX = "feature"
TARGETS_NAME_PREFIX = "target"

# 变量名转文件名时需剔除文件系统不允许的字符（Windows: \ / : * ? " < > | 等）
_ILLEGAL_FILE_CHARS = re.compile(r"[^\w.\-]+", re.UNICODE)


def default_variable_names(count: int, prefix: str) -> list[str]:
    """生成默认变量名：features_0~N-1 / target_0~N-1"""
    count = int(count)
    return [f"{prefix}_{i}" for i in range(count)] if count > 0 else []


def check_variable_names(names: Optional[Sequence], count: int, kind: str = "feature") -> Optional[list[str]]:
    """校验传入的变量名：数量需与数据维度一致，且各项为非空字符串、互不重复"""
    if names is None:
        return None
    if isinstance(names, str):
        raise TypeError(f'The {kind} names must be a list of strings, but a single string "{names}" was given.')
    names = [name.strip() if isinstance(name, str) else name for name in names]
    count = int(count)
    if len(names) != count:
        raise ValueError(
            f"The number of {kind} names is {len(names)}, which does not match the {kind} dimension of the given data ({count})."
        )
    for i, name in enumerate(names):
        if not isinstance(name, str) or not name:
            raise ValueError(f"Invalid {kind} name at index {i}: {name!r}, expected a non-empty string.")
    duplicated = sorted({name for name in names if names.count(name) > 1})
    if duplicated:
        raise ValueError(f"Duplicate {kind} names are not allowed: {duplicated}.")
    return names


def resolve_variable_names(
    names: Optional[Sequence],
    count: int,
    prefix: str,
    recorded: Optional[Sequence] = None,
    kind: str = "feature"
) -> list[str]:
    """按「传入变量名 -> 训练时已记录的变量名 -> 默认变量名」的顺序解析变量名"""
    checked = check_variable_names(names, count, kind)
    if checked is not None:
        return checked
    if recorded is not None and len(recorded) == int(count):
        return list(recorded)
    return default_variable_names(count, prefix)


def safe_file_stem(name: str, fallback: str = "unnamed", max_length: int = 64) -> str:
    """把变量名转换为跨平台安全的文件名片段"""
    stem = _ILLEGAL_FILE_CHARS.sub("_", str(name).strip()).strip("._-")
    return stem[:max_length].rstrip("._-") or fallback


def onnx_model_stems(prefix: str, names: Sequence) -> list[str]:
    """按目标变量名为每个 ONNX 子模型生成唯一名称，同时用作文件名与 ONNX 图名"""
    used: set[str] = set()
    stems: list[str] = []
    for idx, name in enumerate(names):
        stem = f"{prefix}_{safe_file_stem(name)}"
        unique, tail = stem, idx
        while unique in used:
            tail += 1
            unique = f"{stem}_{tail}"
        used.add(unique)
        stems.append(unique)
    return stems


class ModelABC:
    # 特征/目标变量名：由 train(features=..., labels=...) 记录，为空时按 features_0-N / target_0-N 生成
    _features: Optional[list[str]] = None
    _labels: Optional[list[str]] = None

    @property
    def feature_names(self) -> list[str]:
        """当前模型记录的特征变量名"""
        return list(self._features or [])

    @property
    def label_names(self) -> list[str]:
        """当前模型记录的目标变量名"""
        return list(self._labels or [])

    def _record_variable_names(self, x_train, y_train, features: Optional[Sequence] = None, labels: Optional[Sequence] = None) -> tuple[list[str], list[str]]:
        """train() 训练前调用：校验变量名数量与数据维度一致并记录，未提供时补默认变量名"""
        x_shape = tuple(getattr(x_train, "shape", None) or np.shape(x_train))
        y_shape = tuple(getattr(y_train, "shape", None) or np.shape(y_train))
        num_features = int(x_shape[-1]) if x_shape else 0
        num_labels = int(y_shape[-1]) if len(y_shape) > 1 else 1
        self._features = resolve_variable_names(features, num_features, FEATURES_NAME_PREFIX, self._features, "feature")
        self._labels = resolve_variable_names(labels, num_labels, TARGETS_NAME_PREFIX, self._labels, "label")
        return self._features, self._labels

    def _variable_names_for_save(self, features: Optional[Sequence] = None, labels: Optional[Sequence] = None) -> tuple[list[str], list[str]]:
        """save_model() 调用：解析用于模型文件命名的变量名，未提供时沿用训练记录，再无则补默认变量名"""
        num_features = getattr(self, "_num_features", 0) or len(self._features or [])
        num_labels = getattr(self, "_num_labels", 0) or len(self._labels or [])
        return (
            resolve_variable_names(features, num_features, FEATURES_NAME_PREFIX, self._features, "feature"),
            resolve_variable_names(labels, num_labels, TARGETS_NAME_PREFIX, self._labels, "label"),
        )

    def _load_variable_names(self, model_info: dict) -> None:
        """load_model() 调用：恢复模型文件中记录的变量名，缺失或维度不符时补默认变量名"""
        num_features = int(model_info.get("num_features", 0) or 0)
        num_labels = int(model_info.get("num_labels", 0) or 0)
        features = model_info.get("features")
        labels = model_info.get("labels")
        self._features = (
            list(features) if features and len(features) == num_features
            else default_variable_names(num_features, FEATURES_NAME_PREFIX)
        )
        self._labels = (
            list(labels) if labels and len(labels) == num_labels
            else default_variable_names(num_labels, TARGETS_NAME_PREFIX)
        )

    def train(self, x_train, y_train, features: Optional[list[str]] = None, labels: Optional[list[str]] = None, **kwargs):
        raise NotImplementedError("train method is not implemented")
    def evaluate(self, x_val, y_val, **kwargs):
        raise NotImplementedError("evaluate method is not implemented")
    def predict(self, x_test, **kwargs):
        raise NotImplementedError("predict method is not implemented")
    def load_model(self, model_path, **kwargs):
        raise NotImplementedError("load_model method is not implemented")
    def save_model(self, model_path, features: Optional[list[str]] = None, labels: Optional[list[str]] = None, **kwargs):
        raise NotImplementedError("save_model method is not implemented")
