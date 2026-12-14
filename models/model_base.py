import re
import shutil
import warnings
import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional, Sequence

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


# ---------------------------------------------------------- 训练数据统计量
# save_model() 随模型落盘，predict() 依据 max/min 判断输入是否超出训练数据范畴
# 统计项：min/max/mean/std/median/mode（众数并列时取较小值），mode_count 为众数出现次数（续训合并时为下界估计）
DATA_STATS_KEYS = ("min", "max", "mean", "std", "median", "mode")
DATA_STATS_EXTRA_KEYS = ("mode_count",)
DATA_STATS_ROUND = 6
# 越界判定的浮点容差（比例），吸收取整与 float 运算误差，避免把域内值误判为越界
RANGE_EPS_RATIO = 1e-9


class OutOfRangeWarning(UserWarning):
    """推理输入超出训练数据取值范围时发出的警告类型（可按需过滤）"""


def _data_columns(array: Any) -> list:
    """按最后一维把数据切分成列；一维视为单列（train 传入的是 2-D 特征矩阵）"""
    matrix = np.asarray(array)
    if matrix.ndim <= 1:
        return [matrix.reshape(-1)]
    return [matrix[..., index] for index in range(matrix.shape[-1])]


def _round_outward(value: float, mode: str) -> float:
    """把边界取整到 DATA_STATS_ROUND 位小数，且方向朝训练区间外，避免因舍入误报越界"""
    number = float(value)
    factor = 10 ** DATA_STATS_ROUND
    scaled = number * factor
    if not math.isfinite(scaled):
        return number
    whole = math.floor(scaled) if mode == "min" else math.ceil(scaled)
    return whole / factor


def _column_stats(column: Any) -> dict:
    """统计单列的 max/min/mean/std/median；非数值列或全为 NaN/inf 时 numeric=False"""
    stats: dict[str, Any] = {"numeric": False, "count": 0}
    stats.update(dict.fromkeys(DATA_STATS_KEYS + DATA_STATS_EXTRA_KEYS))
    try:
        values = np.asarray(column, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return stats
    values = values[np.isfinite(values)]
    if values.size == 0:
        return stats
    stats["numeric"] = True
    stats["count"] = int(values.size)
    # min/max 朝区间外取整，mean/std/median 用普通舍入
    stats["min"] = _round_outward(values.min(), "min")
    stats["max"] = _round_outward(values.max(), "max")
    stats["mean"] = round(float(values.mean()), DATA_STATS_ROUND)
    stats["std"] = round(float(values.std()), DATA_STATS_ROUND)
    stats["median"] = round(float(np.median(values)), DATA_STATS_ROUND)
    # 众数：出现次数最多的取值，并列时取数值较小者（np.unique 已升序）
    uniques, frequencies = np.unique(values, return_counts=True)
    top = int(frequencies.argmax())
    stats["mode"] = round(float(uniques[top]), DATA_STATS_ROUND)
    stats["mode_count"] = int(frequencies[top])
    return stats


def compute_variable_stats(array: Any, names: Sequence[str]) -> list[dict]:
    """按变量名顺序逐列统计，返回与 names 等长的统计字典列表"""
    columns = _data_columns(array)
    stats = []
    for index, name in enumerate(names):
        column = columns[index] if index < len(columns) else np.array([], dtype=float)
        stats.append({"name": str(name), **_column_stats(column)})
    return stats


def compute_data_stats(x_train: Any, y_train: Any, feature_names: Sequence[str], label_names: Sequence[str]) -> dict:
    """汇总训练数据每个特征与每个目标的取值范围与分布数字"""
    matrix = np.asarray(x_train)
    return {
        "n_samples": int(matrix.shape[0]) if matrix.ndim >= 1 else 0,
        "features": compute_variable_stats(x_train, feature_names),
        "labels": compute_variable_stats(y_train, label_names),
    }


def _merged_column_stats(previous: dict, current: dict) -> dict:
    """合并两批数据的单列统计：min/max 取并集，mean/std 精确合并，median/mode 按样本数加权近似（众数仅保留单值，跨批次为估计值）"""
    old_count = int(previous.get("count", 0) or 0)
    new_count = int(current.get("count", 0) or 0)
    if not previous.get("numeric") or not current.get("numeric") or old_count == 0:
        return current
    if new_count == 0:
        return previous
    old_mean, new_mean = float(previous["mean"]), float(current["mean"])
    total = old_count + new_count
    delta = new_mean - old_mean
    mean = old_mean + delta * new_count / total
    variance = (
        old_count * float(previous["std"]) ** 2 + new_count * float(current["std"]) ** 2
        + delta * delta * old_count * new_count / total
    ) / total
    old_mode, new_mode = float(previous["mode"]), float(current["mode"])
    old_mode_count = int(previous.get("mode_count", 0) or 0)
    new_mode_count = int(current.get("mode_count", 0) or 0)
    if old_mode == new_mode:
        mode, mode_count = old_mode, old_mode_count + new_mode_count
    elif new_mode_count > old_mode_count or (new_mode_count == old_mode_count and new_mode < old_mode):
        # 两批众数不同：二者在合并后至少各出现各自的次数，取次数较多者为众数，
        # 并列时沿用单批规则取数值较小者，mode_count 为保守下界
        mode, mode_count = new_mode, new_mode_count
    else:
        mode, mode_count = old_mode, old_mode_count
    return {
        "name": current.get("name", previous.get("name")),
        "numeric": True,
        "count": total,
        "min": _round_outward(min(float(previous["min"]), float(current["min"])), "min"),
        "max": _round_outward(max(float(previous["max"]), float(current["max"])), "max"),
        "mean": round(mean, DATA_STATS_ROUND),
        "std": round(math.sqrt(max(variance, 0.0)), DATA_STATS_ROUND),
        "median": round(
            (old_count * float(previous["median"]) + new_count * float(current["median"])) / total,
            DATA_STATS_ROUND,
        ),
        "mode": round(mode, DATA_STATS_ROUND),
        "mode_count": max(1, int(mode_count)),
    }


def _stats_covered_by(previous: Optional[dict], current: dict) -> bool:
    """本次数据是否已覆盖历史记录（视为携带全量数据重训，而不是只喂新增批次）

    判定条件：变量名一致、样本数不少于历史、且每列取值区间都包住历史区间。
    仅追加新批次时本次区间通常小于历史区间，不会命中此条件。
    """
    if not isinstance(previous, dict):
        return False
    if int(current.get("n_samples", 0) or 0) < int(previous.get("n_samples", 0) or 0):
        return False
    for key in ("features", "labels"):
        old_items = previous.get(key) or []
        new_items = current.get(key) or []
        if len(old_items) != len(new_items):
            return False
        for old, new in zip(old_items, new_items):
            if old.get("name") != new.get("name"):
                return False
            if not new.get("numeric"):
                return False
            if not old.get("numeric"):
                continue
            if float(new["min"]) > float(old["min"]) or float(new["max"]) < float(old["max"]):
                return False
    return True


def merge_data_stats(previous: Optional[dict], current: dict) -> dict:
    """合并历史统计与本次训练数据统计

    * 无历史记录，或本次已覆盖历史（同一批/包含历史的全量重训）：以本次统计为准
    * 本次仅为新增批次：样本数累加，min/max 取并集，mean/std 精确合并，median 加权近似
    """
    if not isinstance(previous, dict) or not previous.get("features"):
        return current
    old_features = previous.get("features") or []
    old_labels = previous.get("labels") or []
    new_features = current.get("features") or []
    new_labels = current.get("labels") or []
    if len(old_features) != len(new_features) or len(old_labels) != len(new_labels):
        return current
    if _stats_covered_by(previous, current):
        return current
    return {
        "n_samples": int(previous.get("n_samples", 0) or 0) + int(current.get("n_samples", 0) or 0),
        "features": [_merged_column_stats(old, new) for old, new in zip(old_features, new_features)],
        "labels": [_merged_column_stats(old, new) for old, new in zip(old_labels, new_labels)],
    }


class ModelABC:
    # 特征/目标变量名：由 train(features=..., labels=...) 记录，为空时按 features_0-N / target_0-N 生成
    _features: Optional[list[str]] = None
    _labels: Optional[list[str]] = None

    # 是否支持续训（在已训练模型上继续学习新数据）：
    #   True  —— 新数据并入历史统计（min/max 取并集，mean/std/median/mode 基于原有结果更新）
    #   False —— 不支持续训，每次训练都全新拟合，直接采用新数据的统计量
    supports_continue_train: bool = True

    # 训练数据统计量（max/min/mean/std/median/mode）与最近一次 predict() 的越界提示
    _data_stats: Optional[dict] = None
    _range_warnings: Optional[list[str]] = None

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

    @property
    def data_stats(self) -> Optional[dict]:
        """训练时记录的各特征/目标的最大值、最小值、均值、标准差、中位数"""
        return self._data_stats

    @property
    def range_warnings(self) -> list[str]:
        """最近一次 predict() 命中的取值越界说明，空列表表示未越界"""
        return list(self._range_warnings or [])

    def _record_data_stats(self, x_train, y_train) -> None:
        """train() 中调用：记录本次训练数据的统计量

        * 不支持续训的模型：每次训练都是全新拟合，直接采用本次数据的统计量
        * 支持续训的模型：把本次数据并入历史统计（min/max 取并集，mean/std/median/mode 更新）；
          若本次数据已覆盖历史区间（携带全量数据重训）则采用本次统计，避免样本被重复累加
        """
        if self._fitted and not self._matches_trained_dimension(x_train, y_train):
            # 续训维度不符时 train() 会抛错，此处保持原有统计量不被污染
            return
        stats = compute_data_stats(x_train, y_train, self.feature_names, self.label_names)
        previous = self._data_stats if (self._fitted and self.supports_continue_train) else None
        self._data_stats = merge_data_stats(previous, stats)
        self._range_warnings = None

    def _matches_trained_dimension(self, x_train, y_train) -> bool:
        """判断本次数据维度是否与已训练模型一致"""
        x_shape = tuple(getattr(x_train, "shape", None) or np.shape(x_train))
        y_shape = tuple(getattr(y_train, "shape", None) or np.shape(y_train))
        num_features = int(x_shape[-1]) if x_shape else 0
        num_labels = int(y_shape[-1]) if len(y_shape) > 1 else 1
        return num_features == int(self._num_features) and num_labels == int(self._num_labels)

    def _data_stats_for_save(self, features: Optional[Sequence] = None, labels: Optional[Sequence] = None) -> Optional[dict]:
        """save_model() 调用：让统计量中的变量名与最终落盘的变量名保持一致"""
        if not self._data_stats:
            return None

        def rename(items: list, names: Optional[Sequence]) -> list:
            items = [dict(item) for item in items]
            if names and len(names) == len(items):
                for item, name in zip(items, names):
                    item["name"] = str(name)
            return items

        return {
            "n_samples": int(self._data_stats.get("n_samples", 0) or 0),
            "features": rename(self._data_stats.get("features") or [], features),
            "labels": rename(self._data_stats.get("labels") or [], labels),
        }

    def _load_data_stats(self, model_info: dict) -> None:
        """load_model() 调用：恢复模型文件中的统计量，旧文件无该字段时保持为空"""
        stats = model_info.get("data_stats")
        self._data_stats = stats if isinstance(stats, dict) else None

    def input_range_warnings(self, x_test) -> list[str]:
        """比对推理输入与训练时的特征取值范围，返回越界说明（不修改输入、不抛异常）"""
        stats = (self._data_stats or {}).get("features") or []
        if not stats:
            return []
        matrix = np.asarray(x_test)
        if matrix.ndim <= 1:
            columns = [np.asarray([value], dtype=float) for value in matrix.reshape(-1).tolist()]
        else:
            columns = [matrix[..., index] for index in range(matrix.shape[-1])]
        names = self.feature_names
        messages: list[str] = []
        for index, item in enumerate(stats):
            if index >= len(columns) or not item.get("numeric"):
                continue
            low, high = item.get("min"), item.get("max")
            if low is None or high is None:
                continue
            try:
                values = np.asarray(columns[index], dtype=float).reshape(-1)
            except (TypeError, ValueError):
                continue
            values = values[np.isfinite(values)]
            if values.size == 0:
                continue
            tolerance = RANGE_EPS_RATIO * max(1.0, abs(float(low)), abs(float(high)))
            below = values[values < float(low) - tolerance]
            above = values[values > float(high) + tolerance]
            if below.size == 0 and above.size == 0:
                continue
            name = item.get("name") or (names[index] if index < len(names) else default_variable_names(index + 1, FEATURES_NAME_PREFIX)[index])
            details = []
            if below.size:
                details.append(f"{below.size}/{values.size} value(s) below the training minimum {float(low):g} (as low as {float(below.min()):g})")
            if above.size:
                details.append(f"{above.size}/{values.size} value(s) above the training maximum {float(high):g} (as high as {float(above.max()):g})")
            messages.append(f"Feature '{name}' is outside the training range {float(low):g}~{float(high):g}: " + ", ".join(details))
        return messages

    def _warn_input_range(self, x_test) -> None:
        """predict() 中调用：输入越界时发出风险警告，但仍继续推理

        告警文案只包含越界变量与其训练区间（内容稳定，便于 warnings 模块自动去重，
        避免批量/循环推理刷屏）；逐列的越界样本数与极端值等明细记录在 range_warnings。
        """
        messages = self.input_range_warnings(x_test)
        self._range_warnings = messages
        if not messages:
            return
        stats = (self._data_stats or {}).get("features") or []
        offenders = []
        for index, item in enumerate(stats):
            marker = f"Feature '{item.get('name')}' is outside the training range"
            if any(text.startswith(marker) for text in messages):
                offenders.append(f"'{item.get('name')}' ({float(item['min']):g}~{float(item['max']):g})")
        warnings.warn(
            "Input is out of the training data range, predictions may be unreliable: "
            + ", ".join(offenders) + ". See model.range_warnings for details.",
            OutOfRangeWarning,
            stacklevel=3,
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
