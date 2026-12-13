r"""过程控制变量（features）参数推荐脚本。

基于已训练的过程模型做逆向求解：给定目标（targets）的期望值或允许范围，指定需要推荐的过程
控制变量（features），其余变量按指定的固定值代入，搜索出一组最贴近期望的控制变量取值。

用法示例（bash 以反斜杠续行，PowerShell 以反引号续行，也可写成一整行）：
    # 1) 用历史数据训练模型并推荐
    python process_parameter_optimization.py \
        --data data/药水分析train.xlsx \
        --features "Fe3+,Fe2+,Cu2+,HCL 滴定,酸度 实时,比重,ORP,线速,蚀刻时间,温度" \
        --labels "正面蚀刻速率,背面蚀刻速率" --model xgboost \
        --target "正面蚀刻速率=50" --target "背面蚀刻速率=20.5:21@0.5" \
        --tune "Fe3+,ORP,线速" --fix "温度=44.2" --fix "蚀刻时间=2.3" \
        --n-trials 400 --top-k 5 --out reports/recommend.json

    # 2) 复用已保存的模型（变量名从模型记录读取，数据仍用于确定取值范围）
    python process_parameter_optimization.py \
        --model xgboost --joblib checkpoints/regression/XGBoost/xgboost.joblib.2026-12-13-20-00-00 \
        --data data/药水分析train.xlsx --target "正面蚀刻速率=49:51" --tune "Fe3+,Cu2+"

    # 3) 全部参数写入配置文件，命令行只需 --config（JSON/YAML 均可）
    python process_parameter_optimization.py --config configs/药水工艺.yaml

    # 4) 内置示例数据快速体验
    python process_parameter_optimization.py --demo

参数语义：
    * --target 名称=值            期望值（点目标）；配合 --tolerance 形成容差带
    * --target 名称=下限:上限      允许范围，范围内不计偏差；@权重 可调整该目标的相对重要性
    * --tune     需要推荐的 features（逗号分隔，可用列序号）；缺省为所有未固定的 features
    * --fix      不参与推荐的 features 固定值，形如 名称=值；未指定的未推荐项取历史数据中位数并在报告中标注
    * --range    覆盖搜索区间，形如 名称=下限:上限 或 名称=下限:上限:步长（给定步长按网格离散搜索）
    * --choices  离散候选值，形如 名称=1,2,4（需与训练时的取值编码一致）
    * 变量名可用模型记录的名称，也可用 1 基列序号（如 "3" 或 "#3"）
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import math
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import optuna

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EPS = 1e-9

# 仅收录回归类模型：过程控制变量推荐需要连续输出
MODEL_ALIASES: dict[str, str] = {
    "xgboost": "models.model_xgboost:XGBoostREG",
    "xgboostreg": "models.model_xgboost:XGBoostREG",
    "lightgbm": "models.model_lightgbm:LightGBMREG",
    "lightgbmreg": "models.model_lightgbm:LightGBMREG",
    "catboost": "models.model_catboost:CatBoostREG",
    "catboostreg": "models.model_catboost:CatBoostREG",
    "randomforest": "models.model_randomforest:RandomForestREG",
    "randomforestreg": "models.model_randomforest:RandomForestREG",
    "rf": "models.model_randomforest:RandomForestREG",
    "svm": "models.model_svm:SVRModel",
    "svr": "models.model_svm:SVRModel",
    "gp": "models.model_gp:GPRModel",
    "gpr": "models.model_gp:GPRModel",
    "gprmodel": "models.model_gp:GPRModel",
    "linear": "models.model_linear:LinearRegressionModel",
    "linearregression": "models.model_linear:LinearRegressionModel",
    "ridge": "models.model_linear:RidgeREG",
    "bayesianridge": "models.model_linear:BayesianRidgeModel",
    "elasticnet": "models.model_linear:ElasticNetModel",
}

DEFAULTS: dict[str, Any] = {
    "data": None, "eval_data": None, "joblib": None, "model": "xgboost",
    "features": None, "labels": None, "checkpoint_dir": None, "save_model": None, "export_onnx": None,
    "empty_method": None, "denoise_method": None, "normalization": None,
    "cv": False, "tune_hyparams": False, "model_kwargs": None, "model_kv": None,
    "target": None, "tune": None, "fix": None, "range": None, "choices": None,
    "tolerance": 0.0, "extend": 0.0, "central_weight": 0.0,
    "robust_weight": 0.0, "robust_perturb": 0.01, "robust_samples": 2,
    "n_trials": 400, "seed": 42, "top_k": 5, "out": None, "config": None, "quiet": False,
}


# ---------------------------------------------------------------- 基础解析工具

def flatten_texts(value: Any) -> list[str]:
    """把标量、列表以及 argparse 的 append+nargs 嵌套列表统一成字符串列表"""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for element in value:
            out.extend(flatten_texts(element))
        return out
    if isinstance(value, dict):
        return [f'{key}={item}' for key, item in value.items()]
    return [str(value)]


def as_str_list(value: Any) -> list[str]:
    """把 "a,b" / ["a,b", "c"] / None 统一成 ["a", "b", "c"]"""
    if value is None:
        return []
    if isinstance(value, dict):
        value = list(value.keys())
    raw = flatten_texts(value)
    items: list[str] = []
    for element in raw:
        items.extend(element.split(","))
    return [item.strip() for item in items if item.strip()]


def to_float(text: Any, context: str) -> float:
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise ValueError(f"{context}: 期望数值，实际得到 {text!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"{context}: 数值必须有限，实际得到 {text!r}")
    return value


def split_assignment(text: str, context: str) -> tuple[str, str]:
    if "=" not in text:
        raise ValueError(f"{context}: 期望形如 名称=值 或 名称=下限:上限，实际得到 {text!r}")
    name, _, body = text.partition("=")
    name, body = name.strip(), body.strip()
    if not name or not body:
        raise ValueError(f"{context}: 名称与取值都不能为空，实际得到 {text!r}")
    return name, body


def split_weight(body: str) -> tuple[str, float]:
    """解析尾部 @权重 后缀（名称本身含 @ 时按原样保留）"""
    head, sep, tail = body.rpartition("@")
    if sep and head.strip():
        try:
            return head.strip(), float(tail)
        except ValueError:
            pass
    return body, 1.0


def coerce_value(text: Any) -> Any:
    """把命令行里的 "200" / "true" / "None" / 原文 转成对应的 Python 值"""
    body = str(text).strip()
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        pass
    lowered = body.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in ("none", "null"):
        return None
    return body


def parse_interval(text: str, context: str) -> tuple[float, float, Optional[float]]:
    parts = [p.strip() for p in text.split(":")]
    if len(parts) == 2:
        low, high, step = to_float(parts[0], context), to_float(parts[1], context), None
    elif len(parts) == 3:
        low, high, step = to_float(parts[0], context), to_float(parts[1], context), to_float(parts[2], context)
        if step <= 0:
            raise ValueError(f"{context}: 步长必须大于 0，实际得到 {parts[2]!r}")
    else:
        raise ValueError(f"{context}: 区间应形如 下限:上限 或 下限:上限:步长，实际得到 {text!r}")
    if high < low:
        low, high = high, low
    return low, high, step


def resolve_name(token: str, names: Sequence[str], kind: str) -> str:
    """按名称或 1 基列序号定位变量名"""
    token = str(token).strip()
    bare = token.lstrip("#")
    if bare.isdigit():
        index = int(bare)
        if 1 <= index <= len(names):
            return names[index - 1]
        raise KeyError(f"{kind}序号 {index} 超出范围（共 {len(names)} 个：{list(names)}）")
    if token in names:
        return token
    normalized = {str(name).strip().lower(): name for name in names}
    if token.lower() in normalized:
        return normalized[token.lower()]
    raise KeyError(f"未知的{kind} '{token}'；可用{kind}：{list(names)}")


def model_class(name: str) -> type:
    key = str(name).strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    spec = MODEL_ALIASES.get(key)
    if spec is None:
        by_class = {target.split(":")[1].lower(): target for target in MODEL_ALIASES.values()}
        spec = by_class.get(key)
    if spec is None:
        raise KeyError(f"未注册的模型 '{name}'；可选模型：{sorted(set(MODEL_ALIASES))}")
    module_name, class_name = spec.split(":")
    return getattr(importlib.import_module(module_name), class_name)


# ---------------------------------------------------------------- 变量与目标规格

@dataclass
class TargetSpec:
    """单个目标的期望（点目标或允许范围）"""
    name: str
    low: float
    high: float
    weight: float = 1.0
    scale: float = 1.0
    origin: str = "range"
    requested: str = ""
    point: Optional[float] = None

    def deviation(self, predicted: float) -> float:
        """范围内为 0，范围外取到最近边界的距离"""
        if predicted < self.low:
            return self.low - predicted
        if predicted > self.high:
            return predicted - self.high
        return 0.0

    def describe(self) -> str:
        if self.origin == "point":
            tolerance = abs(self.high - self.low) / 2.0
            return f"期望 {self.point:g}" + (f"±{tolerance:g}" if tolerance > EPS else "")
        return f"范围 [{self.low:g}, {self.high:g}]"


@dataclass
class FeaturePlan:
    """单个特征在搜索中的角色"""
    name: str
    index: int
    kind: str = "fixed"                 # fixed | continuous | grid | categorical
    value: Optional[float] = None
    low: Optional[float] = None
    high: Optional[float] = None
    step: Optional[float] = None
    choices: Optional[list[float]] = None
    source: str = "固定值"

    @property
    def tunable(self) -> bool:
        return self.kind != "fixed"

    def bounds_text(self) -> str:
        if self.kind == "fixed":
            return f"= {self.value:g}"
        if self.kind == "categorical":
            return "∈ {" + ", ".join(f"{c:g}" for c in self.choices or []) + "}"
        step = f", 步长 {self.step:g}" if self.step else ""
        return f"∈ [{self.low:g}, {self.high:g}]{step}"


@dataclass
class DataProfile:
    """由历史数据得到的取值画像，用于确定搜索区间与目标量纲"""
    feature_names: list[str]
    label_names: list[str]
    low: dict[str, float] = field(default_factory=dict)
    high: dict[str, float] = field(default_factory=dict)
    median: dict[str, float] = field(default_factory=dict)
    span: dict[str, float] = field(default_factory=dict)
    label_low: dict[str, float] = field(default_factory=dict)
    label_high: dict[str, float] = field(default_factory=dict)
    label_scale: dict[str, float] = field(default_factory=dict)
    rows: int = 0

    @classmethod
    def from_arrays(cls, feature_names: Sequence[str], label_names: Sequence[str],
                    features: np.ndarray, labels: np.ndarray) -> "DataProfile":
        profile = cls(list(feature_names), list(label_names), rows=int(np.shape(features)[0]))
        for i, name in enumerate(feature_names):
            column = np.asarray(features[:, i], dtype=float)
            finite = column[np.isfinite(column)]
            if finite.size == 0:
                continue
            low, high = float(np.min(finite)), float(np.max(finite))
            profile.low[name] = low
            profile.high[name] = high
            profile.median[name] = float(np.median(finite))
            profile.span[name] = high - low
        for i, name in enumerate(label_names):
            column = np.asarray(labels[:, i], dtype=float)
            finite = column[np.isfinite(column)]
            if finite.size == 0:
                continue
            low, high = float(np.min(finite)), float(np.max(finite))
            profile.label_low[name] = low
            profile.label_high[name] = high
            spread = high - low
            profile.label_scale[name] = spread if spread > EPS else max(abs(high), 1.0)
        return profile


# ---------------------------------------------------------------- 数据集读取

def read_dataset(path: str | Path, feature_names: Sequence[str], label_names: Sequence[str], cfg: dict):
    """按模型变量名顺序读取并整理 (features, labels)"""
    from utils.data_loader import DataPreprocess

    try:
        dataset = DataPreprocess(
            path, list(feature_names), list(label_names),
            empty_method=cfg.get("empty_method"),
            denoise_method=cfg.get("denoise_method"),
            normalization_method=cfg.get("normalization"),
        )
    except KeyError as error:
        import pandas as pd
        columns = list(pd.read_excel(path).columns) if str(path).lower().endswith((".xlsx", ".xls")) else list(pd.read_csv(path).columns)
        raise KeyError(f"数据文件 {path} 中缺少所需列，缺失列 {error}；文件实际列为：{columns}") from None
    features = np.asarray(dataset.processed_features_array, dtype=float)
    labels = np.asarray(dataset.processed_labels_array, dtype=float)
    if labels.ndim == 1:
        labels = labels.reshape(-1, 1)
    return features, labels


# ---------------------------------------------------------------- 参数推荐优化器

class ProcessParameterOptimizer:
    """给定过程模型与目标期望，反推过程控制变量的取值"""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.warnings: list[str] = []
        self.model = None
        self.model_name = ""
        self.feature_names: list[str] = []
        self.label_names: list[str] = []
        self.profile: Optional[DataProfile] = None
        self.plans: list[FeaturePlan] = []
        self.targets: list[TargetSpec] = []
        self.metrics: dict[str, dict] = {}
        self.model_source = ""
        self.model_feature_count = 0
        self.model_label_count = 0
        self.best: dict[str, Any] = {}
        self.trial_records: list[dict] = []
        self.observed_targets: dict[str, list[float]] = {}
        self.elapsed = 0.0
        self.n_trials_run = 0

    # ---------------- 准备：模型、数据画像、搜索空间
    def prepare(self) -> None:
        self._prepare_model()
        self._prepare_profile()
        self._prepare_targets()
        self._prepare_plans()

    def _model_kwargs(self) -> dict:
        kwargs = dict(self.cfg.get("model_kwargs") or {})
        for item in flatten_texts(self.cfg.get("model_kv")):
            name, body = split_assignment(item, "--model-kv")
            kwargs[name] = coerce_value(body)
        checkpoint = self.cfg.get("checkpoint_dir")
        if checkpoint:
            kwargs.setdefault("checkpoint", str(checkpoint))
        return kwargs

    def _prepare_model(self) -> None:
        cls = model_class(self.cfg.get("model") or "xgboost")
        kwargs = self._model_kwargs()
        accepted = inspect.signature(cls.__init__).parameters
        unsupported = [key for key in kwargs if key not in accepted]
        if unsupported:
            raise ValueError(f"模型 {cls.__name__} 不接受参数 {unsupported}；可用参数：{[p for p in accepted if p != 'self']}")
        self.model = cls(**kwargs)
        self.model_name = cls.__name__

        joblib_path = self.cfg.get("joblib")
        data_path = self.cfg.get("data")
        if joblib_path:
            path = Path(joblib_path)
            if not path.exists():
                raise FileNotFoundError(f"模型文件不存在：{path}")
            self.model.load_model(path)
            self.model_source = f"joblib:{path}"
            wanted_features = as_str_list(self.cfg.get("features")) or list(self.model.feature_names)
            wanted_labels = as_str_list(self.cfg.get("labels")) or list(self.model.label_names)
            if wanted_features and wanted_features != list(self.model.feature_names):
                self.warnings.append(f"--features 与模型记录的变量名不一致，仍以模型记录为准：{list(self.model.feature_names)}")
            self.feature_names = list(self.model.feature_names)
            self.label_names = list(self.model.label_names)
            if data_path:
                features, labels = read_dataset(data_path, self.feature_names, self.label_names, self.cfg)
                self.profile = DataProfile.from_arrays(self.feature_names, self.label_names, features, labels)
                self.metrics["history"] = self._evaluate(features, labels)
        else:
            if not data_path:
                raise ValueError("请提供 --joblib（已训练模型）或 --data（用于训练模型）")
            features_arg = as_str_list(self.cfg.get("features"))
            labels_arg = as_str_list(self.cfg.get("labels"))
            if not features_arg or not labels_arg:
                raise ValueError("从零训练模型时必须用 --features 与 --labels 指定变量名")
            features, labels = read_dataset(data_path, features_arg, labels_arg, self.cfg)
            self.profile = DataProfile.from_arrays(features_arg, labels_arg, features, labels)
            cls_name = self.model_name
            if not self.cfg.get("quiet"):
                print(f"[训练模型] {cls_name} features={len(features_arg)} labels={len(labels_arg)} samples={features.shape[0]}")
            self.model.train(
                features, labels,
                is_tune_hyparams=bool(self.cfg.get("tune_hyparams")),
                is_cv=bool(self.cfg.get("cv")),
                features=features_arg, labels=labels_arg,
            )
            self.model_source = f"trained:{cls_name}({Path(data_path).name})"
            self.feature_names = list(self.model.feature_names)
            self.label_names = list(self.model.label_names)
            self.metrics["train"] = self._evaluate(features, labels)
            eval_path = self.cfg.get("eval_data")
            if eval_path:
                xe, ye = read_dataset(eval_path, self.feature_names, self.label_names, self.cfg)
                self.metrics["eval"] = self._evaluate(xe, ye)
            if self.cfg.get("save_model"):
                self.model.save_model(Path(self.cfg["save_model"]), type="joblib")
            if self.cfg.get("export_onnx"):
                self.model.save_model(Path(self.cfg["export_onnx"]), type="onnx")

        info = self.model.model_info
        if not info.get("is_fitted"):
            raise RuntimeError("模型尚未训练（is_fitted=False）")
        task_type = str(info.get("task_type") or "")
        if task_type and "regression" not in task_type:
            self.warnings.append(f"模型任务类型为 {task_type}，控制变量推荐假定目标为连续量，请确认模型适用")
        if len(self.feature_names) != int(info.get("num_features", 0)):
            raise RuntimeError(f"模型特征数 {info.get('num_features')} 与变量名数量 {len(self.feature_names)} 不一致")
        self.model_feature_count = int(info.get("num_features"))
        self.model_label_count = int(info.get("num_labels", len(self.label_names)))

    def _evaluate(self, features: np.ndarray, labels: np.ndarray) -> dict:
        """模型精度仅作可信度参考，评估失败不影响推荐流程"""
        try:
            scores = self.model.evaluate(features, labels, target_distinction=True)
        except Exception as error:
            self.warnings.append(f"模型精度评估跳过：{type(error).__name__}: {error}")
            return {}
        flat: dict[str, Any] = {}
        for key, value in (scores or {}).items():
            values = list(value) if isinstance(value, (list, tuple)) else [value]
            if len(values) == len(self.label_names) and len(values) > 1:
                for name, item in zip(self.label_names, values):
                    flat[f"{key}@{name}"] = _round(item)
            else:
                flat[key] = _round(values[0] if len(values) == 1 else values)
        return flat

    def _prepare_profile(self) -> None:
        if self.profile is None and not any([self.cfg.get("range"), self.cfg.get("choices"), self.cfg.get("fix")]):
            self.warnings.append("未提供历史数据，未显式 --range/--choices/--fix 的特征将无法参与推荐")

    def _prepare_targets(self) -> None:
        raw = as_list_of_assignments(self.cfg.get("target"))
        if not raw:
            raise ValueError("至少需要一个 --target，形如 --target \"正面蚀刻速率=50\" 或 --target \"正面蚀刻速率=49:51\"")
        tolerance = abs(to_float(self.cfg.get("tolerance", 0.0), "--tolerance"))
        for item in raw:
            name, body = split_assignment(item, "--target")
            name = resolve_name(name, self.label_names, "目标(variable)")
            body, weight = split_weight(body)
            if ":" in body:
                low, high, _ = parse_interval(body, f"--target {name}")
                origin = "range"
                if high < low:
                    low, high = high, low
            else:
                point = to_float(body, f"--target {name}")
                low, high = point - tolerance, point + tolerance
                origin = "point"
            band_point = point if origin == "point" else None
            if weight <= 0:
                raise ValueError(f"--target {name}: 权重必须大于 0，实际为 {weight}")
            scale = 1.0
            if self.profile is not None:
                scale = self.profile.label_scale.get(name) or 1.0
                hist_low, hist_high = self.profile.label_low.get(name), self.profile.label_high.get(name)
                if hist_low is not None and (high < hist_low or low > hist_high):
                    self.warnings.append(f"目标 '{name}' 的期望区间 [{low:g}, {high:g}] 完全在历史数据范围 [{hist_low:g}, {hist_high:g}] 之外，属外推，结果需谨慎复核")
            self.targets.append(TargetSpec(name=name, low=low, high=high, weight=weight, scale=scale,
                                           origin=origin, requested=item, point=band_point))
        controlled = {spec.name for spec in self.targets}
        uncontrolled = [name for name in self.label_names if name not in controlled]
        if uncontrolled:
            self.warnings.append(f"以下目标未指定期望，仅输出预测值不做约束：{uncontrolled}")

    def _prepare_plans(self) -> None:
        ranges = dict(_parse_assignments(as_list_of_assignments(self.cfg.get("range")), "grid/区间", self.feature_names))
        choices = {}
        for item in as_list_of_assignments(self.cfg.get("choices")):
            name, body = split_assignment(item, "--choices")
            resolved = resolve_name(name, self.feature_names, "特征")
            values = [to_float(v, f"--choices {resolved}") for v in as_str_list(body)]
            if len(set(values)) < 2:
                raise ValueError(f"--choices {resolved}: 至少需要 2 个互不相同的候选值")
            choices[resolved] = sorted(values)
        fixes = {}
        for item in as_list_of_assignments(self.cfg.get("fix")):
            name, body = split_assignment(item, "--fix")
            resolved = resolve_name(name, self.feature_names, "特征")
            fixes[resolved] = to_float(body, f"--fix {resolved}")
        tune_names = [resolve_name(token, self.feature_names, "特征") for token in as_str_list(self.cfg.get("tune"))]
        conflicts = sorted((set(tune_names) & set(fixes)) | (set(ranges) & set(fixes)) | (set(choices) & set(fixes)))
        if conflicts:
            raise ValueError(f"以下特征同时被指定为推荐对象与 --fix 固定值，存在冲突：{conflicts}")
        implied = sorted((set(ranges) | set(choices)) - set(tune_names) - set(fixes))
        if implied and tune_names:
            self.warnings.append(f"以下特征指定了 --range/--choices 但未列入 --tune，已视为参与推荐：{implied}")
            tune_names = tune_names + implied
        if not tune_names and not fixes:
            tune_names = list(self.feature_names)
            self.warnings.append("未指定 --tune，默认对所有特征做推荐")
        elif not tune_names:
            tune_names = [name for name in self.feature_names if name not in fixes]
            self.warnings.append(f"未指定 --tune，默认对未固定的特征做推荐：{tune_names}")
        extend = abs(to_float(self.cfg.get("extend", 0.0), "--extend"))
        for index, name in enumerate(self.feature_names):
            if name in choices:
                self.plans.append(FeaturePlan(name=name, index=index, kind="categorical", choices=choices[name], source="--choices"))
                continue
            if name in fixes:
                self.plans.append(FeaturePlan(name=name, index=index, kind="fixed", value=fixes[name], source="--fix"))
                continue
            if name in ranges:
                low, high, step = ranges[name]
                kind = "grid" if step else "continuous"
                self._check_extrapolation(name, low, high)
                self.plans.append(FeaturePlan(name=name, index=index, kind=kind, low=low, high=high, step=step, source="--range"))
                continue
            if name not in tune_names:
                value, source = self._fixed_default(name)
                self.plans.append(FeaturePlan(name=name, index=index, kind="fixed", value=value, source=source))
                continue
            bounds = self._data_bounds(name, extend)
            if bounds is None:
                raise ValueError(f"特征 '{name}' 需要推荐但缺少取值范围：请提供 --data 以获得历史范围，或用 --range \"{name}=下限:上限\" 显式指定")
            low, high, step = bounds
            if high - low <= EPS:
                self.warnings.append(f"特征 '{name}' 可用区间为 0（[{low:g}, {high:g}]），已按固定值处理")
                self.plans.append(FeaturePlan(name=name, index=index, kind="fixed", value=low, source="区间为0"))
                continue
            self.plans.append(FeaturePlan(name=name, index=index, kind="grid" if step else "continuous",
                                          low=low, high=high, step=step, source="历史数据范围" if extend == 0 else f"历史范围外扩{extend:g}"))

    def _fixed_default(self, name: str) -> tuple[float, str]:
        if self.profile is not None and name in self.profile.median:
            median = self.profile.median[name]
            self.warnings.append(f"特征 '{name}' 未参与推荐也未指定固定值，已取历史中位数 {median:g}")
            return median, "历史中位数(未指定)"
        raise ValueError(f"特征 '{name}' 未参与推荐且无固定值，且缺少历史数据用于推断：请用 --fix \"{name}=值\" 指定，或提供 --data")

    def _data_bounds(self, name: str, extend: float) -> Optional[tuple[float, float, None]]:
        if self.profile is None or name not in self.profile.low:
            return None
        low, high = self.profile.low[name], self.profile.high[name]
        if extend > 0:
            margin = (high - low) * extend
            low, high = low - margin, high + margin
        return low, high, None

    def _check_extrapolation(self, name: str, low: float, high: float) -> None:
        if self.profile is None or name not in self.profile.low:
            return
        hist_low, hist_high = self.profile.low[name], self.profile.high[name]
        if low < hist_low - EPS or high > hist_high + EPS:
            self.warnings.append(f"特征 '{name}' 的搜索区间 [{low:g}, {high:g}] 超出历史范围 [{hist_low:g}, {hist_high:g}]，模型在该区间为外推")

    # ---------------- 求解
    def solve(self) -> None:
        tunable = [plan for plan in self.plans if plan.tunable]
        rng = np.random.default_rng(self.cfg.get("seed"))
        started = time.time()
        records: list[dict] = []

        def objective(trial) -> float:
            values = {}
            for plan in tunable:
                values[plan.name] = self._suggest(trial, plan, rng)
            record = self._assess(values)
            score = record["objective"]
            records.append(record)
            return score

        if tunable:
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=self.cfg.get("seed")))
            study.optimize(objective, n_trials=int(self.cfg.get("n_trials") or 0), show_progress_bar=False)
        else:
            self.warnings.append("没有需要推荐的特征，仅评估当前固定组合")
            records.append(self._assess({}))

        if not records:
            raise RuntimeError("搜索未产生有效结果，请检查 --n-trials 与取值范围设置")
        records.sort(key=lambda item: item["objective"])
        self.trial_records = records
        self.n_trials_run = len(records)
        self.elapsed = time.time() - started
        self.best = records[0]

    def _suggest(self, trial, plan: FeaturePlan, rng) -> float:
        if plan.kind == "categorical":
            return float(trial.suggest_categorical(plan.name, plan.choices))
        if plan.kind == "grid":
            steps = max(1, int(round((plan.high - plan.low) / plan.step)))
            pick = trial.suggest_int(f"{plan.name}__grid", 0, steps)
            return float(min(plan.low + pick * plan.step, plan.high))
        return float(trial.suggest_float(plan.name, plan.low, plan.high))

    def _row(self, values: dict[str, float]) -> np.ndarray:
        row = np.zeros((1, self.model_feature_count), dtype=np.float32)
        for plan in self.plans:
            row[0, plan.index] = values.get(plan.name, plan.value)
        return row

    def _predict(self, row: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(row), dtype=float).reshape(-1)

    def _target_report(self, values: dict[str, float]) -> tuple[list[dict], float]:
        """按给定取值组合预测目标并换算加权偏差（各目标按其历史跨度归一化）"""
        row = self._row(values)
        predicted = self._predict(row)
        items, total = [], 0.0
        for spec in self.targets:
            index = self.label_names.index(spec.name)
            point = float(predicted[index]) if index < predicted.size else float("nan")
            if not math.isfinite(point):
                self.warnings.append(f"目标 '{spec.name}' 的预测值无效，请检查模型与变量顺序")
                deviation = float("inf")
            else:
                deviation = spec.deviation(point)
            total += spec.weight * deviation / spec.scale
            items.append({"name": spec.name, "requested": spec.describe(), "origin": spec.origin,
                          "predicted": _round(point), "deviation": _round(deviation),
                          "relative_deviation": _round(deviation / spec.scale), "inside": bool(deviation <= EPS),
                          "weight": _round(spec.weight)})
            if math.isfinite(point):
                span = self.observed_targets.setdefault(spec.name, [point, point])
                span[0], span[1] = min(span[0], point), max(span[1], point)
        return items, float(total)

    def _assess(self, values: dict[str, float]) -> dict:
        items, total = self._target_report(values)
        objective = total
        if self.cfg.get("central_weight") and any(plan.tunable and plan.kind != "categorical" for plan in self.plans):
            objective += float(self.cfg["central_weight"]) * self._centrality(values)
        if self.cfg.get("robust_weight"):
            objective += float(self.cfg["robust_weight"]) * self._robustness(values, total)
        return {"values": dict(values), "objective": float(objective), "target_deviation": float(total), "targets": items}

    def _centrality(self, values: dict[str, float]) -> float:
        if self.profile is None:
            return 0.0
        terms = []
        for plan in self.plans:
            if not plan.tunable or plan.kind == "categorical":
                continue
            median = self.profile.median.get(plan.name)
            half = (plan.high - plan.low) / 2.0
            if median is None or half <= EPS:
                continue
            terms.append(abs(values[plan.name] - median) / half)
        return float(np.mean(terms)) if terms else 0.0

    def _robustness(self, values: dict[str, float], base_deviation: float) -> float:
        """对推荐值施加小幅扰动，惩罚目标对波动的敏感度（执行机构存在精度限制）"""
        samples = int(self.cfg.get("robust_samples") or 0)
        ratio = float(self.cfg.get("robust_perturb") or 0.0)
        if samples <= 0 or ratio <= 0:
            return 0.0
        rng = np.random.default_rng(self.cfg.get("seed"))
        extra = []
        for _ in range(samples):
            noisy = dict(values)
            for plan in self.plans:
                if not plan.tunable or plan.kind == "categorical":
                    continue
                width = (plan.high - plan.low) * ratio
                if width <= EPS:
                    continue
                noisy[plan.name] = float(np.clip(values[plan.name] + rng.normal(0.0, width), plan.low, plan.high))
            if noisy == values:
                continue
            extra.append(self._target_report(noisy)[1])
        if not extra:
            return 0.0
        return max(0.0, float(np.mean(extra)) - base_deviation)

    # ---------------- 输出
    def report(self) -> dict:
        best = getattr(self, "best", None) or {}
        feasible = bool(best) and all(item["inside"] for item in best.get("targets", []))
        top_k = max(1, int(self.cfg.get("top_k") or 1))
        alternatives = []
        seen: set[tuple] = set()
        for rank, record in enumerate(self.trial_records, start=1):
            key = tuple(sorted((name, round(value, 6)) for name, value in record["values"].items()))
            if key in seen:
                continue
            seen.add(key)
            alternatives.append({"rank": len(alternatives) + 1, "objective": _round(record["objective"]),
                                 "features": {name: _round(value) for name, value in record["values"].items()},
                                 "targets": {item["name"]: item["predicted"] for item in record["targets"]}})
            if len(alternatives) >= top_k:
                break
        info = self.model.model_info if self.model is not None else {}
        return {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "model": {"name": self.model_name, "source": getattr(self, "model_source", ""),
                       "task_type": info.get("task_type") or "未记录", "n_features": info.get("num_features"),
                      "n_labels": info.get("num_labels"), "features": self.feature_names, "labels": self.label_names},
            "feasible": feasible,
            "objective": _round(best.get("objective")),
            "recommended_features": {plan.name: _round(best["values"][plan.name]) for plan in self.plans if plan.tunable and plan.name in best.get("values", {})},
            "tuned_features": [{"name": plan.name, "position": plan.index + 1, "kind": plan.kind, "source": plan.source,
                                "range": plan.bounds_text(), "recommended": _round(best["values"].get(plan.name)) if best else None}
                               for plan in self.plans if plan.tunable],
            "fixed_features": [{"name": plan.name, "position": plan.index + 1, "value": _round(plan.value), "source": plan.source}
                               for plan in self.plans if not plan.tunable],
            "targets": [dict(item, reachable_range=[_round(v) for v in self.observed_targets.get(item["name"], [])],
                             desired=next((spec.requested for spec in self.targets if spec.name == item["name"]), None))
                        for item in best.get("targets", [])],
            "alternatives": alternatives,
            "model_metrics": self.metrics,
            "search": {"n_trials": self.n_trials_run, "requested_trials": int(self.cfg.get("n_trials") or 0),
                       "seed": self.cfg.get("seed"), "elapsed_seconds": _round(self.elapsed),
                       "tolerance": self.cfg.get("tolerance"), "extend": self.cfg.get("extend"),
                       "central_weight": self.cfg.get("central_weight"), "robust_weight": self.cfg.get("robust_weight"),
                       "data_profile_rows": self.profile.rows if self.profile else None},
            "warnings": self.warnings,
        }


def _round(value: Any, digits: int = 6) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return round(number, digits)
    if isinstance(value, dict):
        return {k: _round(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round(v, digits) for v in value]
    return value


def _parse_assignments(items: Sequence[str], kind: str, names: Sequence[str]) -> list[tuple[str, Any]]:
    parsed = []
    for item in items:
        name, body = split_assignment(item, f"--{kind}")
        resolved = resolve_name(name, names, "特征")
        low, high, step = parse_interval(body, f"--{kind} {resolved}")
        parsed.append((resolved, (low, high, step)))
    return parsed


def as_list_of_assignments(value: Any) -> list[str]:
    """兼容 CLI 的字符串列表（含 append+nargs 嵌套）与配置文件中的 {名称: 取值} 字典"""
    pairs: list[str] = []
    if isinstance(value, dict):
        pairs.extend(f"{key}={item}" for key, item in value.items())
    else:
        for element in flatten_texts(value):
            pairs.extend(element.split(";"))
    return [item.strip() for item in pairs if item.strip()]


# ---------------------------------------------------------------- 结果展示

def display_width(text: Any) -> int:
    return sum(2 if unicodedata.east_asian_width(char) in ("W", "F") else 1 for char in str(text))


def pad(text: Any, width: int, align: str = "left") -> str:
    gap = max(0, width - display_width(text))
    if align == "right":
        return " " * gap + str(text)
    return str(text) + " " * gap


def print_report(report: dict, stream=sys.stdout) -> None:
    write = lambda *args: print(*args, file=stream)
    model = report.get("model", {})
    search = report.get("search", {})
    write("=" * 78)
    write(f"过程控制变量参数推荐  模型={model.get('name')}  任务={model.get('task_type')}  "
          f"试验={search.get('n_trials')} 次  耗时={_fmt(search.get('elapsed_seconds'))}s")
    write(f"模型来源: {model.get('source')}")
    metrics = report.get("model_metrics") or {}
    for scope, title in (("train", "训练集内"), ("history", "历史数据"), ("eval", "独立评估集")):
        scores = metrics.get(scope) or {}
        if scores:
            brief = ", ".join(f"{name}={_fmt(value)}" for name, value in list(scores.items())[:4])
            write(f"模型精度({title}): {brief}")
    write("-" * 78)
    write("目标达成情况:")
    header = ("  " + pad("变量", 16) + "  " + pad("期望", 20, "right") + "  " + pad("预测", 10, "right")
              + "  " + pad("偏差", 10, "right") + "  判定")
    write(header)
    for item in report.get("targets", []):
        verdict = "✓ 达标" if item.get("inside") else "✗ 未达标"
        reachable = item.get("reachable_range") or []
        if len(reachable) == 2 and not item.get("inside"):
            verdict += f" (搜索内可达 {_fmt(reachable[0])}~{_fmt(reachable[1])})"
        write("  " + pad(item.get("name"), 16) + "  " + pad(item.get("requested"), 20, "right")
              + "  " + pad(_fmt(item.get("predicted")), 10, "right") + "  " + pad(_fmt(item.get("deviation")), 10, "right")
              + "  " + verdict)
    write("-" * 78)
    tuned = report.get("tuned_features", [])
    write(f"需推荐的 features（{len(tuned)} 个）:")
    for plan in tuned:
        write("  " + pad(plan.get("name"), 16) + "  " + pad(_fmt(plan.get("recommended")), 12, "right") + "  "
              + pad(plan.get("range"), 28) + f"来源: {plan.get('source')}")
    fixed = report.get("fixed_features", [])
    if fixed:
        write(f"固定不变的 features（{len(fixed)} 个）: "
              + ", ".join(f"{plan['name']}={_fmt(plan['value'])}[{plan['source']}]" for plan in fixed))
    alternatives = report.get("alternatives", [])
    if len(alternatives) > 1:
        write("-" * 78)
        names = list(alternatives[0]["features"].keys())
        write("备选方案:")
        write("  " + pad("排名", 5) + "  " + pad("目标函数", 10, "right")
              + "".join("  " + pad(name, 12, "right") for name in names))
        for item in alternatives:
            row = "  " + pad(item["rank"], 5) + "  " + pad(_fmt(item["objective"]), 10, "right")
            row += "".join("  " + pad(_fmt(item["features"].get(name)), 12, "right") for name in names)
            write(row)
    warnings = report.get("warnings") or []
    if warnings:
        write("-" * 78)
        write("提示/警告:")
        for text in warnings:
            write(f"  - {text}")
    write("-" * 78)
    write(f"结论: {'目标可在给定取值空间内达成' if report.get('feasible') else '目标未能完全达成，请调整期望值、容差或取值范围'}"
          f"（加权偏差={_fmt(report.get('objective'))}）")
    write("=" * 78)


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return "-"
        if number == int(number) and abs(number) < 1e15:
            return str(int(number))
        return f"{number:.4g}"
    return str(value)


# ---------------------------------------------------------------- 命令行接口

KEY_SYNONYMS = {
    "targets": "target", "tunes": "tune", "fixes": "fix", "fixed": "fix", "ranges": "range",
    "bounds": "range", "choices_vars": "choices", "model_type": "model", "model_name": "model",
    "model_path": "joblib", "joblib_path": "joblib", "checkpoint": "checkpoint_dir",
    "output": "out", "out_file": "out", "report": "out", "ntrials": "n_trials", "trials": "n_trials",
    "normalization_method": "normalization", "robustness": "robust_weight", "topk": "top_k",
}


def normalize_key(key: str) -> str:
    name = str(key).strip().lower().replace("-", "_")
    return KEY_SYNONYMS.get(name, name)


def normalize_config(mapping: dict) -> dict:
    return {normalize_key(key): value for key, value in mapping.items()}


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在：{path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"配置文件 {path} 的顶层结构应为字典")
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="process_parameter_optimization.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="过程控制变量（features）参数推荐：给定目标期望/范围，反推控制变量取值",
        epilog="示例：python process_parameter_optimization.py --demo",
    )
    suppressed = argparse.SUPPRESS
    group = parser.add_argument_group("模型与数据")
    group.add_argument("--model", default=suppressed, help="模型名称或类名，如 xgboost/lightgbm/catboost/svm/gpr/linear，--list-models 查看全部")
    group.add_argument("--joblib", default=suppressed, help="已保存的 joblib 模型文件；提供后不再训练")
    group.add_argument("--data", default=suppressed, help="历史数据文件（xlsx/csv），用于训练模型或确定取值范围")
    group.add_argument("--eval-data", default=suppressed, help="独立评估数据文件，用于报告模型精度")
    group.add_argument("--features", nargs="+", default=suppressed, help="特征变量名，逗号或空格分隔")
    group.add_argument("--labels", nargs="+", default=suppressed, help="目标变量名，逗号或空格分隔")
    group.add_argument("--checkpoint-dir", default=suppressed, help="模型 checkpoint 目录")
    group.add_argument("--save-model", default=suppressed, help="训练后另存 joblib 模型的路径")
    group.add_argument("--export-onnx", default=suppressed, help="导出 onnx 模型目录（沿用变量名命名）")
    group.add_argument("--empty-method", default=suppressed, help="数据预处理空值方式")
    group.add_argument("--denoise-method", default=suppressed, help="数据预处理去噪方式")
    group.add_argument("--normalization", default=suppressed, help="数据预处理归一化方式（std/min-max/l1/l2）")
    group.add_argument("--cv", action="store_true", default=suppressed, help="训练时启用交叉验证选折")
    group.add_argument("--tune-hyparams", action="store_true", default=suppressed, help="训练时启用 optuna 超参搜索（较慢）")
    group.add_argument("--model-kwargs", default=suppressed, help='模型构造参数 JSON，如 {"n_estimators":200}')
    group.add_argument("--model-kv", action="append", nargs="+", default=suppressed, help="模型构造参数 k=v，可跟多个或重复")

    group = parser.add_argument_group("需求定义")
    group.add_argument("--target", action="append", nargs="+", default=suppressed, help='目标：名称=期望值 或 名称=下限:上限，可加 @权重，可跟多个或重复')
    group.add_argument("--tune", nargs="+", default=suppressed, help="需要推荐的控制变量，逗号或空格分隔；缺省为所有未固定的变量")
    group.add_argument("--fix", action="append", nargs="+", default=suppressed, help="固定变量：名称=值，可跟多个或重复")
    group.add_argument("--range", action="append", nargs="+", default=suppressed, help="覆盖搜索区间：名称=下限:上限[:步长]，可跟多个或重复")
    group.add_argument("--choices", action="append", nargs="+", default=suppressed, help="离散候选值：名称=1,2,4，可跟多个或重复")
    group.add_argument("--tolerance", type=float, default=suppressed, help="点目标的容差（默认 0）")
    group.add_argument("--extend", type=float, default=suppressed, help="历史数据范围外扩比例（默认 0，表示不外推）")

    group = parser.add_argument_group("搜索与输出")
    group.add_argument("--n-trials", type=int, default=suppressed, help="optuna 采样次数（默认 400）")
    group.add_argument("--seed", type=int, default=suppressed, help="随机种子")
    group.add_argument("--central-weight", type=float, default=suppressed, help="偏好历史中位值的权重（默认 0）")
    group.add_argument("--robust-weight", type=float, default=suppressed, help="抗扰动惩罚权重（默认 0）")
    group.add_argument("--robust-perturb", type=float, default=suppressed, help="抗扰动评估的相对扰动幅度（默认 0.01）")
    group.add_argument("--robust-samples", type=int, default=suppressed, help="抗扰动采样个数（默认 2）")
    group.add_argument("--top-k", type=int, default=suppressed, help="输出的备选方案个数（默认 5）")
    group.add_argument("--out", default=suppressed, help="推荐结果 JSON 输出路径")
    group.add_argument("--config", default=suppressed, help="JSON/YAML 配置文件")
    group.add_argument("--quiet", action="store_true", default=suppressed, help="只写文件不打印报告")
    group.add_argument("--show-space", action="store_true", default=suppressed, help="仅展示解析出的搜索空间后退出")
    group.add_argument("--list-models", action="store_true", default=suppressed, help="列出可用模型后退出")
    group.add_argument("--demo", action="store_true", default=suppressed, help="使用内置示例配置（药水分析数据）")
    return parser


DEMO_CONFIG: dict[str, Any] = {
    "model": "xgboost",
    "data": "data/药水分析train.xlsx",
    "features": ["Fe3+", "Fe2+", "Cu2+", "HCL 滴定", "酸度 实时", "比重", "ORP", "线速", "蚀刻时间", "温度"],
    "labels": ["正面蚀刻速率", "背面蚀刻速率"],
    "target": ["正面蚀刻速率=50@1", "背面蚀刻速率=20.5:21@0.6"],
    "tune": ["Fe3+", "ORP", "线速"],
    "fix": ["温度=44.2", "蚀刻时间=2.3", "HCL 滴定=6.4"],
    "model_kwargs": {"n_estimators": 200, "learning_rate": 0.08, "max_depth": 4, "early_stopping_rounds": None},
    "n_trials": 240,
    "tolerance": 0.15,
    "top_k": 3,
}


def run(cfg: dict) -> dict:
    """按配置完成模型准备、搜索与报告构建（可被其他脚本直接调用）"""
    optimizer = ProcessParameterOptimizer(dict(cfg))
    optimizer.prepare()
    if cfg.get("show_space"):
        report = {"model": {"name": optimizer.model_name, "source": getattr(optimizer, "model_source", "")},
                  "targets": [{"name": spec.name, "requested": spec.requested, "expected": spec.describe(),
                               "weight": _round(spec.weight), "scale": _round(spec.scale)} for spec in optimizer.targets],
                  "tuned_features": [{"name": plan.name, "position": plan.index + 1, "kind": plan.kind,
                                      "range": plan.bounds_text(), "source": plan.source} for plan in optimizer.plans if plan.tunable],
                  "fixed_features": [{"name": plan.name, "position": plan.index + 1, "value": _round(plan.value),
                                      "source": plan.source} for plan in optimizer.plans if not plan.tunable],
                  "warnings": optimizer.warnings}
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return report
    optimizer.solve()
    return optimizer.report()


def main(argv: Optional[Sequence[str]] = None) -> int:
    cli = vars(build_parser().parse_args(argv))
    if cli.get("list_models"):
        print("可用模型（--model 取值，括号内为实际类）：")
        for alias in sorted(set(MODEL_ALIASES)):
            print(f"  {pad(alias, 20)} {MODEL_ALIASES[alias].split(':')[1]}")
        return 0
    cfg = dict(DEFAULTS)
    if cli.get("demo"):
        cfg.update(DEMO_CONFIG)
    if cli.get("config"):
        cfg.update(normalize_config(load_config(cli["config"])))
    cfg.update(normalize_config(cli))
    report = run(cfg)
    if not cfg.get("quiet"):
        print_report(report)
    if cfg.get("out"):
        out_path = Path(cfg["out"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if not cfg.get("quiet"):
            print(f"结果已写入: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
