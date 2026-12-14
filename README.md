# Industrial-ML-Libraries

## 训练数据统计量与越界风险警告

`models/` 下所有模型在 `train(x_train, y_train, features=..., labels=...)` 时记录每个特征、每个目标的
`min / max / mean / std / median / mode`（众数，并列时取数值较小者，另附出现次数 `mode_count`），
并随 `save_model()` 一起落盘：

* joblib 模型文件的 `data_stats` 字段
* ONNX 导出目录 `model_config.json` 的 `data_stats` 字段

推理时 `predict(x_test)` 会比对训练区间，**超出范畴只告警、不中断推理**（仍返回预测值）：

```python
import warnings
from models import XGBoostREG

model = XGBoostREG()
model.train(x_train, y_train, features=["Fe3+", "ORP"], labels=["正面蚀刻速率"])
model.save_model("checkpoints/xgb.joblib")          # data_stats 一并写入

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    y_pred = model.predict(x_new)                    # 越界时发 OutOfRangeWarning
print([str(w.message) for w in caught])              # 越界变量与训练区间
print(model.range_warnings)                          # 逐列明细：越界样本数、极端值
print(model.data_stats["features"][0])               # {'name','min','max','mean','std','median','mode','mode_count',...}
```

要点：

* 警告类型为 `models.model_base.OutOfRangeWarning`（继承 `UserWarning`），可用 `warnings.filterwarnings` 屏蔽。
* 告警文案只列越界变量与区间（内容稳定，`warnings` 模块会自动去重，批量推理不刷屏）；逐列的越界样本数与极端值记录在 `model.range_warnings`，每次 `predict()` 覆盖为最近一次结果。
* `min / max` 向区间**外**取整并带浮点容差，训练数据自身的取值不会被误判为越界。
* 续训策略由类属性 `supports_continue_train` 决定：
  * `False`（16 个模型）：框架二次 `fit()` 等价于用新数据整体重训（实测除 CatBoost 外皆如此），
    因此**直接采用新训练数据的统计**，`data_stats` 与模型真实认知保持一致。
  * `True`（`CatBoostREG` / `CatBoostCLS`，续训走 `init_model` 真增量）：在原有统计上合并——
    `min / max` 取并集（新数据越界即扩展），`mean / std` 按样本数精确合并，
    `median / mode` 为按样本数加权的近似值，`mode_count` 是下界估计。
    若本批数据已覆盖历史区间（视为全量重训），则改用本批统计，避免重复累加。
* 读取不含 `data_stats` 的旧模型文件不会报错，只是跳过越界检查。

## 过程控制变量推荐 `process_parameter_optimization.py`

在已有多标签回归模型（`models/`）之上做反向求解：给定 **目标变量的期望值或范围**，搜索出 **需要推荐的过程控制变量（features）取值**；未被选中的控制变量按指定值（或历史中位数）固定。

### 基本用法

```bash
# 内置示例数据一键体验
python process_parameter_optimization.py --demo

# 指定模型、目标与待推荐变量
python process_parameter_optimization.py \
    --model xgboost \
    --data data/药水分析train.xlsx \
    --features "Fe3+,Fe2+,Cu2+,HCL 滴定,酸度 实时,比重,ORP,线速,蚀刻时间,温度" \
    --labels "正面蚀刻速率,背面蚀刻速率" \
    --target "正面蚀刻速率=50@1" "背面蚀刻速率=20.5:21@0.6" \
    --tune "Fe3+,ORP,线速" --fix "温度=44.2" "蚀刻时间=2.3" \
    --range "线速=5.4:5.8:0.05" \
    --n-trials 400 --top-k 5 --out reports/recommend.json
```

> PowerShell 下把每行末尾的反斜杠换成反引号 `` ` ``，或整条命令写成一行。

未提供 `--joblib` 时用 `--data` 现场训练（自动把 `--features/--labels` 传入 `train()`）；提供 `--joblib` 则直接复用已保存模型。`--save-model` / `--export-onnx` 可顺带导出模型，ONNX 按目标变量名命名。

### 主要参数

| 参数 | 说明 |
| --- | --- |
| `--model` | 模型名或类名，`xgboost/lightgbm/catboost/randomforest/svm/gp/linear/ridge/bayesianridge/elasticnet`，`--list-models` 查看全部 |
| `--joblib` / `--data` / `--eval-data` | 复用已训练模型 / 历史数据 / 独立评估集 |
| `--features` / `--labels` | 变量名，逗号或空格分隔；顺序即模型输入顺序 |
| `--target` | `名称=期望值` 或 `名称=下限:上限`，尾缀 `@权重`；可跟多个值，也可重复传 |
| `--tune` | 需要推荐取值的变量，逗号或空格分隔；缺省为所有未固定的变量 |
| `--fix` / `--range` / `--choices` | 固定值 / 覆盖搜索区间 `下限:上限[:步长]` / 离散候选值，均可跟多个值 |
| `--model-kwargs` / `--model-kv` | 模型构造参数：JSON 字典，或 `k=v` 形式（值支持 JSON 与 `true`/`false`/`none`） |
| `--cv` / `--tune-hyparams` | 训练时交叉验证选折 / optuna 超参搜索（较慢） |
| `--save-model` / `--export-onnx` | 训练后另存 joblib / 导出 onnx（按目标变量名命名） |
| `--tolerance` | 点目标容差，形成 `[期望-容差, 期望+容差]` 达标带 |
| `--extend` | 允许在历史数据范围外外推的比例，默认 `0`（不外推） |
| `--central-weight` / `--robust-weight` | 偏向历史中位数 / 抗扰动惩罚的权重 |
| `--n-trials` / `--seed` / `--top-k` | 采样次数 / 随机种子 / 备选方案个数 |
| `--out` / `--quiet` / `--show-space` / `--demo` | 结果 JSON 路径 / 静默 / 仅查看解析出的搜索空间 / 示例配置 |

变量名也可用 1 基序号引用，如 `--target "1=49.5"`。

### 配置文件与编程调用

`--config` 支持 JSON/YAML，键名与命令行一致（`-` 与 `_` 等价）；优先级为 内置默认 → `--demo` → 配置文件 → 命令行。

```python
from process_parameter_optimization import run

report = run({
    "model": "gpr",
    "data": "data/药水分析train.xlsx",
    "features": ["Fe3+", "ORP", "线速", "温度"],
    "labels": ["正面蚀刻速率"],
    "target": ["正面蚀刻速率=49.5:50"],
    "tune": ["Fe3+", "ORP"],
    "fix": ["温度=44.2"],
})
print(report["recommended_features"], report["feasible"], report["warnings"])
```

### 输出内容

终端报告含目标达成表、推荐变量取值与搜索区间、固定变量、Top-K 备选方案、提示/警告与结论；`--out` 写出的 JSON 额外包含 `model_metrics`、`targets[].reachable_range`（搜索过程中实际可达区间，用于判断目标是否外溢）、`search` 元信息与全部 `warnings`。
