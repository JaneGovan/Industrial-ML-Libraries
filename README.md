# Industrial-ML-Libraries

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
