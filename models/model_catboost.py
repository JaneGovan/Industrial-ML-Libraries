import sys
sys.path.append(".")
from datetime import datetime, timedelta
import joblib
import json
from typing import Optional, Literal
from pathlib import Path
from models.model_base import ModelABC, dump_joblib, onnx_model_stems, export_dir
from utils.data_loader import fold_out_cross_validation
from sklearn.metrics import (
    mean_absolute_error, 
    mean_squared_error, 
    r2_score, 
    mean_absolute_percentage_error, 
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from catboost import CatBoostRegressor, Pool, CatBoostClassifier
import optuna
from optuna import create_study
from onnxmltools import convert_catboost
from onnxmltools.convert.common.data_types import FloatTensorType
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np



class CatBoostREG(ModelABC):

    # 续训基于 init_model 增量学习，新数据并入历史统计量
    supports_continue_train: bool = True
    def __init__(
        self,
        checkpoint: str | Path = Path("checkpoints/regression/CatBoost"),
        iterations: int=1000,
        depth: int=6,
        learning_rate: float=5e-2,
        l2_leaf_reg: float=3.0,
        random_seed: int=42,
        loss_function: Literal[
            'RMSE',
            'MAE',
            'MAPE',
            'R2', 
            'Poisson',
            'Tweedie', 
            'Quantile:alpha=value'
            'LogLinQuantile:alpha=value'
            'Lq:q=value'
            'SurvivalAft:dist=value;scale=value'
        ]='RMSE',
        eval_metric="RMSE",
        verbose: int=0,
        early_stopping_rounds: int=50,
        use_best_model: bool=True,
        subsample: float=0.8,
        bootstrap_type: Literal["Poisson", "Bernoulli", "Bayesian", "MVS"]="Bernoulli",
        task_type: str="CPU",
        one_hot_max_size: int=2,
        ctr_leaf_count_limit: int=5,
        max_ctr_complexity: int=3,
        model_size_reg: float=1.0,
        border_count: int=32,
        od_pval: float=0.1,
        random_strength: int=5,
        colsample_bylevel: float=1.0,
        grow_policy: Literal["SymmetricTree", "Depthwise", "Lossguide"]="SymmetricTree",
        min_data_in_leaf: int=50,
        allow_writing_files: bool=False,
        n_trials: int=200
    ):
        """
        初始化参数
        iterations: 基学习器（树）的最大数量，建议设大，配合 early_stopping_rounds 使用
        depth: 每棵树的最大深度，控制模型复杂度，值越大越容易过拟合
        learning_rate: 学习率，值越小通常需要更多树，泛化能力通常更好
        l2_leaf_reg: L2 正则化系数，值越大越保守，抑制过拟合
        random_seed: 随机种子，保证实验可复现
        loss_function: 训练过程中需要最小化的损失函数（RMSE/MAE/Quantile 等）
        eval_metric: 使用早停机制时验证集上评估的性能指标
        verbose: 训练进度日志输出级别（0: 静默，1: 显示）
        early_stopping_rounds: 验证集指标连续若干轮无提升则提前停止训练，防止过拟合
        use_best_model: 是否使用最佳迭代次数的模型，配合 early_stopping_rounds 使用
        subsample: 每棵树随机采样的样本比例，取值 (0, 1]，增强模型鲁棒性
        bootstrap_type: 自助采样类型（Poisson/Bernoulli/Bayesian/MVS）
        task_type: 任务类型（CPU/GPU）
        one_hot_max_size: 小基数特征自动单热编码的阈值
        ctr_leaf_count_limit: CTR 特征组合限制，防止组合爆炸
        max_ctr_complexity: 最大 CTR 特征组合复杂度（1-5）
        model_size_reg: 模型大小正则化，限制模型复杂度
        border_count: 数值特征分桶数量，影响特征离散化精度
        od_pval: 过拟合检测的 P 值，值越小越严格
        random_strength: 树生长的随机性强度，值越大树结构越随机
        colsample_bylevel: 每层分裂时随机采样的特征比例，取值 (0, 1]
        grow_policy: 树增长策略（Depthwise/Lossguide）
        min_data_in_leaf: 叶节点最小样本数
        """
        if not isinstance(checkpoint, Path):
            checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        self.checkpoint.mkdir(parents=True, exist_ok=True)
        self.n_trials = n_trials
        self.hyparams = {
            "iterations": iterations,
            "depth": depth,
            "learning_rate": learning_rate,
            "l2_leaf_reg": l2_leaf_reg,
            "random_seed": random_seed,
            "loss_function": loss_function,
            "eval_metric": eval_metric,
            "verbose": verbose,
            "early_stopping_rounds": early_stopping_rounds,
            "use_best_model": use_best_model,
            "subsample": subsample,
            "bootstrap_type": bootstrap_type,
            "task_type": task_type,
            "one_hot_max_size": one_hot_max_size,
            "ctr_leaf_count_limit": ctr_leaf_count_limit,
            "max_ctr_complexity": max_ctr_complexity,
            "model_size_reg": model_size_reg,
            "border_count": border_count,
            "od_pval": od_pval,
            "random_strength": random_strength,
            "colsample_bylevel": colsample_bylevel,
            "grow_policy": grow_policy,
            "min_data_in_leaf": min_data_in_leaf,
            "allow_writing_files": allow_writing_files
        }
        self._models = []
        self._num_features = 0
        self._num_labels = 0
        self._task_type = ''
        self._fitted = False


    @property
    def model_info(self):
        return {
            "is_fitted": self._fitted,
            "task_type": self._task_type,
            "num_features": self._num_features,
            "num_labels": self._num_labels,
            "features": self.feature_names,
            "labels": self.label_names,
            "data_stats": self._data_stats,
            "model_targets": [i["model"] for i in self._models] if self._fitted else [],
            "model_hyparams_targets": [i["hyparams"] for i in self._models] if self._fitted else []
        }

    @staticmethod
    def tune_one_target(x: np.ndarray, y: np.ndarray, target_id: int, hyparams: dict, n_trials: int=100):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        def objective_func(trial):
            model_params = {
                "iterations": hyparams["iterations"],
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "depth": trial.suggest_int("depth", 4, 10),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
                "loss_function": hyparams["loss_function"],
                "eval_metric": hyparams["eval_metric"],
                "bootstrap_type": hyparams["bootstrap_type"],
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "early_stopping_rounds": hyparams["early_stopping_rounds"],
                "random_seed": hyparams["random_seed"],
                "use_best_model": hyparams["use_best_model"],
                "verbose": hyparams["verbose"],
                "task_type": hyparams["task_type"],
                "one_hot_max_size": hyparams["one_hot_max_size"],
                "ctr_leaf_count_limit": trial.suggest_int("ctr_leaf_count_limit", 1, 10),
                "max_ctr_complexity": trial.suggest_int("max_ctr_complexity", 1, 3),
                "model_size_reg": trial.suggest_float("model_size_reg", 0.0, 1.0),
                "border_count": trial.suggest_int("border_count", 32, 254),
                "od_pval": trial.suggest_float("od_pval", 0.001, 0.1),
                "random_strength": trial.suggest_float("random_strength", 0.0, 5.0),
                "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.5, 1.0),
                "grow_policy": hyparams["grow_policy"],
                "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 50),
                "allow_writing_files": hyparams["allow_writing_files"]
            }
            scores = []
            for train_data, val_data in fold_out_cross_validation(x, y):
                model = CatBoostRegressor(**model_params)
                model.fit(
                    train_data[0],
                    train_data[1][:, target_id],
                    eval_set=[(val_data[0],val_data[1][:, target_id])],
                    verbose=False
                )
                pred = model.predict(val_data[0])
                score = mean_absolute_error(val_data[1][:, target_id], pred)
                scores.append(score)
                break
            return np.mean(scores)
        study = create_study(direction="minimize",sampler=optuna.samplers.TPESampler())
        study.optimize(objective_func, n_trials=n_trials)
        return target_id, study.best_params

    def tune_hyparams(self, x_train: np.ndarray, y_train: np.ndarray):
        results = {}
        with ProcessPoolExecutor() as p_t:
            futures = [p_t.submit(self.tune_one_target, *[x_train, y_train, i, self.hyparams, self.n_trials]) for i in range(y_train.shape[-1])]
            for future in as_completed(futures):
                idx, params = future.result()
                for k, v in self.hyparams.items():
                    if k not in params:
                        params[k] = v
                results[idx] = params
        return results
    
    def train(self, x_train: np.ndarray, y_train: np.ndarray, is_tune_hyparams: bool=False, is_cv: bool=False, is_save: bool=False, features: Optional[list[str]]=None, labels: Optional[list[str]]=None):
        features, labels = self._record_variable_names(x_train, y_train, features, labels)
        self._record_data_stats(x_train, y_train)
        if y_train.ndim == 1:
            y_train = y_train.reshape(-1, 1)
        if not self._fitted:
            self._models = []
            self._num_features = 0
            self._num_labels = 0
            is_continue_train = False
        elif not self._models:
            self._fitted = False
            self._num_features = 0
            self._num_labels = 0
            is_continue_train = False
        elif y_train.shape[-1] != self._num_labels or len(self._models) != y_train.shape[-1]:
            raise ValueError("The output dimensions do not match the trained model from checkpoints.")
        elif x_train.shape[-1] != self._num_features:
            raise ValueError("The input dimensions do not match the trained model from checkpoints.")
        else:
            is_continue_train = True

        if is_tune_hyparams and not is_continue_train:
            map_hyparams = self.tune_hyparams(x_train, y_train)
        else:
            map_hyparams = {i:self.hyparams.copy() for i in range(y_train.shape[-1])}
        if is_cv:
            model_per_val = []
            score_per_val = []
            for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                new_models = []
                for target_idx in range(y_train.shape[-1]):
                    if not is_continue_train:
                        model = CatBoostRegressor(**map_hyparams[target_idx])
                    else:
                        model = self._models[target_idx]["model"]
                    model.fit(
                        train_data[0],
                        train_data[1][:, target_idx],
                        eval_set=[(val_data[0],val_data[1][:, target_idx])],
                        verbose=False
                    )
                    new_models.append({"hyparams": map_hyparams[target_idx], "model": model})
                list_pred = [target_model["model"].predict(val_data[0]) for target_model in new_models]
                y_pred = np.stack(list_pred, axis=-1)
                score = mean_absolute_error(val_data[1], y_pred)
                model_per_val.append(new_models)
                score_per_val.append(score)
            self._models = model_per_val[np.array(score_per_val).argmin()]
        else:
            new_models = []
            for target_idx in range(y_train.shape[-1]):
                hyparams = {**map_hyparams[target_idx], "early_stopping_rounds": None, "use_best_model": False}
                model = CatBoostRegressor(**hyparams)
                if is_continue_train:
                    # CatBoost 不允许修改已训练估计器的参数，续训改用 init_model 增量训练
                    model.fit(
                        x_train,
                        y_train[:, target_idx],
                        init_model=self._models[target_idx]["model"],
                        verbose=False
                    )
                else:
                    model.fit(
                        x_train,
                        y_train[:, target_idx],
                        verbose=False
                    )
                new_models.append({"hyparams": map_hyparams[target_idx], "model": model})
            self._models = new_models
        self._task_type = 'multi_target_regression' if y_train.shape[1] > 1 else 'single_target_regression'
        self._num_features = x_train.shape[1]
        self._num_labels = y_train.shape[1]
        self._fitted = True
        if is_save:
            self.save_model()

    def evaluate(self, x_val: np.ndarray, y_val: np.ndarray, target_distinction :bool= False):
        if not self._fitted:
            raise RuntimeError("Model has not been trained.")
        if x_val.shape[-1] != self._num_features:
            raise ValueError("The input dimensions do not match the trained model.")
        if y_val.shape[-1] != self._num_labels:
            raise ValueError("The output dimensions do not match the trained model.")
        list_pred = [self._models[target_idx]["model"].predict(x_val) for target_idx in range(y_val.shape[-1])]
        y_pred = np.stack(list_pred, axis=-1)
        if not target_distinction:
            return {
                "MAE": float(mean_absolute_error(y_val, y_pred)),
                "MSE": float(mean_squared_error(y_val, y_pred)),
                "RMSE": float(np.sqrt(mean_squared_error(y_val, y_pred))),
                "MAPE": float(mean_absolute_percentage_error(y_val, y_pred)),
                "R2": float(r2_score(y_val, y_pred))
            }
        else:
            return {
                "MAE": mean_absolute_error(y_val, y_pred, multioutput="raw_values").tolist(),
                "MSE": mean_squared_error(y_val, y_pred, multioutput="raw_values").tolist(),
                "RMSE": np.sqrt(mean_squared_error(y_val, y_pred, multioutput="raw_values")).tolist(),
                "MAPE": mean_absolute_percentage_error(y_val, y_pred, multioutput="raw_values").tolist(),
                "R2": r2_score(y_val, y_pred, multioutput="raw_values").tolist()
            }

    def predict(self, x_test: np.ndarray):
        if not self._fitted:
            raise RuntimeError("Model has not been trained.")
        if x_test.shape[-1] != self._num_features:
            raise ValueError("The input dimensions do not match the trained model.")
        self._warn_input_range(x_test)
        list_pred = [target_model["model"].predict(x_test) for target_model in self._models]
        y_pred = np.stack(list_pred, axis=-1)
        return y_pred
    
    def _clean_old_model(self, lifecycle: int=3600, type: Literal["joblib", "onnx"]="joblib"):
        cutoff = datetime.now() - timedelta(seconds=lifecycle)
        for file_p in self.checkpoint.rglob(f'*.{type}.????-??-??-??-??-??'):
            try:
                timestamp_str = file_p.name.rsplit(f'.{type}.', 1)[1]
                timestamp = datetime.strptime(timestamp_str, '%Y-%m-%d-%H-%M-%S')
                if file_p.name.startswith('catboost') and timestamp < cutoff:
                    if file_p.is_dir:
                        import shutil
                        shutil.rmtree(file_p)
                    else:
                        file_p.unlink(missing_ok=True)
            except:
                import traceback
                print(traceback.format_exc())
    
    def save_model(self, model_path: Optional[Path | str] = None, type: Literal["joblib", "onnx"]="joblib", is_clean_old: bool=False, lifecycle: int=3600, features: Optional[list[str]]=None, labels: Optional[list[str]]=None):
        if not self._fitted:
            raise RuntimeError("Model has not been trained.")
        if type not in {"joblib", "onnx"}:
            raise ValueError('Model files are supported only in "onnx" and "joblib" formats.')
        features, labels = self._variable_names_for_save(features, labels)
        if not model_path:
            timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
            model_path= self.checkpoint / Path(f'catboost.{type}.{timestamp}')
        if type == "joblib":
            dump_joblib({**self.model_info, "features": features, "labels": labels,
                         "data_stats": self._data_stats_for_save(features, labels)}, model_path)
        else:
            with export_dir(model_path) as model_path:
                model_config_path = model_path / Path(f'model_config.json')
                model_config = {
                    "model_name": "catboost",
                    "task_type": self._task_type,
                    "n_features": self._num_features,
                    "n_labels": self._num_labels,
                    "features": features,
                    "labels": labels,
                    "data_stats": self._data_stats_for_save(features, labels),
                    "combination": True if self._task_type == 'multi_target_regression' else False
                }
                onnx_target_stems = onnx_model_stems("catboost", labels)
                if model_config['combination']:
                    model_config['models'] = [f"{stem}.onnx" for stem in onnx_target_stems]
                else:
                    model_config['model'] = "catboost.onnx"
                initial_type =[
                    ('input', FloatTensorType([None, self._num_features]))
                ]
                if self._task_type == 'multi_target_regression':
                    for target_id in range(self._num_labels):
                        onx = convert_catboost(self._models[target_id]['model'], initial_types=initial_type, name=onnx_target_stems[target_id])
                        target_model_path = model_path / Path(f'{onnx_target_stems[target_id]}.onnx')
                        with open(target_model_path, "wb") as f:
                            f.write(onx.SerializeToString())
                else:
                    mix_model_path = model_path / Path('catboost.onnx')
                    onx = convert_catboost(self._models[0]['model'], initial_types=initial_type, name="catboost")
                    with open(mix_model_path, "wb") as f:
                        f.write(onx.SerializeToString())
                with open(model_config_path, 'w', encoding='utf-8') as f:
                    json.dump(model_config, f, indent=2, ensure_ascii=False)
        if is_clean_old:
            self._clean_old_model(type=type, lifecycle=lifecycle)

    def load_model(self, model_path: Path | str):
        try:
            model_info = joblib.load(model_path)
        except:
            raise ValueError(f'Only joblib-format model files are supported; "{model_path}" is not a valid joblib file.')
        if isinstance(model_info, dict) and {"is_fitted", "num_features", "num_labels", "task_type", "model_targets", "model_hyparams_targets"}.issubset(model_info.keys()):
            self._fitted = model_info["is_fitted"]
            self._num_features = model_info["num_features"]
            self._num_labels = model_info["num_labels"]
            self._load_variable_names(model_info)
            self._load_data_stats(model_info)
            self._task_type = model_info["task_type"]
            self._models = [{"hyparams": i, "model": j} for i, j in zip(model_info["model_hyparams_targets"], model_info["model_targets"])]
        else:
            raise ValueError("Invalid model path; does not match the current model format")


class CatBoostCLS(ModelABC):

    # 续训基于 init_model 增量学习，新数据并入历史统计量
    supports_continue_train: bool = True
    def __init__(
        self,
        checkpoint: str | Path = Path("checkpoints/classification/CatBoost"),
        iterations: int=1000,
        depth: int=6,
        learning_rate: float=5e-2,
        l2_leaf_reg: float=3.0,
        random_seed: int=42,
        loss_function: Literal['Logloss', 'CrossEntropy', 'MultiClass', 'HammingLoss']='Logloss',
        eval_metric: Literal['Accuracy', 'AUC', 'Logloss', 'F1', 'Precision', 'Recall', 'HammingLoss']="Accuracy",
        verbose: int=0,
        early_stopping_rounds: int=50,
        use_best_model: bool=True,
        subsample: float=0.8,
        bootstrap_type: Literal["Poisson", "Bernoulli", "Bayesian", "MVS"]="Bernoulli",
        task_type: str="CPU",
        one_hot_max_size: int=2,
        ctr_leaf_count_limit: int=5,
        max_ctr_complexity: int=3,
        model_size_reg: float=1.0,
        border_count: int=32,
        od_pval: float=0.1,
        random_strength: int=5,
        colsample_bylevel: float=1.0,
        grow_policy: Literal["SymmetricTree", "Depthwise", "Lossguide"]="SymmetricTree",
        min_data_in_leaf: int=50,
        allow_writing_files: bool=False,
        n_trials: int=200
    ):
        if not isinstance(checkpoint, Path):
            checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        self.checkpoint.mkdir(parents=True, exist_ok=True)
        self.n_trials = n_trials
        self.hyparams = {
            "iterations": iterations,
            "depth": depth,
            "learning_rate": learning_rate,
            "l2_leaf_reg": l2_leaf_reg,
            "random_seed": random_seed,
            "loss_function": loss_function,
            "eval_metric": eval_metric,
            "verbose": verbose,
            "early_stopping_rounds": early_stopping_rounds,
            "use_best_model": use_best_model,
            "subsample": subsample,
            "bootstrap_type": bootstrap_type,
            "task_type": task_type,
            "one_hot_max_size": one_hot_max_size,
            "ctr_leaf_count_limit": ctr_leaf_count_limit,
            "max_ctr_complexity": max_ctr_complexity,
            "model_size_reg": model_size_reg,
            "border_count": border_count,
            "od_pval": od_pval,
            "random_strength": random_strength,
            "colsample_bylevel": colsample_bylevel,
            "grow_policy": grow_policy,
            "min_data_in_leaf": min_data_in_leaf,
            "allow_writing_files": allow_writing_files
        }
        self._models = []
        self._num_features = 0
        self._num_labels = 0
        self._num_classes = []
        self._task_type = ''
        self._fitted = False

    @property
    def model_info(self):
        return {
            "is_fitted": self._fitted,
            "task_type": self._task_type,
            "num_features": self._num_features,
            "num_labels": self._num_labels,
            "features": self.feature_names,
            "labels": self.label_names,
            "data_stats": self._data_stats,
            "num_classes": self._num_classes,
            "model_targets": [i["model"] for i in self._models] if self._fitted else [],
            "model_hyparams_targets": [i["hyparams"] for i in self._models] if self._fitted else []
        }

    @staticmethod
    def tune_one_target(x: np.ndarray, y: np.ndarray, target_id: int, num_class: int, hyparams: dict, n_trials: int=100):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        def objective_func(trial):
            model_params = {
                "iterations": hyparams["iterations"],
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "depth": trial.suggest_int("depth", 4, 10),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
                "loss_function": hyparams["loss_function"],
                "eval_metric": hyparams["eval_metric"],
                "bootstrap_type": hyparams["bootstrap_type"],
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "early_stopping_rounds": hyparams["early_stopping_rounds"],
                "random_seed": hyparams["random_seed"],
                "use_best_model": hyparams["use_best_model"],
                "verbose": hyparams["verbose"],
                "task_type": hyparams["task_type"],
                "one_hot_max_size": hyparams["one_hot_max_size"],
                "ctr_leaf_count_limit": trial.suggest_int("ctr_leaf_count_limit", 1, 10),
                "max_ctr_complexity": trial.suggest_int("max_ctr_complexity", 1, 3),
                "model_size_reg": trial.suggest_float("model_size_reg", 0.0, 1.0),
                "border_count": trial.suggest_int("border_count", 32, 254),
                "od_pval": trial.suggest_float("od_pval", 0.001, 0.1),
                "random_strength": trial.suggest_float("random_strength", 0.0, 5.0),
                "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.5, 1.0),
                "grow_policy": hyparams["grow_policy"],
                "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 50),
                "allow_writing_files": hyparams["allow_writing_files"]
            }
            if num_class == 2:
                model_params['loss_function'] = 'Logloss'
            else:
                model_params['loss_function'] = 'MultiClass'

            scores = []
            for train_data, val_data in fold_out_cross_validation(x, y):
                model = CatBoostClassifier(**model_params)
                model.fit(
                    train_data[0],
                    train_data[1][:, target_id],
                    eval_set=[(val_data[0],val_data[1][:, target_id])],
                    verbose=False
                )
                pred = model.predict(val_data[0])
                score = accuracy_score(val_data[1][:, target_id], pred)
                scores.append(score)
                # break
            return np.mean(scores)
        study = create_study(direction="maximize",sampler=optuna.samplers.TPESampler())
        study.optimize(objective_func, n_trials=n_trials)
        return target_id, study.best_params

    def tune_hyparams(self, x_train: np.ndarray, y_train: np.ndarray, num_classes: list[int]):
        results = {}
        with ProcessPoolExecutor() as p_t:
            futures = [p_t.submit(self.tune_one_target, *[x_train, y_train, i, num_classes[i], self.hyparams, self.n_trials]) for i in range(y_train.shape[-1])]
            for future in as_completed(futures):
                idx, params = future.result()
                for k, v in self.hyparams.items():
                    if k not in params:
                        params[k] = v
                results[idx] = params
        return results

    def tune_hyparams_v2(self, x_train: np.ndarray, y_train: np.ndarray, num_class: int):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        def objective_func(trial):
            model_params = {
                "iterations": self.hyparams["iterations"],
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "depth": trial.suggest_int("depth", 4, 10),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
                "loss_function": self.hyparams["loss_function"],
                "eval_metric": self.hyparams["eval_metric"],
                "bootstrap_type": self.hyparams["bootstrap_type"],
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "early_stopping_rounds": self.hyparams["early_stopping_rounds"],
                "random_seed": self.hyparams["random_seed"],
                "use_best_model": self.hyparams["use_best_model"],
                "verbose": self.hyparams["verbose"],
                "task_type": self.hyparams["task_type"],
                "one_hot_max_size": self.hyparams["one_hot_max_size"],
                "ctr_leaf_count_limit": trial.suggest_int("ctr_leaf_count_limit", 1, 10),
                "max_ctr_complexity": trial.suggest_int("max_ctr_complexity", 1, 3),
                "model_size_reg": trial.suggest_float("model_size_reg", 0.0, 1.0),
                "border_count": trial.suggest_int("border_count", 32, 254),
                "od_pval": trial.suggest_float("od_pval", 0.001, 0.1),
                "random_strength": trial.suggest_float("random_strength", 0.0, 5.0),
                "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.5, 1.0),
                "grow_policy": self.hyparams["grow_policy"],
                "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 50),
                "allow_writing_files": self.hyparams["allow_writing_files"]
            }

            if num_class == 2 and y_train.shape[1] == 1:
                model_params['loss_function'] = 'Logloss'
            elif num_class == 2 and y_train.shape[1] > 1:
                model_params['loss_function'] = 'MultiLogloss'
            else:
                model_params['loss_function'] = 'MultiClass'

            scores = []
            for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                model = CatBoostClassifier(**model_params)
                model.fit(
                    train_data[0],
                    train_data[1],
                    eval_set=[(val_data[0],val_data[1])],
                    verbose=False
                )
                pred = model.predict(val_data[0])
                score = accuracy_score(val_data[1], pred)
                scores.append(score)
                # break
            return np.mean(scores)
        study = create_study(direction="maximize", sampler=optuna.samplers.TPESampler())
        study.optimize(objective_func, n_trials=self.n_trials)
        params = study.best_params
        for k, v in self.hyparams.items():
            if k not in params:
                params[k] = v
        return params

    def guess_task_type(self, y_train: np.ndarray) -> Literal["binary_classification", "multi_classification", "multi_label_binary_classification", "multi_label_multi_classification"]:
        if y_train.size == 0:
            raise ValueError('Target data cannot be an empty array.')
        if y_train.ndim != 2:
            raise ValueError(f"The training data label must be 2-dimensional. It is actually {y_train.ndim}-dimensional")
        num_labels = y_train.shape[1]
        num_classes = [len(np.unique(y_train[:,i])) for i in range(num_labels)]
        if num_labels == 1:
            if num_classes[0] == 2:
                return "binary_classification"
            elif num_classes[0] > 2:
                return "multi_classification"
            else:
                raise ValueError("The training data does not contain a complete set of categories. There are only 1 categories.")
        elif num_labels > 1:
            if all(np.array(num_classes) == 2):
                return "multi_label_binary_classification"
            elif all(np.array(num_classes) >= 2):
                return "multi_label_multi_classification"
            else:
                raise ValueError(f"The training data contains labels that do not cover the full set of categories. Tabel {[idx+1 for idx, i in enumerate(num_classes) if i < 2]} cover only one category")
        else:
            raise ValueError("The training data labels is None.")


    def train(self, x_train: np.ndarray, y_train: np.ndarray, is_tune_hyparams: bool=False, is_cv: bool=False, is_save: bool=False, features: Optional[list[str]]=None, labels: Optional[list[str]]=None):
        features, labels = self._record_variable_names(x_train, y_train, features, labels)
        self._record_data_stats(x_train, y_train)
        if y_train.ndim == 1:
             y_train = y_train.reshape(-1, 1)
        cur_num_labels = y_train.shape[1]
        cur_num_classes = [len(np.unique(y_train[:, i])) for i in range(cur_num_labels)]
        if not self._fitted:
            self._models = []
            self._num_features = 0
            self._num_labels = 0
            self._num_classes = []
            is_continue_train = False
        elif not self._models:
            self._fitted = False
            self._num_features = 0
            self._num_labels = 0
            self._num_classes = []
            is_continue_train = False
        elif y_train.shape[1] != self._num_labels or len(self._models) != y_train.shape[1]:
            raise ValueError("The output dimensions do not match the trained model from checkpoints.")
        elif x_train.shape[1] != self._num_features:
            raise ValueError("The input dimensions do not match the trained model from checkpoints.")
        elif self._fitted ==True and cur_num_classes != self._num_classes:
            raise ValueError("The num_classes do not match the trained model from checkpoints.")
        else:
            is_continue_train = True

        if not is_continue_train:
            task_type = self.guess_task_type(y_train)
        else:
            task_type = self._task_type
        print(task_type)


        if is_tune_hyparams and not is_continue_train:
            map_hyparams = self.tune_hyparams(x_train, y_train, cur_num_classes) if task_type == 'multi_label_multi_classification' else {0: self.tune_hyparams_v2(x_train, y_train, cur_num_classes[0])}
        else:
            map_hyparams = {i:self.hyparams.copy() for i in range(y_train.shape[1])}
        
        if task_type == 'binary_classification':
            map_hyparams[0]['loss_function'] = 'Logloss'
        elif task_type == 'multi_classification':
            map_hyparams[0]['loss_function'] = 'MultiClass'
        elif task_type == 'multi_label_binary_classification':
            map_hyparams[0]['loss_function'] = 'MultiLogloss'
        else:
            for target_id in range(y_train.shape[1]):
                if cur_num_classes[target_id] == 2:
                    map_hyparams[target_id]['loss_function'] = 'Logloss'
                else:
                    map_hyparams[target_id]['loss_function'] = 'MultiClass'

        if task_type == 'multi_label_multi_classification':
            if is_cv:
                model_per_val = []
                score_per_val = []
                for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                    new_models = []
                    for target_idx in range(y_train.shape[1]):
                        if not is_continue_train:
                            model = CatBoostClassifier(**map_hyparams[target_idx])
                        else:
                            model = self._models[target_idx]["model"]
                        model.fit(
                            train_data[0],
                            train_data[1][:, target_idx],
                            eval_set=[(val_data[0],val_data[1][:, target_idx])],
                            verbose=False
                        )
                        new_models.append({"hyparams": map_hyparams[target_idx], "model": model})
                    list_pred = [target_model["model"].predict(val_data[0]) for target_model in new_models]
                    y_pred = np.stack(list_pred, axis=-1)
                    score = accuracy_score(val_data[1], y_pred)
                    model_per_val.append(new_models)
                    score_per_val.append(score)
                self._models = model_per_val[np.array(score_per_val).argmax()]
            else:
                new_models = []
                for target_idx in range(y_train.shape[1]):
                    hyparams = {**map_hyparams[target_idx], "early_stopping_rounds": None, "use_best_model": False}
                    model = CatBoostClassifier(**hyparams)
                    if is_continue_train:
                        model.fit(
                            x_train,
                            y_train[:, target_idx],
                            init_model=self._models[target_idx]["model"],
                            verbose=False
                        )
                    else:
                        model.fit(
                            x_train,
                            y_train[:, target_idx],
                            verbose=False
                        )
                    new_models.append({"hyparams": map_hyparams[target_idx], "model": model})
                self._models = new_models
        else:
            if is_cv:
                model_per_val = []
                score_per_val = []
                for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                    if not is_continue_train:
                        model = CatBoostClassifier(**map_hyparams[0])
                    else:
                        model = self._models[0]['model']
                    model.fit(
                        train_data[0],
                        train_data[1],
                        eval_set=[(val_data[0],val_data[1])],
                        verbose=False
                    )
                    y_pred = model.predict(val_data[0])
                    score = accuracy_score(val_data[1], y_pred)
                    model_per_val.append({"hyparams": map_hyparams[0], "model": model})
                    score_per_val.append(score)
                self._models = [model_per_val[np.array(score_per_val).argmax()]]
            else:
                hyparams = {**map_hyparams[0], "early_stopping_rounds": None, "use_best_model": False}
                model = CatBoostClassifier(**hyparams)
                if is_continue_train:
                    model.fit(
                        x_train,
                        y_train,
                        init_model=self._models[0]["model"],
                        verbose=False
                    )
                else:
                    model.fit(
                        x_train,
                        y_train,
                        verbose=False
                    )
                self._models = [{"hyparams": map_hyparams[0], "model": model}]
        
        self._num_features = x_train.shape[1]
        self._num_labels = y_train.shape[1]
        self._num_classes = cur_num_classes
        self._task_type = task_type
        self._fitted = True
        if is_save:
            self.save_model()

    def evaluate(self, x_val: np.ndarray, y_val: np.ndarray, target_distinction :bool= False):
        if y_val.ndim == 1:
            y_val = y_val.reshape(-1, 1)
        if not self._fitted:
            raise RuntimeError("Model has not been trained.")
        if x_val.shape[1] != self._num_features:
            raise ValueError("The input dimensions do not match the trained model.")
        if y_val.shape[1] != self._num_labels:
            raise ValueError("The output dimensions do not match the trained model.")
        if self._task_type == 'multi_label_multi_classification':
            list_pred = [self._models[target_idx]["model"].predict(x_val) for target_idx in range(y_val.shape[-1])]
            list_pred = [i.squeeze(axis=1) if i.ndim == 2 and i.shape[1] == 1 else i for i in list_pred]
            y_pred = np.stack(list_pred, axis=1)
        else:
            y_pred = self._models[0]['model'].predict(x_val)
            if y_pred.ndim == 1:
                y_pred = y_pred.reshape(-1, 1)

        if not target_distinction:
            return {
                "Accuracy": float(accuracy_score(y_val, y_pred)),
                "Precision": float(precision_score(y_val, y_pred)),
                "Recall": float(recall_score(y_val, y_pred)),
                "F1": float(f1_score(y_val, y_pred)),
            }
        else:
             return {
                "Accuracy": [float(accuracy_score(y_val[:, j], y_pred[:, j])) for j in range(y_val.shape[1])],
                "Precision": [float(precision_score(y_val[:, j], y_pred[:, j])) if self._num_classes[j] == 2 else float(precision_score(y_val[:, j], y_pred[:, j], average='macro')) for j in range(y_val.shape[1])],
                "Recall": [float(recall_score(y_val[:, j], y_pred[:, j])) if self._num_classes[j] == 2 else float(recall_score(y_val[:, j], y_pred[:, j], average='macro')) for j in range(y_val.shape[1])],
                "F1": [float(f1_score(y_val[:, j], y_pred[:, j])) if self._num_classes[j] == 2 else float(f1_score(y_val[:, j], y_pred[:, j], average='macro')) for j in range(y_val.shape[1])],
            }

    def predict(self, x_test: np.ndarray):
        if not self._fitted:
            raise RuntimeError("Model has not been trained.")
        if x_test.shape[-1] != self._num_features:
            raise ValueError("The input dimensions do not match the trained model.")
        self._warn_input_range(x_test)
        if self._task_type == 'multi_label_multi_classification':
            list_pred = [target_model["model"].predict(x_test) for target_model in self._models]
            list_pred = [i.squeeze(axis=1) if i.ndim == 2 and i.shape[1] == 1 else i for i in list_pred]
            y_pred = np.stack(list_pred, axis=-1)
        else:
            y_pred = self._models[0]['model'].predict(x_test)
        if y_pred.ndim == 2 and y_pred.shape[1] == 1:
            return y_pred.squeeze(axis=1)
        else:
            return y_pred

    def _clean_old_model(self, lifecycle: int=3600, type: Literal["joblib", "onnx"]="joblib"):
        cutoff = datetime.now() - timedelta(seconds=lifecycle)
        for file_p in self.checkpoint.rglob(f'*.{type}.????-??-??-??-??-??'):
            try:
                timestamp_str = file_p.name.rsplit(f'.{type}.', 1)[1]
                timestamp = datetime.strptime(timestamp_str, '%Y-%m-%d-%H-%M-%S')
                if file_p.name.startswith('catboost') and timestamp < cutoff:
                    if file_p.is_dir:
                        import shutil
                        shutil.rmtree(file_p)
                    else:
                        file_p.unlink(missing_ok=True)
            except:
                import traceback
                print(traceback.format_exc())
    
    def save_model(self, model_path: Optional[Path | str] = None, type: Literal["joblib", "onnx"]="joblib", is_clean_old: bool=False, lifecycle: int=3600, features: Optional[list[str]]=None, labels: Optional[list[str]]=None):
        if not self._fitted:
            raise RuntimeError("Model has not been trained.")
        if type not in {"joblib", "onnx"}:
            raise ValueError('Model files are supported only in "onnx" and "joblib" formats.')
        features, labels = self._variable_names_for_save(features, labels)
        if not model_path:
            timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
            model_path= self.checkpoint / Path(f'catboost.{type}.{timestamp}')
        if type == "joblib":
            dump_joblib({**self.model_info, "features": features, "labels": labels,
                         "data_stats": self._data_stats_for_save(features, labels)}, model_path)
        else:
            with export_dir(model_path) as model_path:
                model_config_path = model_path / Path(f'model_config.json')
                model_config = {
                    "model_name": "catboost",
                    "task_type": self._task_type,
                    "n_features": self._num_features,
                    "n_labels": self._num_labels,
                    "features": features,
                    "labels": labels,
                    "data_stats": self._data_stats_for_save(features, labels),
                    "n_classes": self._num_classes,
                    "combination": True if self._task_type == 'multi_label_multi_classification' else False
                }
                onnx_target_stems = onnx_model_stems("catboost", labels)
                if model_config['combination']:
                    model_config['models'] = [f"{stem}.onnx" for stem in onnx_target_stems]
                else:
                    model_config['model'] = "catboost.onnx"
                # initial_type =[
                #     ('input', FloatTensorType([None, self._num_features]))
                # ]
                if self._task_type == 'multi_label_multi_classification':
                    for target_id in range(self._num_labels):
                        target_model_path = model_path / Path(f'{onnx_target_stems[target_id]}.onnx')
                        # onx = convert_catboost(self._models[target_id]['model'], initial_types=initial_type)
                        # with open(target_model_path, "wb") as f:
                        #     f.write(onx.SerializeToString())
                        self._models[target_id]['model'].save_model(target_model_path, format='onnx')
                else:
                    mix_model_path = model_path / Path('catboost.onnx')
                    # onx = convert_catboost(self._models[0]['model'], initial_types=initial_type)
                    # with open(mix_model_path, "wb") as f:
                    #     f.write(onx.SerializeToString())
                    self._models[0]['model'].save_model(mix_model_path, format='onnx')
                with open(model_config_path, 'w', encoding='utf-8') as f:
                    json.dump(model_config, f, indent=2, ensure_ascii=False)
        if is_clean_old:
            self._clean_old_model(type=type, lifecycle=lifecycle)

    def load_model(self, model_path: Path | str):
        try:
            model_info = joblib.load(model_path)
        except:
            raise ValueError(f'Only joblib-format model files are supported; "{model_path}" is not a valid joblib file.')
        if isinstance(model_info, dict) and {"is_fitted", "num_features", "num_labels", "num_classes", "task_type", "model_targets", "model_hyparams_targets"}.issubset(model_info.keys()):
            self._fitted = model_info["is_fitted"]
            self._num_features = model_info["num_features"]
            self._num_labels = model_info["num_labels"]
            self._load_variable_names(model_info)
            self._load_data_stats(model_info)
            self._num_classes = model_info["num_classes"]
            self._task_type = model_info["task_type"]
            self._models = [{"hyparams": i, "model": j} for i, j in zip(model_info["model_hyparams_targets"], model_info["model_targets"])]
        else:
            raise ValueError("Invalid model path; does not match the current model format")

