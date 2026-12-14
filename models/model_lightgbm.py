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
import lightgbm as ltgbm
from lightgbm import LGBMRegressor, LGBMClassifier
import optuna
from optuna import create_study
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import warnings


warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names"
)


class LightGBMREG(ModelABC):

    # 续训等价于仅用新数据重新拟合，统计量直接采用新训练数据
    supports_continue_train: bool = False
    def __init__(
        self,
        checkpoint: str | Path = Path("checkpoints/regression/LightGBM"),
        boosting_type: str = "gbdt",
        num_leaves: int = 31,
        max_depth: int = -1,
        learning_rate: float = 0.05,
        n_estimators: int = 1000,
        early_stopping_rounds: int = 50,
        subsample_for_bin: int = 200000,
        min_split_gain: float = 0.0,
        min_child_weight: float = 1e-3,
        min_child_samples: int = 20,
        subsample: float = 1.0,
        subsample_freq: int = 0,
        colsample_bytree: float = 1.0,
        reg_alpha: float = 0.0,
        reg_lambda: float = 0.0,
        random_state: int = 42,
        n_jobs: Optional[int] = -1,
        importance_type: str = "gain",
        verbosity: int = -1,
        period_log_eval: int = 0,
        objective: str="regression",
        eval_metric: str="mse",
        n_trials: int=200
    ):
        """
        初始化参数
        boosting_type: 提升类型 (gbdt/dart/goss)，控制训练策略
        num_leaves: 叶子节点数，核心参数控制模型复杂度
        max_depth: 树最大深度，限制树结构深度。-1：无限制（默认，依赖num_leaves控制）
        learning_rate: 学习率，控制每棵树的学习权重
        n_estimators: 迭代次数，建议设大配合early_stopping使用
        early_stopping_rounds: 早停轮数，防止过拟合
        subsample_for_bin: 直方图构建样本数，影响训练速度
        min_split_gain: 最小分裂增益，防止无效分裂
        min_child_weight: 叶节点最小 Hessian 和，防止过拟合
        min_child_samples: 叶节点最小样本数，控制复杂度
        subsample: 行采样比例，增强泛化能力
        subsample_freq: 行采样频率，配合subsample使用
        colsample_bytree: 特征采样比例，增加模型多样性
        reg_alpha: L1 正则化系数，特征选择能力
        reg_lambda: L2 正则化系数，权重衰减
        random_state: 随机种子，确保结果可复现
        n_jobs: 并行线程数，-1表示使用所有CPU核心
        importance_type: 特征重要性类型 (split/gain)
        verbosity: 日志输出级别（-1: 静默，0: 警告，1: 信息，2: 调试）
        period_log_eval: 多少轮训练验证集评估一次
        objective：模型训练时优化的损失函数。
        eval_metric：训练过程中用于监控性能（Early Stopping、日志输出等）的指标
        """
        if not isinstance(checkpoint, Path):
            checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        self.checkpoint.mkdir(parents=True, exist_ok=True)
        self.n_trials = n_trials
        self.hyparams = {
            "boosting_type": boosting_type,
            "num_leaves": num_leaves,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "n_estimators": n_estimators,
            "subsample_for_bin": subsample_for_bin,
            "min_split_gain": min_split_gain,
            "min_child_weight": min_child_weight,
            "min_child_samples": min_child_samples,
            "subsample": subsample,
            "subsample_freq": subsample_freq,
            "colsample_bytree": colsample_bytree,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda,
            "random_state": random_state,
            "n_jobs": n_jobs,
            "importance_type": importance_type,
            "verbosity": verbosity,
            "objective": objective
        }
        self.early_stopping_rounds = early_stopping_rounds
        self.period_log_eval = period_log_eval
        self.eval_metric = eval_metric
        self._models = []
        self._num_features = 0
        self._num_labels = 0
        self._fitted = False
        self._task_type = ''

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
    def tune_one_target(x: np.ndarray, y: np.ndarray, target_id: int, hyparams: dict, early_stopping_rounds: int=50, period_log_eval: int=0, eval_metric: str="rmse", n_trials: int=100):
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        def objective_func(trial):
            model_params = {
                "boosting_type": hyparams["boosting_type"],
                "num_leaves": trial.suggest_int("num_leaves", 15, 255),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "n_estimators": hyparams["n_estimators"],
                "subsample_for_bin": hyparams["subsample_for_bin"],
                "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 5.0),
                "min_child_weight": trial.suggest_float("min_child_weight", 1e-4, 10.0, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "subsample_freq": trial.suggest_int("subsample_freq", 1, 10),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100.0, log=True),
                "random_state": hyparams["random_state"],
                "n_jobs": hyparams["n_jobs"],
                "importance_type": hyparams["importance_type"],
                "verbosity": hyparams["verbosity"],
                "objective": hyparams["objective"]
            }
            scores = []
            for train_data, val_data in fold_out_cross_validation(x, y):
                model = LGBMRegressor(**model_params)
                model.fit(
                    train_data[0],
                    train_data[1][:, target_id],
                    eval_set=[(val_data[0],val_data[1][:, target_id])],
                    eval_metric=eval_metric,
                    callbacks=[
                        ltgbm.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
                        ltgbm.log_evaluation(period=period_log_eval)
                    ]
                )
                pred = model.predict(val_data[0])
                score = mean_absolute_error(val_data[1][:, target_id], pred)
                scores.append(score)
                # break
            return np.mean(scores)
        study = create_study(direction="minimize",sampler=optuna.samplers.TPESampler())
        study.optimize(objective_func, n_trials=n_trials)
        return target_id, study.best_params

    def tune_hyparams(self, x_train: np.ndarray, y_train: np.ndarray):
        results = {}
        with ProcessPoolExecutor() as p_t:
            futures = [p_t.submit(self.tune_one_target, *[x_train, y_train, i, self.hyparams, self.early_stopping_rounds, self.period_log_eval, self.eval_metric, self.n_trials]) for i in range(y_train.shape[-1])]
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
                        model = LGBMRegressor(**map_hyparams[target_idx])
                    else:
                        model = self._models[target_idx]["model"]
                    model.fit(
                        train_data[0],
                        train_data[1][:, target_idx],
                        eval_set=[(val_data[0],val_data[1][:, target_idx])],
                        eval_metric=self.eval_metric,
                        callbacks=[
                            ltgbm.early_stopping(stopping_rounds=self.early_stopping_rounds, verbose=False),
                            ltgbm.log_evaluation(period=self.period_log_eval)
                        ]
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
                if not is_continue_train:
                    model = LGBMRegressor(**map_hyparams[target_idx])
                else:
                    model = self._models[target_idx]["model"]
                model.fit(
                    x_train,
                    y_train[:, target_idx]
                )
                new_models.append({"hyparams": map_hyparams[target_idx], "model": model})
            self._models = new_models
        self._task_type = 'multi_target_regression' if y_train.shape[1] > 1 else 'single_target_regression'
        self._num_features = x_train.shape[-1]
        self._num_labels = y_train.shape[-1]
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
        y_pred = np.stack(list_pred, axis=1)
        return y_pred

    def _clean_old_model(self, lifecycle: int=3600, type: Literal["joblib", "onnx"]="joblib"):
        cutoff = datetime.now() - timedelta(seconds=lifecycle)
        for file_p in self.checkpoint.rglob(f'*.{type}.????-??-??-??-??-??'):
            try:
                timestamp_str = file_p.name.rsplit(f'.{type}.', 1)[1]
                timestamp = datetime.strptime(timestamp_str, '%Y-%m-%d-%H-%M-%S')
                if file_p.name.startswith('lightgbm') and timestamp < cutoff:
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
            model_path= self.checkpoint / Path(f'lightgbm.{type}.{timestamp}')
        if type == "joblib":
            dump_joblib({**self.model_info, "features": features, "labels": labels,
                         "data_stats": self._data_stats_for_save(features, labels)}, model_path)
        else:
            with export_dir(model_path) as model_path:
                model_config_path = model_path / Path(f'model_config.json')
                model_config = {
                    "model_name": "lightgbm",
                    "task_type": self._task_type,
                    "n_features": self._num_features,
                    "n_labels": self._num_labels,
                    "features": features,
                    "labels": labels,
                    "data_stats": self._data_stats_for_save(features, labels),
                    "combination": True if self._task_type == 'multi_target_regression' else False
                }
                onnx_target_stems = onnx_model_stems("lightgbm", labels)
                if model_config['combination']:
                    model_config['models'] = [f"{stem}.onnx" for stem in onnx_target_stems]
                else:
                    model_config['model'] = "lightgbm.onnx"
                initial_type =[
                    ('input', FloatTensorType([None, self._num_features]))
                ]
                if self._task_type == 'multi_target_regression':
                    for target_id in range(self._num_labels):
                        onx = convert_lightgbm(self._models[target_id]['model'], initial_types=initial_type, name=onnx_target_stems[target_id])
                        target_model_path = model_path / Path(f'{onnx_target_stems[target_id]}.onnx')
                        with open(target_model_path, "wb") as f:
                            f.write(onx.SerializeToString())
                else:
                    mix_model_path = model_path / Path('lightgbm.onnx')
                    onx = convert_lightgbm(self._models[0]['model'], initial_types=initial_type, name="lightgbm")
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
        

class LightGBMCLS(ModelABC):

    # 续训等价于仅用新数据重新拟合，统计量直接采用新训练数据
    supports_continue_train: bool = False
    def __init__(
        self,
        checkpoint: str | Path = Path("checkpoints/classification/LightGBM"),
        boosting_type: str = "gbdt",
        num_leaves: int = 31,
        max_depth: int = -1,
        learning_rate: float = 0.05,
        n_estimators: int = 1000,
        early_stopping_rounds: int = 50,
        subsample_for_bin: int = 200000,
        min_split_gain: float = 0.0,
        min_child_weight: float = 1e-3,
        min_child_samples: int = 20,
        subsample: float = 1.0,
        subsample_freq: int = 0,
        colsample_bytree: float = 1.0,
        reg_alpha: float = 0.0,
        reg_lambda: float = 0.0,
        random_state: int = 42,
        n_jobs: Optional[int] = -1,
        importance_type: str = "gain",
        verbosity: int = -1,
        period_log_eval: int = 0,
        objective: Optional[Literal['binary','cross_entropy','multiclass']]="binary",
        eval_metric: Optional[Literal['binary_logloss','auc','multi_logloss']]="binary_logloss",
        n_trials: int=200
    ):
        if not isinstance(checkpoint, Path):
            checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        self.checkpoint.mkdir(parents=True, exist_ok=True)
        self.n_trials = n_trials
        self.hyparams = {
            "boosting_type": boosting_type,
            "num_leaves": num_leaves,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "n_estimators": n_estimators,
            "subsample_for_bin": subsample_for_bin,
            "min_split_gain": min_split_gain,
            "min_child_weight": min_child_weight,
            "min_child_samples": min_child_samples,
            "subsample": subsample,
            "subsample_freq": subsample_freq,
            "colsample_bytree": colsample_bytree,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda,
            "random_state": random_state,
            "n_jobs": n_jobs,
            "importance_type": importance_type,
            "verbosity": verbosity,
            "objective": objective
        }
        self.early_stopping_rounds = early_stopping_rounds
        self.period_log_eval = period_log_eval
        self.eval_metric = eval_metric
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
    def tune_one_target(x: np.ndarray, y: np.ndarray, target_id: int, num_class: int, hyparams: dict, early_stopping_rounds: int, period_log_eval: int=0, n_trials: int=100):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        def objective_func(trial):
            model_params = {
                "boosting_type": hyparams["boosting_type"],
                "num_leaves": trial.suggest_int("num_leaves", 15, 255),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "n_estimators": hyparams["n_estimators"],
                "subsample_for_bin": hyparams["subsample_for_bin"],
                "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 5.0),
                "min_child_weight": trial.suggest_float("min_child_weight", 1e-4, 10.0, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "subsample_freq": trial.suggest_int("subsample_freq", 1, 10),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100.0, log=True),
                "random_state": hyparams["random_state"],
                "n_jobs": hyparams["n_jobs"],
                "importance_type": hyparams["importance_type"],
                "verbosity": hyparams["verbosity"],
                "objective": hyparams["objective"]
            }
            if num_class == 2:
                model_params['objective'] = 'binary'
                eval_metric = 'binary_logloss'
            else:
                model_params['objective'] = 'multiclass'
                eval_metric = 'multi_logloss'

            scores = []
            for train_data, val_data in fold_out_cross_validation(x, y):
                model = LGBMClassifier(**model_params)
                model.fit(
                    train_data[0],
                    train_data[1][:, target_id],
                    eval_set=[(val_data[0],val_data[1][:, target_id])],
                    eval_metric=eval_metric,
                    callbacks=[
                        ltgbm.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
                        ltgbm.log_evaluation(period=period_log_eval)
                    ]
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
            futures = [p_t.submit(self.tune_one_target, *[x_train, y_train, i, num_classes[i], self.hyparams, self.early_stopping_rounds, self.period_log_eval, self.n_trials]) for i in range(y_train.shape[1])]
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
                "boosting_type": self.hyparams["boosting_type"],
                "num_leaves": trial.suggest_int("num_leaves", 15, 255),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "n_estimators": self.hyparams["n_estimators"],
                "subsample_for_bin": self.hyparams["subsample_for_bin"],
                "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 5.0),
                "min_child_weight": trial.suggest_float("min_child_weight", 1e-4, 10.0, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "subsample_freq": trial.suggest_int("subsample_freq", 1, 10),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100.0, log=True),
                "random_state": self.hyparams["random_state"],
                "n_jobs": self.hyparams["n_jobs"],
                "importance_type": self.hyparams["importance_type"],
                "verbosity": self.hyparams["verbosity"],
                "objective": self.hyparams["objective"]
            }

            if num_class == 2:
                model_params['objective'] = 'binary'
                eval_metric = 'binary_logloss'
            else:
                model_params['objective'] = 'multiclass'
                eval_metric = 'multi_logloss'

            scores = []
            for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                model = LGBMClassifier(**model_params)
                model.fit(
                    train_data[0],
                    train_data[1],
                    eval_set=[(val_data[0],val_data[1])],
                    eval_metric=eval_metric,
                    callbacks=[
                        ltgbm.early_stopping(stopping_rounds=self.early_stopping_rounds, verbose=False),
                        ltgbm.log_evaluation(period=self.period_log_eval)
                    ]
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
            map_hyparams = self.tune_hyparams(x_train, y_train, cur_num_classes) if task_type in {'multi_label_multi_classification', 'multi_label_binary_classification'} else {0: self.tune_hyparams_v2(x_train, y_train, cur_num_classes[0])}
        else:
            map_hyparams = {i:self.hyparams.copy() for i in range(y_train.shape[1])}
        if task_type == 'binary_classification':
            map_hyparams[0]['objective'] = 'binary'
        elif task_type == 'multi_classification':
            map_hyparams[0]['objective'] = 'multiclass'
        else:
            for target_id in range(y_train.shape[1]):
                if cur_num_classes[target_id] == 2:
                    map_hyparams[target_id]['objective'] = 'binary'
                else:
                    map_hyparams[target_id]['objective'] = 'multiclass'

        if task_type in {'multi_label_multi_classification', 'multi_label_binary_classification'}:
            if is_cv:
                model_per_val = []
                score_per_val = []
                for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                    new_models = []
                    for target_idx in range(y_train.shape[1]):
                        if not is_continue_train:
                            model = LGBMClassifier(**map_hyparams[target_idx])
                        else:
                            model = self._models[target_idx]["model"]
                        if cur_num_classes[target_id] == 2:
                            eval_metric = 'binary_logloss'
                        else:
                            eval_metric = 'multi_logloss'
                        model.fit(
                            train_data[0],
                            train_data[1][:, target_idx],
                            eval_metric=eval_metric,
                            callbacks=[
                                ltgbm.early_stopping(stopping_rounds=self.early_stopping_rounds, verbose=False),
                                ltgbm.log_evaluation(period=self.period_log_eval)
                            ]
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
                    if not is_continue_train:
                        model = LGBMClassifier(**map_hyparams[target_idx])
                    else:
                        model = self._models[target_idx]["model"]
                    model.fit(
                        x_train,
                        y_train[:, target_idx]
                    )
                    new_models.append({"hyparams": map_hyparams[target_idx], "model": model})
                self._models = new_models
        else:
            if is_cv:
                model_per_val = []
                score_per_val = []
                for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                    if not is_continue_train:
                        model = LGBMClassifier(**map_hyparams[0])
                    else:
                        model = self._models[0]['model']
                    if cur_num_classes[target_id] == 2:
                        eval_metric = 'binary_logloss'
                    else:
                        eval_metric = 'multi_logloss'
                    model.fit(
                        train_data[0],
                        train_data[1],
                        eval_metric=eval_metric,
                        callbacks=[
                            ltgbm.early_stopping(stopping_rounds=self.early_stopping_rounds, verbose=False),
                            ltgbm.log_evaluation(period=self.period_log_eval)
                        ]
                    )
                    y_pred = model.predict(val_data[0])
                    score = accuracy_score(val_data[1], y_pred)
                    model_per_val.append({"hyparams": map_hyparams[0], "model": model})
                    score_per_val.append(score)
                self._models = [model_per_val[np.array(score_per_val).argmax()]]
            else:
                if not is_continue_train:
                    model = LGBMClassifier(**map_hyparams[0])
                else:
                    model = self._models[0]["model"]
                model.fit(
                    x_train,
                    y_train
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
        if self._task_type in {'multi_label_multi_classification', 'multi_label_binary_classification'}:
            list_pred = [self._models[target_idx]["model"].predict(x_val) for target_idx in range(y_val.shape[-1])]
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
        if self._task_type in {'multi_label_multi_classification', 'multi_label_binary_classification'}:
            list_pred = [target_model["model"].predict(x_test) for target_model in self._models]
            y_pred = np.stack(list_pred, axis=-1)
        else:
            y_pred = self._models[0]['model'].predict(x_test)
        return y_pred

    def _clean_old_model(self, lifecycle: int=3600, type: Literal["joblib", "onnx"]="joblib"):
        cutoff = datetime.now() - timedelta(seconds=lifecycle)
        for file_p in self.checkpoint.rglob(f'*.{type}.????-??-??-??-??-??'):
            try:
                timestamp_str = file_p.name.rsplit(f'.{type}.', 1)[1]
                timestamp = datetime.strptime(timestamp_str, '%Y-%m-%d-%H-%M-%S')
                if file_p.name.startswith('lightgbm') and timestamp < cutoff:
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
            model_path= self.checkpoint / Path(f'lightgbm.{type}.{timestamp}')
        if type == "joblib":
            dump_joblib({**self.model_info, "features": features, "labels": labels,
                         "data_stats": self._data_stats_for_save(features, labels)}, model_path)
        else:
            with export_dir(model_path) as model_path:
                model_config_path = model_path / Path(f'model_config.json')
                model_config = {
                    "model_name": "lightgbm",
                    "task_type": self._task_type,
                    "n_features": self._num_features,
                    "n_labels": self._num_labels,
                    "features": features,
                    "labels": labels,
                    "data_stats": self._data_stats_for_save(features, labels),
                    "n_classes": self._num_classes,
                    "combination": True if self._task_type in {'multi_label_multi_classification', 'multi_label_binary_classification'} else False
                }
                onnx_target_stems = onnx_model_stems("lightgbm", labels)
                if model_config['combination']:
                    model_config['models'] = [f"{stem}.onnx" for stem in onnx_target_stems]
                else:
                    model_config['model'] = "lightgbm.onnx"
                initial_type =[
                    ('input', FloatTensorType([None, self._num_features]))
                ]
                if self._task_type in {'multi_label_multi_classification', 'multi_label_binary_classification'}:
                    for target_id in range(self._num_labels):
                        onx = convert_lightgbm(self._models[target_id]['model'], initial_types=initial_type, name=onnx_target_stems[target_id])
                        target_model_path = model_path / Path(f'{onnx_target_stems[target_id]}.onnx')
                        with open(target_model_path, "wb") as f:
                            f.write(onx.SerializeToString())
                else:
                    mix_model_path = model_path / Path('lightgbm.onnx')
                    onx = convert_lightgbm(self._models[0]['model'], initial_types=initial_type, name="lightgbm")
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


        
