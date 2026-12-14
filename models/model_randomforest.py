import sys
sys.path.append(".")
from datetime import datetime, timedelta
import joblib
import json
from typing import Optional, Literal
from pathlib import Path
from models.model_base import ModelABC, dump_joblib, onnx_model_stems, export_dir
from utils.data_loader import fold_out_cross_validation
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import copy
import optuna
from optuna import create_study
import numpy as np



class RandomForestREG(ModelABC):

    # 续训等价于仅用新数据重新拟合，统计量直接采用新训练数据
    supports_continue_train: bool = False
    def __init__(
        self,
        checkpoint: str | Path = Path("checkpoints/regression/RF"),
        n_estimators: int=1000,
        criterion="squared_error",
        max_depth: int=20,
        min_samples_split: int=10,
        min_samples_leaf: int=3,
        min_weight_fraction_leaf: float=0.0,
        max_features: float=0.8,
        max_leaf_nodes: int=100,
        min_impurity_decrease: float=0.001,
        bootstrap: bool=True,
        oob_score: bool=True,
        n_jobs: int=-1,
        random_state: int=42,
        verbose: int=0,
        warm_start: bool=False,
        ccp_alpha: float=0.05,
        max_samples: Optional[float]=1.0,
        n_trials: int=200
    ):
        """
        # 初始化参数
        n_estimators: 森林中决策树的数量，数量越多模型性能通常越好，但计算成本增加
        criterion: 衡量分裂质量的函数，squared_error适用于标准回归，friedman_mse对小样本更鲁棒
        max_depth: 每棵树的最大深度，控制模型复杂度，越大越容易过拟合，None表示不限制深度
        min_samples_split: 内部节点再分裂所需的最小样本数，值越大模型越简单，防止过拟合
        min_samples_leaf: 叶节点最小样本数，值越大模型越平滑，对异常值更鲁棒
        min_weight_fraction_leaf: 叶节点最小加权样本比例，当样本权重重要时使用
        max_features: 最佳分裂考虑的特征数，sqrt适用于回归，1.0表示使用全部特征
        max_leaf_nodes: 最大叶节点数，控制树的复杂度，None表示不限制
        min_impurity_decrease: 节点分裂所需的最小不纯度减少量，防止过小分裂，抑制过拟合
        bootstrap: 是否使用自助采样法，True可防止过拟合但需要更大的n_estimators
        oob_score: 是否使用袋外样本评估模型性能，True用于实时性能监控
        n_jobs: 并行计算的CPU核心数，-1表示使用所有可用核心
        random_state: 随机种子，保证实验结果可复现
        verbose: 训练过程日志输出级别，0静默，1显示进度信息
        warm_start: 复用之前的拟合结果，True支持增量训练但可能降低泛化能力
        ccp_alpha: 成本复杂度剪枝参数，值越大剪枝越激进，用于控制过拟合
        max_samples: bootstrap采样时的样本数比例，减小可增加树间多样性
        monotonic_cst: 单调性约束，None表示无约束，特定业务需要单调性时使用
        """
        if not isinstance(checkpoint, Path):
            checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        self.checkpoint.mkdir(parents=True, exist_ok=True)
        self.n_trials = n_trials
        self.model_params = {
            "n_estimators": n_estimators,
            "criterion": criterion,
            "max_depth": max_depth,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf,
            "min_weight_fraction_leaf": min_weight_fraction_leaf,
            "max_features": max_features,
            "max_leaf_nodes": max_leaf_nodes,
            "min_impurity_decrease": min_impurity_decrease,
            "bootstrap": bootstrap,
            "oob_score": oob_score,
            "n_jobs": n_jobs,
            "random_state": random_state,
            "verbose": verbose,
            "warm_start": warm_start,
            "ccp_alpha": ccp_alpha,
            "max_samples": max_samples,
        }
        self._model = RandomForestRegressor(**self.model_params)
        self._fitted = False
        self._num_features = 0
        self._num_labels = 0
        self._task_type = ''

    @property
    def model_info(self):
        return {
            "is_fitted": self._fitted,
            "num_features": self._num_features,
            "num_labels": self._num_labels,
            "features": self.feature_names,
            "labels": self.label_names,
            "data_stats": self._data_stats,
            "task_type": self._task_type,
            "model": self._model,
            "model_hyparams": self.model_params
        }

    def tune_hyparams(self, x_train: np.ndarray, y_train: np.ndarray):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        def objective_func(trial):
            model_params = {
                "n_estimators": trial.suggest_int("n_estimators", 1, self.model_params["n_estimators"]),
                "criterion": self.model_params["criterion"],
                "max_depth": trial.suggest_int('max_depth', 10, 30),
                "min_samples_split": trial.suggest_int("min_samples_split", 5, 20),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                "min_weight_fraction_leaf": trial.suggest_float("min_weight_fraction_leaf", 0.0, 0.1),
                "max_features": trial.suggest_float("max_features", 0.3, 1.0),
                "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 50, 200),
                "min_impurity_decrease": trial.suggest_float("min_impurity_decrease", 0.0, 0.02),
                "n_jobs": self.model_params["n_jobs"],
                "random_state": self.model_params["random_state"],
                "verbose": self.model_params["verbose"],
                "warm_start": self.model_params["warm_start"],
                "ccp_alpha": trial.suggest_float("ccp_alpha", 0.0, 0.1)
            }
            if self.model_params["bootstrap"] == True:
                model_params.update({
                    "bootstrap": True,
                    "oob_score": False,
                    "max_samples": trial.suggest_float("max_samples", 0.0, 1.0)
                })
            else:
                model_params.update({
                    "bootstrap": False,
                    "oob_score": False,
                    "max_samples": None
                })

            scores = []
            for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                model = RandomForestRegressor(**model_params)
                model.fit(
                    train_data[0],
                    train_data[1]
                )
                pred = model.predict(val_data[0])
                score = mean_absolute_error(val_data[1], pred)
                scores.append(score)
                # break
            return np.mean(scores)
        study = create_study(direction="minimize", sampler=optuna.samplers.TPESampler())
        study.optimize(objective_func, n_trials=self.n_trials)
        params = study.best_params
        for k, v in self.model_params.items():
            if k not in params:
                params[k] = v
        return params
    
    
    def train(self, x_train: np.ndarray, y_train: np.ndarray, is_tune_hyparams: bool=False, is_cv: bool=False, is_save: bool=False, features: Optional[list[str]]=None, labels: Optional[list[str]]=None):
        features, labels = self._record_variable_names(x_train, y_train, features, labels)
        self._record_data_stats(x_train, y_train)
        if y_train.ndim == 1:
            y_train = y_train.reshape(-1, 1)
        if not self._fitted:
            self._num_features = 0
            self._num_labels = 0
            is_continue_train = False
        elif y_train.shape[-1] != self._num_labels:
            raise ValueError("The output dimensions do not match the trained model from checkpoints.")
        elif x_train.shape[-1] != self._num_features:
            raise ValueError("The input dimensions do not match the trained model from checkpoints.")
        else:
            print("Model have been trained. This process is continue train!")
            is_continue_train = True
        
        if is_tune_hyparams and not is_continue_train:
            model_params = self.tune_hyparams(x_train, y_train)
        else:
            model_params = self.model_params.copy()

        if is_cv:
            model_per_val = []
            score_per_val = []
            param_per_val = []
            for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                if not is_continue_train:
                    model = RandomForestRegressor(**model_params)
                else:
                    model = self._model
                model.fit(
                    train_data[0],
                    train_data[1]
                )
                pred = model.predict(val_data[0])
                score = mean_absolute_error(val_data[1], pred)

                model_per_val.append(model)
                score_per_val.append(score)
                param_per_val.append(model_params)
            self._model = model_per_val[np.array(score_per_val).argmin()]
            self.model_params = param_per_val[np.array(score_per_val).argmin()]
        else:
            if not is_continue_train:
                model = RandomForestRegressor(**model_params)
            else:
                model = self._model
            model.fit(
                x_train,
                y_train
            )
            self._model = model
            self.model_params = model_params
        self._task_type = 'multi_target_regression' if y_train.shape[1] > 1 else 'single_target_regression'
        self._num_features = x_train.shape[-1]
        self._num_labels = y_train.shape[-1]
        self._fitted = True
        if is_save:
            self.save_model()

    def evaluate(self, x_val: np.ndarray, y_val: np.ndarray, target_distinction :bool=False):
        if y_val.ndim == 1:
            y_val = y_val.reshape(-1, 1)
        if not self._fitted:
            raise RuntimeError("Model has not been trained.")
        if x_val.shape[-1] != self._num_features:
            raise ValueError("The input dimensions do not match the trained model.")
        if y_val.shape[-1] != self._num_labels:
            raise ValueError("The output dimensions do not match the trained model.")
        y_pred = self._model.predict(x_val)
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
        y_pred = self._model.predict(x_test)
        return y_pred
        
    def _clean_old_model(self, lifecycle: int=3600, type: Literal["joblib", "onnx"]="joblib"):
        cutoff = datetime.now() - timedelta(seconds=lifecycle)
        for file_p in self.checkpoint.rglob(f'*.{type}.????-??-??-??-??-??'):
            try:
                timestamp_str = file_p.name.rsplit(f'.{type}.', 1)[1]
                timestamp = datetime.strptime(timestamp_str, '%Y-%m-%d-%H-%M-%S')
                if file_p.name.startswith('rf') and timestamp < cutoff:
                    if file_p.is_dir():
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
            raise ValueError('Model files are supported only in "ONNX" and "Joblib" formats.')
        features, labels = self._variable_names_for_save(features, labels)
        if not model_path:
            timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
            model_path= self.checkpoint / Path(f'rf.{type}.{timestamp}')
        if type == "joblib":
            dump_joblib({**self.model_info, "features": features, "labels": labels,
                         "data_stats": self._data_stats_for_save(features, labels)}, model_path)
        else:
            with export_dir(model_path) as model_path:
                model_config_path = model_path / Path(f'model_config.json')
                model_config = {
                    "model_name": "randomforest",
                    "task_type": self._task_type,
                    "n_features": self._num_features,
                    "n_labels": self._num_labels,
                    "features": features,
                    "labels": labels,
                    "data_stats": self._data_stats_for_save(features, labels),
                    "combination": False,
                    "model": "rf.onnx"
                }
                initial_type =[
                    ('input', FloatTensorType([None, self._num_features]))
                ]
                mix_model_path = model_path / Path('rf.onnx')
                onx = convert_sklearn(self._model, initial_types=initial_type, name="rf")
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
        if isinstance(model_info, dict) and {"is_fitted", "num_features", "num_labels", "task_type", "model", "model_hyparams"}.issubset(model_info.keys()):
            self._fitted = model_info["is_fitted"]
            self._num_features = model_info["num_features"]
            self._num_labels = model_info["num_labels"]
            self._load_variable_names(model_info)
            self._load_data_stats(model_info)
            self._model = model_info["model"]
            self.model_params = model_info["model_hyparams"]
            self._task_type = model_info["task_type"]
        else:
            raise ValueError("Invalid model path; does not match the current model format")
        

class RandomForestCLS(ModelABC):

    # 续训等价于仅用新数据重新拟合，统计量直接采用新训练数据
    supports_continue_train: bool = False
    def __init__(
        self,
        checkpoint: str | Path = Path("checkpoints/classification/RF"),
        n_estimators: int=1000,
        criterion="log_loss",
        max_depth: int=20,
        min_samples_split: int=10,
        min_samples_leaf: int=3,
        min_weight_fraction_leaf: float=0.0,
        max_features: float=0.8,
        max_leaf_nodes: int=100,
        min_impurity_decrease: float=0.001,
        bootstrap: bool=True,
        oob_score: bool=True,
        n_jobs: int=-1,
        random_state: int=42,
        verbose: int=0,
        warm_start: bool=False,
        ccp_alpha: float=0.05,
        max_samples: Optional[float]=1.0,
        n_trials: int=200
    ):
        if not isinstance(checkpoint, Path):
            checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        self.checkpoint.mkdir(parents=True, exist_ok=True)
        self.n_trials = n_trials
        self.hyparams = {
            "n_estimators": n_estimators,
            "criterion": criterion,
            "max_depth": max_depth,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf,
            "min_weight_fraction_leaf": min_weight_fraction_leaf,
            "max_features": max_features,
            "max_leaf_nodes": max_leaf_nodes,
            "min_impurity_decrease": min_impurity_decrease,
            "bootstrap": bootstrap,
            "oob_score": oob_score,
            "n_jobs": n_jobs,
            "random_state": random_state,
            "verbose": verbose,
            "warm_start": warm_start,
            "ccp_alpha": ccp_alpha,
            "max_samples": max_samples,
        }
        self._models = []
        self._fitted = False
        self._num_features = 0
        self._num_labels = 0
        self._num_classes = []
        self._task_type = ''

    @property
    def model_info(self):
        return {
            "is_fitted": self._fitted,
            "num_features": self._num_features,
            "num_labels": self._num_labels,
            "features": self.feature_names,
            "labels": self.label_names,
            "data_stats": self._data_stats,
            "num_classes": self._num_classes,
            "task_type": self._task_type,
            "model_targets": [i["model"] for i in self._models] if self._fitted else [],
            "model_hyparams_targets": [i["hyparams"] for i in self._models] if self._fitted else []
        }

    @staticmethod
    def tune_one_target(x: np.ndarray, y: np.ndarray, target_id: int, hyparams: dict, n_trials: int=100):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        def objective_func(trial):
            model_params = {
                "n_estimators": trial.suggest_int("n_estimators", 1, hyparams["n_estimators"]),
                "criterion": hyparams["criterion"],
                "max_depth": trial.suggest_int('max_depth', 10, 30),
                "min_samples_split": trial.suggest_int("min_samples_split", 5, 20),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                "min_weight_fraction_leaf": trial.suggest_float("min_weight_fraction_leaf", 0.0, 0.1),
                "max_features": trial.suggest_float("max_features", 0.3, 1.0),
                "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 50, 200),
                "min_impurity_decrease": trial.suggest_float("min_impurity_decrease", 0.0, 0.02),
                "n_jobs": hyparams["n_jobs"],
                "random_state": hyparams["random_state"],
                "verbose": hyparams["verbose"],
                "warm_start": hyparams["warm_start"],
                "ccp_alpha": trial.suggest_float("ccp_alpha", 0.0, 0.1)
            }
            if hyparams["bootstrap"] == True:
                model_params.update({
                    "bootstrap": True,
                    "oob_score": False,
                    "max_samples": trial.suggest_float("max_samples", 0.0, 1.0)
                })
            else:
                model_params.update({
                    "bootstrap": False,
                    "oob_score": False,
                    "max_samples": None
                })

            scores = []
            for train_data, val_data in fold_out_cross_validation(x, y):
                model = RandomForestClassifier(**model_params)
                model.fit(
                    train_data[0],
                    train_data[1][:, target_id]
                )
                pred = model.predict(val_data[0])
                score = accuracy_score(val_data[1][:, target_id], pred)
                scores.append(score)
                # break
            return np.mean(scores)
        study = create_study(direction="maximize",sampler=optuna.samplers.TPESampler())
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

    def tune_hyparams_v2(self, x_train: np.ndarray, y_train: np.ndarray):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        def objective_func(trial):
            model_params = {
                "n_estimators": trial.suggest_int("n_estimators", 1, self.hyparams["n_estimators"]),
                "criterion": self.hyparams["criterion"],
                "max_depth": trial.suggest_int('max_depth', 10, 30),
                "min_samples_split": trial.suggest_int("min_samples_split", 5, 20),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                "min_weight_fraction_leaf": trial.suggest_float("min_weight_fraction_leaf", 0.0, 0.1),
                "max_features": trial.suggest_float("max_features", 0.3, 1.0),
                "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 50, 200),
                "min_impurity_decrease": trial.suggest_float("min_impurity_decrease", 0.0, 0.02),
                "n_jobs": self.hyparams["n_jobs"],
                "random_state": self.hyparams["random_state"],
                "verbose": self.hyparams["verbose"],
                "warm_start": self.hyparams["warm_start"],
                "ccp_alpha": trial.suggest_float("ccp_alpha", 0.0, 0.1)
            }
            if self.hyparams["bootstrap"] == True:
                model_params.update({
                    "bootstrap": True,
                    "oob_score": False,
                    "max_samples": trial.suggest_float("max_samples", 0.0, 1.0)
                })
            else:
                model_params.update({
                    "bootstrap": False,
                    "oob_score": False,
                    "max_samples": None
                })

            scores = []
            for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                model = RandomForestClassifier(**model_params)
                model.fit(
                    train_data[0],
                    train_data[1].squeeze(axis=1) if train_data[1].shape[1] == 1 else train_data[1]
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
        if not self._fitted:
            self._num_features = 0
            self._num_labels = 0
            is_continue_train = False
        elif y_train.shape[-1] != self._num_labels:
            raise ValueError("The output dimensions do not match the trained model from checkpoints.")
        elif x_train.shape[-1] != self._num_features:
            raise ValueError("The input dimensions do not match the trained model from checkpoints.")
        else:
            print("Model have been trained. This process is continue train!")
            is_continue_train = True

        if not is_continue_train:
            task_type = self.guess_task_type(y_train)
        else:
            task_type = self._task_type
        print(task_type)

        cur_num_labels = y_train.shape[1]
        cur_num_classes = [len(np.unique(y_train[:,i])) for i in range(cur_num_labels)]
        
        if is_tune_hyparams and not is_continue_train:
            map_hyparams = self.tune_hyparams(x_train, y_train) if task_type == 'multi_label_multi_classification' else {0: self.tune_hyparams_v2(x_train, y_train)}
        else:
            map_hyparams = {i:self.hyparams.copy() for i in range(y_train.shape[1])}

        if task_type == 'multi_label_multi_classification':
            if is_cv:
                model_per_val = []
                score_per_val = []
                for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                    new_models = []
                    for target_idx in range(y_train.shape[1]):
                        if not is_continue_train:
                            model = RandomForestClassifier(**map_hyparams[target_idx])
                        else:
                            model = self._models[target_idx]["model"]
                        model.fit(
                            train_data[0],
                            train_data[1][:, target_idx]
                        )
                        new_models.append({"hyparams": map_hyparams[target_idx], "model": model})
                    list_pred = [target_model["model"].predict(val_data[0]) for target_model in new_models]
                    y_pred = np.stack(list_pred, axis=1)
                    score = accuracy_score(val_data[1], y_pred)
                    model_per_val.append(new_models)
                    score_per_val.append(score)
                self._models = model_per_val[np.array(score_per_val).argmax()]
            else:
                new_models = []
                for target_idx in range(y_train.shape[1]):
                    if not is_continue_train:
                        model = RandomForestClassifier(**map_hyparams[target_idx])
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
                        model = RandomForestClassifier(**map_hyparams[0])
                    else:
                        model = self._models[0]["model"]
                    model.fit(
                        train_data[0],
                        train_data[1].squeeze(axis=1) if train_data[1].shape[1] == 1 else train_data[1]
                    )
                    pred = model.predict(val_data[0])
                    score = accuracy_score(val_data[1], pred)
                    model_per_val.append({"hyparams": map_hyparams[0], "model": model})
                    score_per_val.append(score)
                self._models = [model_per_val[np.array(score_per_val).argmax()]]
            else:
                if not is_continue_train:
                    model = RandomForestClassifier(**map_hyparams[0])
                else:
                    model = self._models[0]["model"]
                model.fit(
                    x_train,
                    y_train.squeeze(axis=1) if y_train.shape[1] == 1 else y_train
                )
                self._models = [{"hyparams": map_hyparams[0], "model": model}]
        self._task_type = task_type
        self._num_features = x_train.shape[1]
        self._num_labels = y_train.shape[1]
        self._num_classes = cur_num_classes
        self._fitted = True
        if is_save:
            self.save_model()

    def evaluate(self, x_val: np.ndarray, y_val: np.ndarray, target_distinction :bool=False):
        if y_val.ndim == 1:
            y_val = y_val.reshape(-1, 1)
        if not self._fitted:
            raise RuntimeError("Model has not been trained.")
        if x_val.shape[-1] != self._num_features:
            raise ValueError("The input dimensions do not match the trained model.")
        if y_val.shape[-1] != self._num_labels:
            raise ValueError("The output dimensions do not match the trained model.")
        if self._task_type == 'multi_label_multi_classification':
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
        if self._task_type == 'multi_label_multi_classification':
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
                if file_p.name.startswith('rf') and timestamp < cutoff:
                    if file_p.is_dir():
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
            raise ValueError('Model files are supported only in "ONNX" and "Joblib" formats.')
        features, labels = self._variable_names_for_save(features, labels)
        if not model_path:
            timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
            model_path= self.checkpoint / Path(f'rf.{type}.{timestamp}')
        if type == "joblib":
            dump_joblib({**self.model_info, "features": features, "labels": labels,
                         "data_stats": self._data_stats_for_save(features, labels)}, model_path)
        else:
            with export_dir(model_path) as model_path:
                model_config_path = model_path / Path(f'model_config.json')
                model_config = {
                    "model_name": "randomforest",
                    "task_type": self._task_type,
                    "n_features": self._num_features,
                    "n_labels": self._num_labels,
                    "features": features,
                    "labels": labels,
                    "data_stats": self._data_stats_for_save(features, labels),
                    "n_classes": self._num_classes,
                    "combination": True if self._task_type == 'multi_label_multi_classification' else False
                }
                onnx_target_stems = onnx_model_stems("rf", labels)
                if model_config['combination']:
                    model_config['models'] = [f"{stem}.onnx" for stem in onnx_target_stems]
                else:
                    model_config['model'] = "rf.onnx"
                initial_type =[
                    ('input', FloatTensorType([None, self._num_features]))
                ]
                if self._task_type == 'multi_label_multi_classification':
                    for target_id in range(self._num_labels):
                        onx = convert_sklearn(self._models[target_id]['model'], initial_types=initial_type, name=onnx_target_stems[target_id])
                        target_model_path = model_path / Path(f'{onnx_target_stems[target_id]}.onnx')
                        with open(target_model_path, "wb") as f:
                            f.write(onx.SerializeToString())
                else:
                    mix_model_path = model_path / Path('rf.onnx')
                    onx = convert_sklearn(self._models[0]['model'], initial_types=initial_type, name="rf")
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
        if isinstance(model_info, dict) and {"is_fitted", "num_features", "num_labels", "task_type", "num_classes", "model_targets", "model_hyparams_targets"}.issubset(model_info.keys()):
            self._fitted = model_info["is_fitted"]
            self._num_features = model_info["num_features"]
            self._num_labels = model_info["num_labels"]
            self._load_variable_names(model_info)
            self._load_data_stats(model_info)
            self._models = [{"hyparams": i, "model": j} for i, j in zip(model_info["model_hyparams_targets"], model_info["model_targets"])]
            self._num_classes = model_info["num_classes"]
            self._task_type = model_info["task_type"]
        else:
            raise ValueError("Invalid model path; does not match the current model format")
        
        