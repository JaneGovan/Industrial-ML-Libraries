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
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.gaussian_process import GaussianProcessRegressor, GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel, Matern, RationalQuadratic, ExpSineSquared
import copy
import optuna
from optuna import create_study
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np


class GPRModel(ModelABC):

    # 续训等价于仅用新数据重新拟合，统计量直接采用新训练数据
    supports_continue_train: bool = False
    def __init__(
        self,
        checkpoint: str | Path=Path("checkpoints/regression/GPR"),
        kernel_type: Literal["RBF", "Matern", "WhiteKernel", "RationalQuadratic", "ExpSineSquared"]="WhiteKernel",
        kernel=None,
        alpha=1e-10,
        optimizer: str="fmin_l_bfgs_b",
        n_restarts_optimizer: int=0,
        normalize_y: bool=True,
        copy_X_train: bool=True,
        random_state: int=42,
        n_trials: int=200
    ):
        """
        初始化的参数
        kernel: 核函数，默认使用 C(1.0) * RBF，参数均有边界约束
        alpha: 观测噪声方差（加到核矩阵对角线上，数值稳定性用）
        optimizer: 优化方法，默认使用 'fmin_l_bfgs_b' 算法进行超参数优化
        n_restarts_optimizer: 核超参数优化的重启动次数，避免局部最优
        normalize_y: 是否对目标值做零均值归一化
        copy_X_train: 是否复制训练数据，影响内存占用
        random_state: 随机种子，保证可复现性
        """
        if isinstance(checkpoint, str):
            checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        self.checkpoint.mkdir(parents=True, exist_ok=True)
        self.n_trials = n_trials
        if kernel is None:
            if kernel_type == "RBF":
                self.kernel = C(1.0, constant_value_bounds=(1e-3,1e3)) * RBF(1.0, length_scale_bounds=(1e-3,1e3))
            elif kernel_type == "Matern":
                self.kernel = C(1.0, constant_value_bounds=(1e-3,1e3)) * Matern(1.0, length_scale_bounds=(1e-3,1e3), nu=2.5)
            elif kernel_type == "WhiteKernel":
                self.kernel = C(1.0, constant_value_bounds=(1e-3,1e3)) * RBF(1.0, length_scale_bounds=(1e-3,1e3)) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6,1))
            elif kernel_type == "RationalQuadratic":
                self.kernel = C(1.0, constant_value_bounds=(1e-3,1e3)) * RationalQuadratic(length_scale=1.0, alpha=1.0, length_scale_bounds=(1e-3,1e3), alpha_bounds=(1e-3,1e3))
            elif kernel_type == "ExpSineSquared":
                self.kernel = C(1.0, constant_value_bounds=(1e-3,1e3)) * ExpSineSquared(length_scale=1.0, periodicity=1.0, length_scale_bounds=(1e-3,1e3), periodicity_bounds=(1e-2,1e2))
            else:
                raise ValueError('The specified value for `kernel_type` is not in the set ["RBF", "Matern", "WhiteKernel", "RationalQuadratic", "ExpSineSquared"].')
        else:
            self.kernel = kernel

        self.model_params = {
            "kernel": self.kernel,
            "alpha": alpha,
            "optimizer":optimizer,
            "n_restarts_optimizer": n_restarts_optimizer,
            "normalize_y": normalize_y,
            "copy_X_train": copy_X_train,
            "random_state": random_state,
        }

        self._model = GaussianProcessRegressor(
            kernel=kernel,
            alpha=alpha,
            normalize_y=normalize_y,
            n_restarts_optimizer=n_restarts_optimizer,
            random_state=random_state,
        )
        self._fitted = False
        self._num_features = 0
        self._num_labels = 0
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
            "model": self._model,
            "model_hyparams": self.model_params
        }
    
    def tune_hyparams(self, x_train: np.ndarray, y_train: np.ndarray):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        def objective_func(trial):
            model_params = {
                "kernel": self.model_params["kernel"],
                "alpha": trial.suggest_float('alpha', 1e-6, 1e-1),
                "optimizer": self.model_params["optimizer"],
                "n_restarts_optimizer": trial.suggest_int('n_restarts_optimizer', 1, 5),
                "normalize_y": self.model_params["normalize_y"],
                "copy_X_train": self.model_params["copy_X_train"],
                "random_state": self.model_params["random_state"],
            }

            scores = []
            for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                model = GaussianProcessRegressor(**model_params)
                model.fit(
                    train_data[0],
                    train_data[1]
                )
                y_pred= model.predict(val_data[0])
                score = mean_absolute_error(val_data[1], y_pred)
                scores.append(score)
                break
            return np.mean(scores)
        study = create_study(direction="minimize",sampler=optuna.samplers.TPESampler())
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
            is_continue_train = True
        
        if is_tune_hyparams and not is_continue_train:
            model_params = self.tune_hyparams(x_train, y_train)
        else:
            model_params = self.model_params.copy()

        if is_cv:
            model_per_val = []
            score_per_val = []
            for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                if not is_continue_train:
                    model = GaussianProcessRegressor(**model_params)
                else:
                    model = self._model
                model.fit(train_data[0], train_data[1])
                y_pred= model.predict(val_data[0])
                score = mean_absolute_error(val_data[1], y_pred)
                model_per_val.append(model)
                score_per_val.append(score)
            self._model = model_per_val[np.array(score_per_val).argmin()]
        else:
            if not is_continue_train:
                model = GaussianProcessRegressor(**model_params)
            else:
                model = self._model
            model.fit(x_train, y_train)
            self._model = model
        self._task_type = 'multi_target_regression' if y_train.shape[1] > 1 else 'single_target_regression'
        self.model_params = model_params
        self._num_features = x_train.shape[-1]
        self._num_labels = y_train.shape[-1]
        self._fitted = True
        if is_save:
            self.save_model()


    def evaluate(self, x_val: np.ndarray, y_val: np.ndarray, target_distinction :bool= False):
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
    
    def predict(self, x_test: np.ndarray, return_std: bool=False, return_cov: bool=False):
        if not self._fitted:
            raise RuntimeError("Model has not been trained.")
        if x_test.shape[-1] != self._num_features:
            raise ValueError("The input dimensions do not match the trained model.")
        self._warn_input_range(x_test)
        y_pred = self._model.predict(x_test, return_std=return_std, return_cov=return_cov)
        return y_pred

    def _clean_old_model(self, lifecycle: int=3600, type: Literal["joblib", "onnx"]="joblib"):
        cutoff = datetime.now() - timedelta(seconds=lifecycle)
        for file_p in self.checkpoint.rglob(f'*.{type}.????-??-??-??-??-??'):
            try:
                timestamp_str = file_p.name.rsplit(f'.{type}.', 1)[1]
                timestamp = datetime.strptime(timestamp_str, '%Y-%m-%d-%H-%M-%S')
                if file_p.name.startswith('gpr') and timestamp < cutoff:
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
            model_path= self.checkpoint / Path(f'gpr.{type}.{timestamp}')
        if type == "joblib":
            dump_joblib({**self.model_info, "features": features, "labels": labels,
                         "data_stats": self._data_stats_for_save(features, labels)}, model_path)
        else:
            with export_dir(model_path) as model_path:
                model_config_path = model_path / Path(f'model_config.json')
                model_config = {
                    "model_name": "GPR",
                    "task_type": self._task_type,
                    "n_features": self._num_features,
                    "n_labels": self._num_labels,
                    "features": features,
                    "labels": labels,
                    "data_stats": self._data_stats_for_save(features, labels),
                    "combination": False,
                    "model": "gpr.onnx"
                }
                initial_type =[
                    ('input', FloatTensorType([None, self._num_features]))
                ]
                mix_model_path = model_path / Path('gpr.onnx')
                onx = convert_sklearn(self._model, initial_types=initial_type, name="gpr")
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


class GPCModel(ModelABC):

    # 续训等价于仅用新数据重新拟合，统计量直接采用新训练数据
    supports_continue_train: bool = False
    def __init__(
        self,
        checkpoint: str | Path = Path("checkpoints/classification/GPC"),
        kernel_type: Literal["RBF", "Matern", "WhiteKernel", "RationalQuadratic", "ExpSineSquared"]="WhiteKernel",
        kernel=None,
        optimizer: str="fmin_l_bfgs_b",
        max_iter_predict=100,
        warm_start=False,
        n_restarts_optimizer: int=0,
        copy_X_train: bool=True,
        random_state: int=42,
        n_jobs: Optional[int]=None,
        n_trials: int=200
    ):
        if not isinstance(checkpoint, Path):
            checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        self.checkpoint.mkdir(parents=True, exist_ok=True)
        self.n_trials = n_trials
        if kernel is None:
            if kernel_type == "RBF":
                self.kernel = C(1.0, constant_value_bounds=(1e-3,1e3)) * RBF(1.0, length_scale_bounds=(1e-3,1e3))
            elif kernel_type == "Matern":
                self.kernel = C(1.0, constant_value_bounds=(1e-3,1e3)) * Matern(1.0, length_scale_bounds=(1e-3,1e3), nu=2.5)
            elif kernel_type == "WhiteKernel":
                self.kernel = C(1.0, constant_value_bounds=(1e-3,1e3)) * RBF(1.0, length_scale_bounds=(1e-3,1e3)) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-3,1e1))
            elif kernel_type == "RationalQuadratic":
                self.kernel = C(1.0, constant_value_bounds=(1e-3,1e3)) * RationalQuadratic(length_scale=1.0, alpha=1.0, length_scale_bounds=(1e-3,1e3), alpha_bounds=(1e-3,1e3))
            elif kernel_type == "ExpSineSquared":
                self.kernel = C(1.0, constant_value_bounds=(1e-3,1e3)) * ExpSineSquared(length_scale=1.0, periodicity=1.0, length_scale_bounds=(1e-3,1e3), periodicity_bounds=(1e-2,1e2))
            else:
                raise ValueError('The specified value for `kernel_type` is not in the set ["RBF", "Matern", "WhiteKernel", "RationalQuadratic", "ExpSineSquared"].')
        else:
            self.kernel = kernel

        self.hyparams = {
            "kernel": self.kernel,
            "max_iter_predict": max_iter_predict,
            "n_jobs": n_jobs,
            "warm_start": warm_start,
            "optimizer":optimizer,
            "n_restarts_optimizer": n_restarts_optimizer,
            "copy_X_train": copy_X_train,
            "random_state": random_state,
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
                "kernel": hyparams["kernel"],
                "max_iter_predict": trial.suggest_int('max_iter_predict', 100, 500),
                "warm_start": hyparams["warm_start"],
                "n_jobs": hyparams["n_jobs"],
                "optimizer": hyparams["optimizer"],
                "n_restarts_optimizer": trial.suggest_int('n_restarts_optimizer', 1, 5),
                "copy_X_train": hyparams["copy_X_train"],
                "random_state": hyparams["random_state"],
            }

            scores = []
            for train_data, val_data in fold_out_cross_validation(x, y):
                model = GaussianProcessClassifier(**model_params)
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
                "kernel": self.hyparams["kernel"],
                "max_iter_predict": trial.suggest_int('max_iter_predict', 100, 500),
                "warm_start": self.hyparams["warm_start"],
                "n_jobs": self.hyparams["n_jobs"],
                "optimizer": self.hyparams["optimizer"],
                "optimizer": self.hyparams["optimizer"],
                "n_restarts_optimizer": trial.suggest_int('n_restarts_optimizer', 1, 5),
                "copy_X_train": self.hyparams["copy_X_train"],
                "random_state": self.hyparams["random_state"],
            }

            scores = []
            for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                model = GaussianProcessClassifier(**model_params)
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
            map_hyparams = self.tune_hyparams(x_train, y_train) if task_type in {'multi_label_multi_classification', 'multi_label_binary_classification'} else {0: self.tune_hyparams_v2(x_train, y_train)}
        else:
            map_hyparams = {i:self.hyparams.copy() for i in range(y_train.shape[1])}

        if task_type in {'multi_label_multi_classification', 'multi_label_binary_classification'}:
            if is_cv:
                model_per_val = []
                score_per_val = []
                for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                    new_models = []
                    for target_idx in range(y_train.shape[1]):
                        if not is_continue_train:
                            model = GaussianProcessClassifier(**map_hyparams[target_idx])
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
                        model = GaussianProcessClassifier(**map_hyparams[target_idx])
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
                        model = GaussianProcessClassifier(**map_hyparams[0])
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
                    model = GaussianProcessClassifier(**map_hyparams[0])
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
                if file_p.name.startswith('gpc') and timestamp < cutoff:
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
            model_path= self.checkpoint / Path(f'gpc.{type}.{timestamp}')
        if type == "joblib":
            dump_joblib({**self.model_info, "features": features, "labels": labels,
                         "data_stats": self._data_stats_for_save(features, labels)}, model_path)
        else:
            if self._task_type not in {'binary_classification', 'multi_label_binary_classification'}:
                raise NotImplementedError(f'Only binary classification is iplemented; {self._task_type} is not supported for conversion to ONNX.')
            with export_dir(model_path) as model_path:
                model_config_path = model_path / Path(f'model_config.json')
                model_config = {
                    "model_name": "GPC",
                    "task_type": self._task_type,
                    "n_features": self._num_features,
                    "n_labels": self._num_labels,
                    "features": features,
                    "labels": labels,
                    "data_stats": self._data_stats_for_save(features, labels),
                    "n_classes": self._num_classes,
                    "combination": True if self._task_type in {'multi_label_multi_classification', 'multi_label_binary_classification'} else False
                }
                onnx_target_stems = onnx_model_stems("gpc", labels)
                if model_config['combination']:
                    model_config['models'] = [f"{stem}.onnx" for stem in onnx_target_stems]
                else:
                    model_config['model'] = "gpc.onnx"
                initial_type =[
                    ('input', FloatTensorType([None, self._num_features]))
                ]
                if self._task_type in {'multi_label_multi_classification', 'multi_label_binary_classification'}:
                    for target_id in range(self._num_labels):
                        onx = convert_sklearn(self._models[target_id]['model'], initial_types=initial_type, name=onnx_target_stems[target_id])
                        target_model_path = model_path / Path(f'{onnx_target_stems[target_id]}.onnx')
                        with open(target_model_path, "wb") as f:
                            f.write(onx.SerializeToString())
                else:
                    mix_model_path = model_path / Path('gpc.onnx')
                    onx = convert_sklearn(self._models[0]['model'], initial_types=initial_type, name="gpc")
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

    
