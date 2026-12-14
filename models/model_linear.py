"""
Linear Regression/Ridge Regression/Lasso/Elastic Net/Logistic Regression
""" 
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
from sklearn.linear_model import LinearRegression, LogisticRegression, BayesianRidge, RidgeClassifier, Ridge, ElasticNet
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import copy
import optuna
from optuna import create_study
import numpy as np



class LinearRegressionModel(ModelABC):

    # 续训等价于仅用新数据重新拟合，统计量直接采用新训练数据
    supports_continue_train: bool = False
    def __init__(
        self,
        checkpoint: str | Path = Path("checkpoints/regression/Linear"),
        fit_intercept: bool=True,
        copy_X: bool=True,
        tol: float=1e-06,
        n_jobs: int=-1,
        positive: bool=True,
        n_trials: int=500,
    ):
        """
        # 初始化参数
        fit_intercept: 是否拟合截距项，True表示计算截距，False假设数据已中心化，默认True
        copy_X: 是否复制输入数据X，True防止覆盖原数据，False可节省内存但可能修改原数组
        tol: 求解器的收敛容差，值越小精度越高但计算时间可能增加，默认1e-06
        n_jobs: 并行计算的核心数，-1表示使用所有CPU核心，用于多目标回归加速
        positive: 是否强制系数非负，True适用于物理量必须为正的场景，仅支持稠密矩阵
        """
        if not isinstance(checkpoint, Path):
            checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        self.checkpoint.mkdir(parents=True, exist_ok=True)
        self.n_trials = n_trials
        self.model_params = {
            "fit_intercept": fit_intercept,
            "copy_X": copy_X,
            "tol": tol,
            "positive": positive,
            "n_jobs": n_jobs,
        }
        self._model = LinearRegression(**self.model_params)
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
                "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False]),
                "copy_X": self.model_params["copy_X"],
                "tol": trial.suggest_float("tol", 1e-5, 1e-3, log=True),
                "positive": trial.suggest_categorical("fit_intercept", [True, False]),
                "n_jobs": self.model_params["n_jobs"]
            }

            scores = []
            for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                model = LinearRegression(**model_params)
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
                    model = LinearRegression(**model_params)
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
                model = LinearRegression(**model_params)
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
                if file_p.name.startswith('linear') and timestamp < cutoff:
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
            model_path= self.checkpoint / Path(f'linear.{type}.{timestamp}')
        if type == "joblib":
            dump_joblib({**self.model_info, "features": features, "labels": labels,
                         "data_stats": self._data_stats_for_save(features, labels)}, model_path)
        else:
            with export_dir(model_path) as model_path:
                model_config_path = model_path / Path(f'model_config.json')
                model_config = {
                    "model_name": "LinearRegression",
                    "task_type": self._task_type,
                    "n_features": self._num_features,
                    "n_labels": self._num_labels,
                    "features": features,
                    "labels": labels,
                    "data_stats": self._data_stats_for_save(features, labels),
                    "combination": False,
                    "model": "linear.onnx"
                }
                initial_type =[
                    ('input', FloatTensorType([None, self._num_features]))
                ]
                mix_model_path = model_path / Path('linear.onnx')
                onx = convert_sklearn(self._model, initial_types=initial_type, name="linear")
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


class LogisticRegressionModel(ModelABC):

    # 续训等价于仅用新数据重新拟合，统计量直接采用新训练数据
    supports_continue_train: bool = False
    def __init__(
        self,
        checkpoint: str | Path=Path("checkpoints/classification/Logistic"),
        C: float=1.0,
        l1_ratio: float=0.0,
        dual: bool=False,
        tol: float=1e-4,
        fit_intercept: bool=True,
        intercept_scaling: int=1,
        random_state: int=42,
        solver: Literal["lbfgs", "liblinear", "newton-cg", "newton-cholesky", "sag", "saga"]="lbfgs",
        max_iter: int=100,
        verbose: int=0,
        warm_start: bool=False,
        n_jobs: Optional[int]=None,
        n_trials: int=200
    ):
        """
        # 参数注释
        l1_ratio: Elastic-Net混合比例，0.0=纯L2，1.0=纯L1，0-1之间=ElasticNet，需配合solver='saga'或'liblinear'使用，默认0.0
        C: 正则化强度的倒数，值越小正则化越强（模型越简单），值越大正则化越弱（模型越复杂），默认1.0
        solver: 优化求解器，'lbfgs'支持L2默认最快，'liblinear'支持L1/L2适合小数据，'saga'支持L1/L2/ElasticNet适合大数据，默认'lbfgs'
        max_iter: 求解器收敛的最大迭代次数，出现ConvergenceWarning时建议增大至500或1000，默认100
        tol: 求解器的收敛容差，值越小精度越高但计算时间可能增加，默认1e-04
        fit_intercept: 是否拟合截距项，True表示计算截距，False假设数据已中心化，默认True
        class_weight: 处理类别不平衡，None表示不调整，'balanced'自动根据类别频率反比加权，默认None
        random_state: 随机数种子，用于sag/saga/liblinear求解器保证结果可复现，默认None
        n_jobs: 并行计算的核心数，-1表示使用所有CPU核心，用于加速交叉验证或批量预测，默认None
        verbose: 输出日志的详细程度，0不输出，1及以上显示收敛信息，调试时可设为1，默认0
        warm_start: 是否复用上一次拟合的解，True适用于手动调整参数时，False从头训练，默认False
        dual: 对偶形式求解，仅liblinear+L2有效，样本数>特征数时用True更快，默认False
        intercept_scaling: 截距缩放因子，仅liblinear+fit_intercept=True时有效，用于控制截距的正则化强度，默认1
        """
        if not isinstance(checkpoint, Path):
            checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        self.checkpoint.mkdir(parents=True, exist_ok=True)
        self.n_trials = n_trials
        self.hyparams = {
            "C": C,
            "l1_ratio": l1_ratio,
            "dual": dual,
            "tol": tol,
            "fit_intercept": fit_intercept,
            "intercept_scaling": intercept_scaling,
            "random_state": random_state,
            "solver": solver,
            "max_iter": max_iter,
            "verbose": verbose,
            "warm_start": warm_start,
            "n_jobs": n_jobs,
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
    def tune_one_target(x: np.ndarray, y: np.ndarray, target_id: int, hyparams: dict, n_trials: int=100):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        def objective_func(trial):
            l1_ratio = trial.suggest_float("l1_ratio", 0.0, 1.0)
            if l1_ratio == 0.0:
                # 纯 L2 正则化
                solver_choices = ["lbfgs", "liblinear", "saga", "sag", "newton-cg"]
            elif l1_ratio == 1.0:
                # 纯 L1 正则化
                solver_choices = ["liblinear", "saga"]
            else:
                # Elastic-Net 正则化
                solver_choices = ["saga"]
            solver = trial.suggest_categorical("solver", solver_choices)

            model_params = {
                "C": trial.suggest_float("C", 1e-4, 1e3, log=True),
                "l1_ratio": l1_ratio,
                "dual": hyparams["dual"],
                "tol": trial.suggest_float("tol", 1e-5, 1e-3, log=True),
                "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False]),
                "intercept_scaling": hyparams["intercept_scaling"],
                "random_state": hyparams["random_state"],
                "solver": solver,
                "max_iter": trial.suggest_int("max_iter", 1000, 5000, step=10),
                "verbose": hyparams["verbose"],
                "warm_start": hyparams["warm_start"],
                "n_jobs": hyparams["n_jobs"],
            }
            
            scores = []
            for train_data, val_data in fold_out_cross_validation(x, y):
                model = LogisticRegression(**model_params)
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
            l1_ratio = trial.suggest_float("l1_ratio", 0.0, 1.0)
            if l1_ratio == 0.0:
                # 纯 L2 正则化
                solver_choices = ["lbfgs", "liblinear", "saga", "sag", "newton-cg"]
            elif l1_ratio == 1.0:
                # 纯 L1 正则化
                solver_choices = ["liblinear", "saga"]
            else:
                # Elastic-Net 正则化
                solver_choices = ["saga"]
            solver = trial.suggest_categorical("solver", solver_choices)

            model_params = {
                "C": trial.suggest_float("C", 1e-4, 1e3, log=True),
                "l1_ratio": l1_ratio,
                "dual": self.hyparams["dual"],
                "tol": trial.suggest_float("tol", 1e-5, 1e-3, log=True),
                "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False]),
                "intercept_scaling": self.hyparams["intercept_scaling"],
                "random_state": self.hyparams["random_state"],
                "solver": solver,
                "max_iter": trial.suggest_int("max_iter", 1000, 5000, step=10),
                "verbose": self.hyparams["verbose"],
                "warm_start": self.hyparams["warm_start"],
                "n_jobs": self.hyparams["n_jobs"],
            }

            scores = []
            for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                model = LogisticRegression(**model_params)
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
            map_hyparams = self.tune_hyparams(x_train, y_train) if task_type in {'multi_label_multi_classification', 'multi_label_binary_classification'} else {0: self.tune_hyparams_v2(x_train, y_train)}
        else:
            map_hyparams = {i:self.hyparams.copy() for i in range(y_train.shape[1])}

        if task_type in {'multi_label_multi_classification', 'multi_label_binary_classification'}:
            if is_cv:
                model_per_val = []
                score_per_val = []
                for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                    new_models = []
                    for target_idx in range(y_train.shape[-1]):
                        if not is_continue_train:
                            model = LogisticRegression(**map_hyparams[target_idx])
                        else:
                            model = self._models[target_idx]["model"]
                        model.fit(
                            train_data[0],
                            train_data[1][:, target_idx]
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
                        model = LogisticRegression(**map_hyparams[target_idx])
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
                        model = LogisticRegression(**map_hyparams[0])
                    else:
                        model = self._models[0]['model']
                    model.fit(
                        train_data[0],
                        train_data[1].squeeze(axis=1) if train_data[1].shape[1] == 1 else train_data[1]
                    )
                    y_pred = model.predict(val_data[0])
                    score = accuracy_score(val_data[1], y_pred)
                    model_per_val.append({"hyparams": map_hyparams[0], "model": model})
                    score_per_val.append(score)
                self._models = [model_per_val[np.array(score_per_val).argmax()]]
            else:
                if not is_continue_train:
                    model = LogisticRegression(**map_hyparams[0])
                else:
                    model = self._models[0]["model"]
                model.fit(
                    x_train,
                    y_train.squeeze(axis=1) if y_train.shape[1] == 1 else y_train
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
                if file_p.name.startswith('logistic') and timestamp < cutoff:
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
            model_path= self.checkpoint / Path(f'logistic.{type}.{timestamp}')
        if type == "joblib":
            dump_joblib({**self.model_info, "features": features, "labels": labels,
                         "data_stats": self._data_stats_for_save(features, labels)}, model_path)
        else:
            with export_dir(model_path) as model_path:
                model_config_path = model_path / Path(f'model_config.json')
                model_config = {
                    "model_name": "LogisticRegression",
                    "task_type": self._task_type,
                    "n_features": self._num_features,
                    "n_labels": self._num_labels,
                    "features": features,
                    "labels": labels,
                    "data_stats": self._data_stats_for_save(features, labels),
                    "n_classes": self._num_classes,
                    "combination": True if self._task_type in {'multi_label_multi_classification', 'multi_label_binary_classification'} else False
                }
                onnx_target_stems = onnx_model_stems("logistic", labels)
                if model_config['combination']:
                    model_config['models'] = [f"{stem}.onnx" for stem in onnx_target_stems]
                else:
                    model_config['model'] = "logistic.onnx"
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
                    mix_model_path = model_path / Path('logistic.onnx')
                    onx = convert_sklearn(self._models[0]['model'], initial_types=initial_type, name="logistic")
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


class RidgeREG(ModelABC):

    # 续训等价于仅用新数据重新拟合，统计量直接采用新训练数据
    supports_continue_train: bool = False
    def __init__(
        self,
        checkpoint: str | Path = Path("checkpoints/regression/Ridge"),
        alpha: float=1.0,
        fit_intercept: bool=True,
        copy_X: bool=True,
        max_iter: Optional[int]=None,
        tol: float=1e-5,
        solver: Literal['auto', 'cholesky', 'svd', 'lsqr', 'sparse_cg', 'sag', 'saga', 'lbfgs']='auto',
        positive: bool=False,
        random_state: int=42,
        n_trials: int=500,
    ):
        """
        # 初始化参数
        alpha: L2正则化强度，控制系数收缩程度，值越大过拟合风险越低，默认1.0
        fit_intercept: 是否拟合截距项，True表示计算截距，False假设数据已中心化，默认True
        copy_X: 是否复制输入数据X，True防止覆盖原数据，False可节省内存，默认True
        max_iter: 迭代求解器的最大迭代次数，对部分求解器（如lbfgs）有效，None表示不限制
        tol: 求解器收敛容差，值越小精度越高但计算时间可能增加，默认0.0001
        solver: 求解器类型（auto/cholesky/svd/lsqr/sparse_cg/sag/saga/lbfgs），auto自动选择，默认'auto'
        positive: 是否强制系数非负，True适用于物理量必须为正的场景，默认False
        random_state: 随机种子，仅对随机求解器（如sag/saga）有效，保证结果可复现，默认None
        """
        if not isinstance(checkpoint, Path):
            checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        self.checkpoint.mkdir(parents=True, exist_ok=True)
        self.n_trials = n_trials
        self.model_params = {
            "alpha": alpha,
            "fit_intercept": fit_intercept,
            "copy_X": copy_X,
            "max_iter": max_iter,
            "tol": tol,
            "solver": solver,
            "positive": positive,
            "random_state": random_state
        }
        if positive == False and solver == 'lbfgs':
            self.model_params["positive"] = True
        if positive == True and solver in {'cholesky', 'svd', 'lsqr', 'sparse_cg', 'sag', 'saga'}:
            self.model_params["positive"] = False
        self._model = Ridge(**self.model_params)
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
                "alpha": trial.suggest_float("alpha", 1e-3, 1e5, log=True),
                "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False]),
                "copy_X": self.model_params["copy_X"],
                "max_iter": trial.suggest_int("max_iter", 1000, 5000, step=10),
                "tol": trial.suggest_float("tol", 1e-5, 1e-3, log=True),
                "solver": trial.suggest_categorical("solver", ['cholesky', 'svd', 'lsqr', 'sparse_cg', 'sag', 'saga', 'lbfgs']),
                "positive": trial.suggest_categorical("positive", [True, False]),
                "random_state": self.model_params["random_state"]
            }
            if model_params["positive"] == False and model_params["solver"] == 'lbfgs':
                model_params["positive"] = True
            if model_params["positive"] == True and model_params["solver"] in {'cholesky', 'svd', 'lsqr', 'sparse_cg', 'sag', 'saga'}:
                model_params["positive"] = False

            scores = []
            for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                model = Ridge(**model_params)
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
        if params["positive"] == False and params["solver"] == 'lbfgs':
            params["positive"] = True
        if params["positive"] == True and params["solver"] in {'cholesky', 'svd', 'lsqr', 'sparse_cg', 'sag', 'saga'}:
            params["positive"] = False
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
                    model = Ridge(**model_params)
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
                model = Ridge(**model_params)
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
                if file_p.name.startswith('ridge') and timestamp < cutoff:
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
            model_path= self.checkpoint / Path(f'ridge.{type}.{timestamp}')
        if type == "joblib":
            dump_joblib({**self.model_info, "features": features, "labels": labels,
                         "data_stats": self._data_stats_for_save(features, labels)}, model_path)
        else:
            with export_dir(model_path) as model_path:
                model_config_path = model_path / Path(f'model_config.json')
                model_config = {
                    "model_name": "Ridge",
                    "task_type": self._task_type,
                    "n_features": self._num_features,
                    "n_labels": self._num_labels,
                    "features": features,
                    "labels": labels,
                    "data_stats": self._data_stats_for_save(features, labels),
                    "combination": False,
                    "model": "ridge.onnx"
                }
                initial_type =[
                    ('input', FloatTensorType([None, self._num_features]))
                ]
                mix_model_path = model_path / Path('ridge.onnx')
                onx = convert_sklearn(self._model, initial_types=initial_type, name="ridge")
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


class RidgeCLS(ModelABC):

    # 续训等价于仅用新数据重新拟合，统计量直接采用新训练数据
    supports_continue_train: bool = False
    def __init__(
        self,
        checkpoint: str | Path = Path("checkpoints/classification/Ridge"),
        alpha: float=1.0,
        fit_intercept: bool=True,
        copy_X: bool=True,
        max_iter: Optional[int]=None,
        tol: float=1e-5,
        solver: Literal['auto', 'cholesky', 'svd', 'lsqr', 'sparse_cg', 'sag', 'saga', 'lbfgs']='auto',
        positive: bool=False,
        random_state: int=42,
        n_trials: int=200
    ):
        if not isinstance(checkpoint, Path):
            checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        self.checkpoint.mkdir(parents=True, exist_ok=True)
        self.n_trials = n_trials
        self.hyparams = {
            "alpha": alpha,
            "fit_intercept": fit_intercept,
            "copy_X": copy_X,
            "max_iter": max_iter,
            "tol": tol,
            "solver": solver,
            "positive": positive,
            "random_state": random_state
        }
        if positive == False and solver == 'lbfgs':
            self.hyparams["positive"] = True
        if positive == True and solver in {'cholesky', 'svd', 'lsqr', 'sparse_cg', 'sag', 'saga'}:
            self.hyparams["positive"] = False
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
                "alpha": trial.suggest_float("alpha", 1e-3, 1e5, log=True),
                "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False]),
                "copy_X": hyparams["copy_X"],
                "max_iter": trial.suggest_int("max_iter", 1000, 5000, step=10),
                "tol": trial.suggest_float("tol", 1e-5, 1e-3, log=True),
                "solver": trial.suggest_categorical("solver", ['cholesky', 'svd', 'lsqr', 'sparse_cg', 'sag', 'saga', 'lbfgs']),
                "positive": trial.suggest_categorical("positive", [True, False]),
                "random_state": hyparams["random_state"]
            }
            if model_params["positive"] == False and model_params["solver"] == 'lbfgs':
                model_params["positive"] = True
            if model_params["positive"] == True and model_params["solver"] in {'cholesky', 'svd', 'lsqr', 'sparse_cg', 'sag', 'saga'}:
                model_params["positive"] = False

            scores = []
            for train_data, val_data in fold_out_cross_validation(x, y):
                model = RidgeClassifier(**model_params)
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
        params = study.best_params
        if params["positive"] == False and params["solver"] == 'lbfgs':
            params["positive"] = True
        if params["positive"] == True and params["solver"] in {'cholesky', 'svd', 'lsqr', 'sparse_cg', 'sag', 'saga'}:
            params["positive"] = False
        return target_id, params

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
                "alpha": trial.suggest_float("alpha", 1e-3, 1e5, log=True),
                "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False]),
                "copy_X": self.hyparams["copy_X"],
                "max_iter": trial.suggest_int("max_iter", 1000, 5000, step=10),
                "tol": trial.suggest_float("tol", 1e-5, 1e-3, log=True),
                "solver": trial.suggest_categorical("solver", ['cholesky', 'svd', 'lsqr', 'sparse_cg', 'sag', 'saga', 'lbfgs']),
                "positive": trial.suggest_categorical("positive", [True, False]),
                "random_state": self.hyparams["random_state"]
            }
            if model_params["positive"] == False and model_params["solver"] == 'lbfgs':
                model_params["positive"] = True
            if model_params["positive"] == True and model_params["solver"] in {'cholesky', 'svd', 'lsqr', 'sparse_cg', 'sag', 'saga'}:
                model_params["positive"] = False

            scores = []
            for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                model = RidgeClassifier(**model_params)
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
        if params["positive"] == False and params["solver"] == 'lbfgs':
            params["positive"] = True
        if params["positive"] == True and params["solver"] in {'cholesky', 'svd', 'lsqr', 'sparse_cg', 'sag', 'saga'}:
            params["positive"] = False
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
            print(map_hyparams[0])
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
                            model = RidgeClassifier(**map_hyparams[target_idx])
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
                        model = RidgeClassifier(**map_hyparams[target_idx])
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
                        model = RidgeClassifier(**map_hyparams[0])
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
                print(map_hyparams[0])
                if not is_continue_train:
                    model = RidgeClassifier(**map_hyparams[0])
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
                if file_p.name.startswith('ridge') and timestamp < cutoff:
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
            model_path= self.checkpoint / Path(f'ridge.{type}.{timestamp}')
        if type == "joblib":
            dump_joblib({**self.model_info, "features": features, "labels": labels,
                         "data_stats": self._data_stats_for_save(features, labels)}, model_path)
        else:
            with export_dir(model_path) as model_path:
                model_config_path = model_path / Path(f'model_config.json')
                model_config = {
                    "model_name": "Ridge",
                    "task_type": self._task_type,
                    "n_features": self._num_features,
                    "n_labels": self._num_labels,
                    "features": features,
                    "labels": labels,
                    "data_stats": self._data_stats_for_save(features, labels),
                    "n_classes": self._num_classes,
                    "combination": True if self._task_type == 'multi_label_multi_classification' else False
                }
                onnx_target_stems = onnx_model_stems("ridge", labels)
                if model_config['combination']:
                    model_config['models'] = [f"{stem}.onnx" for stem in onnx_target_stems]
                else:
                    model_config['model'] = "ridge.onnx"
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
                    mix_model_path = model_path / Path('ridge.onnx')
                    onx = convert_sklearn(self._models[0]['model'], initial_types=initial_type, name="ridge")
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


class BayesianRidgeModel(ModelABC):

    # 续训等价于仅用新数据重新拟合，统计量直接采用新训练数据
    supports_continue_train: bool = False
    def __init__(
        self,
        checkpoint: str | Path=Path("checkpoints/regression/BayesianRidge"),
        max_iter: int=300,
        tol: float=1e-3,
        alpha_1: float=1e-6,
        alpha_2: float=1e-6,
        lambda_1: float=1e-6,
        lambda_2: float=1e-6,
        alpha_init: Optional[float]=None,
        lambda_init: Optional[float]=None,
        compute_score: bool=False,
        fit_intercept: bool=True,
        copy_X: bool=True,
        verbose: bool=False,
        n_trials: int=500
    ):
        """
        # 初始化参数
        max_iter: 迭代的最大次数，默认 300，用于控制算法收敛前的最大迭代轮数，值越大模型越收敛但耗时
        tol: 收敛容差，默认 1e-3，当模型系数 w 的变化量小于该值时停止迭代，值越小精度越高
        alpha_1: 超参数，alpha（噪声精度）的 Gamma 分布先验形状参数，默认 1e-6，影响噪声方差的估计
        alpha_2: 超参数，alpha 的 Gamma 分布先验速率参数（逆尺度），默认 1e-6，与 alpha_1 共同定义先验分布
        lambda_1: 超参数，lambda（权重精度）的 Gamma 分布先验形状参数，默认 1e-6，影响权重的稀疏性
        lambda_2: 超参数，lambda 的 Gamma 分布先验速率参数（逆尺度），默认 1e-6，与 lambda_1 共同定义先验分布
        alpha_init: float, None, 默认 None，alpha 的初始猜测值（噪声精度），若为 None 则自动设为 1/Var(y)
        lambda_init: float, None, 默认 None，lambda 的初始猜测值（权重精度），若为 None 则自动设为 1
        compute_score: bool, 默认 False，若为 True 则在每次迭代中计算对数边缘似然（用于评估模型优劣）
        fit_intercept: bool, 默认 True，是否计算模型截距，False 假设数据已中心化，截距不视为概率参数
        copy_X: bool, 默认 True，若为 True 则复制输入特征 X，否则可能覆盖原数据以节省内存
        verbose: bool, 默认 False，是否开启详细模式，True 时输出训练过程中的迭代信息
        """
        if not isinstance(checkpoint, Path):
            checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        self.checkpoint.mkdir(parents=True, exist_ok=True)
        self.n_trials = n_trials
        self.hyparams = {
            "max_iter": max_iter,
            "tol": tol,
            "alpha_1": alpha_1,
            "alpha_2": alpha_2,
            "lambda_1": lambda_1,
            "lambda_2": lambda_2,
            "alpha_init": alpha_init,
            "lambda_init": lambda_init,
            "compute_score": compute_score,
            "fit_intercept": fit_intercept,
            "copy_X": copy_X,
            "verbose": verbose,
        }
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
    def tune_one_target(x: np.ndarray, y: np.ndarray, target_id: int, hyparams: dict, n_trials: int=100):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        def objective_func(trial):
            model_params = {
                "max_iter": trial.suggest_int("max_iter", 1000, 5000, step=10),
                "tol": trial.suggest_float("tol", 1e-5, 1e-3, log=True),
                "alpha_1": trial.suggest_float("alpha_1", 1e-7, 1e-5, log=True),
                "alpha_2": trial.suggest_float("alpha_2", 1e-7, 1e-5, log=True),
                "lambda_1": trial.suggest_float("lambda_1", 1e-7, 1e-5, log=True),
                "lambda_2": trial.suggest_float("lambda_2", 1e-7, 1e-5, log=True),
                "alpha_init": trial.suggest_float("alpha_init", 1e-3, 10, log=True),
                "lambda_init": trial.suggest_float("lambda_init", 1e-3, 10, log=True),
                "compute_score": hyparams["compute_score"],
                "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False]),
                "copy_X": hyparams["copy_X"],
                "verbose": hyparams["verbose"]
            }
            
            scores = []
            for train_data, val_data in fold_out_cross_validation(x, y):
                model = BayesianRidge(**model_params)
                model.fit(
                    train_data[0],
                    train_data[1][:, target_id]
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
                        model = BayesianRidge(**map_hyparams[target_idx])
                    else:
                        model = self._models[target_idx]["model"]
                    model.fit(
                        train_data[0],
                        train_data[1][:, target_idx]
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
                    model = BayesianRidge(**map_hyparams[target_idx])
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
        if y_val.ndim == 1:
            y_val = y_val.reshape(-1, 1)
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
                if file_p.name.startswith('bayesian_ridge') and timestamp < cutoff:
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
            model_path= self.checkpoint / Path(f'bayesian_ridge.{type}.{timestamp}')
        if type == "joblib":
            dump_joblib({**self.model_info, "features": features, "labels": labels,
                         "data_stats": self._data_stats_for_save(features, labels)}, model_path)
        else:
            with export_dir(model_path) as model_path:
                model_config_path = model_path / Path(f'model_config.json')
                model_config = {
                    "model_name": "BayesianRidge",
                    "task_type": self._task_type,
                    "n_features": self._num_features,
                    "n_labels": self._num_labels,
                    "features": features,
                    "labels": labels,
                    "data_stats": self._data_stats_for_save(features, labels),
                    "combination": True if self._task_type == 'multi_target_regression' else False
                }
                onnx_target_stems = onnx_model_stems("bayesian_ridge", labels)
                if model_config['combination']:
                    model_config['models'] = [f"{stem}.onnx" for stem in onnx_target_stems]
                else:
                    model_config['model'] = "bayesian_ridge.onnx"
                initial_type =[
                    ('input', FloatTensorType([None, self._num_features]))
                ]
                if self._task_type == 'multi_target_regression':
                    for target_id in range(self._num_labels):
                        onx = convert_sklearn(self._models[target_id]['model'], initial_types=initial_type, name=onnx_target_stems[target_id])
                        target_model_path = model_path / Path(f'{onnx_target_stems[target_id]}.onnx')
                        with open(target_model_path, "wb") as f:
                            f.write(onx.SerializeToString())
                else:
                    mix_model_path = model_path / Path('bayesian_ridge.onnx')
                    onx = convert_sklearn(self._models[0]['model'], initial_types=initial_type, name="bayesian_ridge")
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


class ElasticNetModel(ModelABC):

    # 续训等价于仅用新数据重新拟合，统计量直接采用新训练数据
    supports_continue_train: bool = False
    def __init__(
        self,
        checkpoint: str | Path = Path("checkpoints/regression/ElasticNet"),
        alpha: float=1.0,
        l1_ratio: float=1.0,
        fit_intercept: bool=False,
        precompute: bool=False,
        max_iter: int=1000,
        copy_X: bool=True,
        tol: float=1e-5,
        warm_start: bool=True,
        positive: bool=False,
        random_state: int=42,
        selection: Literal['cyclic', 'random']='random',
        n_trials: int=200
    ):
        """
        # 初始化参数
        alpha: 正则化强度，常数项，控制 L1 和 L2 惩罚的总强度，值越大模型越简单，防止过拟合
        l1_ratio: ElasticNet 混合参数，0 表示纯 L2 惩罚 (类似 Ridge)，1 表示纯 L1 惩罚 (类似 Lasso)，0-1 之间为混合惩罚
        fit_intercept: 是否估计模型截距项，True 表示计算截距，False 假设数据已中心化
        precompute: 是否使用预计算的 Gram 矩阵加速计算，对稀疏数据无效，默认为 False
        max_iter: 坐标下降算法的最大迭代次数，设置太小可能导致模型未收敛，默认 1000
        copy_X: 是否复制输入特征矩阵 X，True 保证不修改原始数据，False 可能覆盖原数据以节省内存
        tol: 优化算法的收敛容差，更新量小于该值时停止迭代，值越小模型越精确但计算越慢
        warm_start: 是否重用上一次拟合的解作为初始化，True 支持增量训练，False 每次从头开始
        positive: 强制所有系数为正数，True 用于特定物理或业务场景（如股价预测），False 无此限制
        random_state: 随机种子，仅当 selection='random' 时使用，用于保证可复现性
        selection: 特征更新策略，'cyclic' 按顺序更新，'random' 随机更新，后者通常收敛更快
        """
        if not isinstance(checkpoint, Path):
            checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        self.checkpoint.mkdir(parents=True, exist_ok=True)
        self.n_trials = n_trials
        self.model_params = {
            "alpha": alpha,
            "l1_ratio": l1_ratio,
            "fit_intercept": fit_intercept,
            "precompute": precompute,
            "max_iter": max_iter,
            "copy_X": copy_X,
            "tol": tol,
            "warm_start": warm_start,
            "positive": positive,
            "random_state": random_state,
            "selection": selection,
        }
        self._model = ElasticNet(**self.model_params)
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
                "alpha": trial.suggest_float("alpha", 1e-3, 1e5, log=True),
                "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
                "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False]),
                "precompute": trial.suggest_categorical("precompute", [True, False]),
                "max_iter": trial.suggest_int("max_iter", 1000, 5000, step=10),
                "copy_X": self.model_params["copy_X"],
                "tol": trial.suggest_float("tol", 1e-5, 1e-3, log=True),
                "warm_start": self.model_params["warm_start"],
                "positive": trial.suggest_categorical("positive", [True, False]),
                "random_state": self.model_params["random_state"],
                "selection": trial.suggest_categorical("selection", ['cyclic', 'random'])
            }

            scores = []
            for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                model = ElasticNet(**model_params)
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
                    model = ElasticNet(**model_params)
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
                model = ElasticNet(**model_params)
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
                if file_p.name.startswith('elastic') and timestamp < cutoff:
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
            model_path= self.checkpoint / Path(f'elastic.{type}.{timestamp}')
        if type == "joblib":
            dump_joblib({**self.model_info, "features": features, "labels": labels,
                         "data_stats": self._data_stats_for_save(features, labels)}, model_path)
        else:
            with export_dir(model_path) as model_path:
                model_config_path = model_path / Path(f'model_config.json')
                model_config = {
                    "model_name": "ElasticNet",
                    "task_type": self._task_type,
                    "n_features": self._num_features,
                    "n_labels": self._num_labels,
                    "features": features,
                    "labels": labels,
                    "data_stats": self._data_stats_for_save(features, labels),
                    "combination": False,
                    "model": "elastic.onnx"
                }
                initial_type =[
                    ('input', FloatTensorType([None, self._num_features]))
                ]
                mix_model_path = model_path / Path('elastic.onnx')
                onx = convert_sklearn(self._model, initial_types=initial_type, name="elastic")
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


