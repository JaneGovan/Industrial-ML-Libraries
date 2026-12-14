import sys
sys.path.append(".")
import joblib
import json
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Literal
from sklearn.svm import SVR, SVC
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
from pathlib import Path
from models.model_base import ModelABC, dump_joblib, onnx_model_stems, export_dir
from utils.data_loader import fold_out_cross_validation
import optuna
from optuna import create_study
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np



class SVRModel(ModelABC):

    # 续训等价于仅用新数据重新拟合，统计量直接采用新训练数据
    supports_continue_train: bool = False
    def __init__(
        self,
        checkpoint: str | Path=Path("checkpoints/regression/SVR"),
        kernel: Literal["linear", "poly", "rbf", "sigmoid", "precomputed"]="rbf",
        degree: int=2,
        gamma: Literal["scale", "auto"] | float=0.01,
        coef0: float=0.0,
        tol: float=0.01,
        C: float=1.0,
        epsilon: float=0.01,
        shrinking: bool=True,
        cache_size: int=200,
        verbose: bool=False,
        max_iter: int=1000,
        n_trials: int=200
    ):
        """
        初始化参数
        kernel: 核函数类型，可选 {"linear", "poly", "rbf", "sigmoid", "precomputed"}
        degree: 多项式核的次数（仅 kernel="poly" 时生效）
        gamma: RBF/poly/sigmoid 核的系数（"scale" 为 1/(n_features*X.var())）
        coef0: 多项式/sigmoid 核的独立项（仅 kernel="poly"/"sigmoid" 时生效）
        tol: 停止训练的容忍度
        C: 正则化参数（越大拟合越强，越小泛化越好）
        epsilon: ε-不敏感管道的半宽（越大支持向量越少）
        shrinking: 是否使用启发式缩减技巧加速训练
        cache_size: 核矩阵缓存大小（MB）
        verbose: 日志输出级别（0=静默）
        max_iter: 最大迭代次数（-1 表示无上限）
        checkpoint_dir: 模型持久化目录
        """
        if not isinstance(checkpoint, Path):
            checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        self.checkpoint.mkdir(parents=True, exist_ok=True)
        self.n_trials = n_trials
        self.hyparams = {
            "kernel": kernel,
            "degree": degree,
            "gamma": gamma,
            "coef0": coef0,
            "tol": tol,
            "C": C,
            "epsilon": epsilon,
            "shrinking": shrinking,
            "cache_size": cache_size,
            "verbose": verbose,
            "max_iter": max_iter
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
                "kernel": hyparams["kernel"],
                "degree": hyparams["degree"],
                "gamma": trial.suggest_float("gamma", 1e-3, 10, log=True),
                "coef0": hyparams["coef0"],
                "tol": trial.suggest_float("tol", 1e-5, 1e-3, log=True),
                "C": trial.suggest_float("C", 1e-2, 1e2, log=True),
                "epsilon": trial.suggest_float("epsilon", 0.01, 0.05),
                "shrinking": hyparams["shrinking"],
                "cache_size": hyparams["cache_size"],
                "verbose": hyparams["verbose"],
                "max_iter": trial.suggest_int("max_iter", 1000, 5000, step=10)
            }
            if hyparams["kernel"] in {"poly", "sigmoid"}:
                model_params["coef0"] = trial.suggest_float("coef0", -1.0, 1.0)
                if hyparams["kernel"] == "poly":
                    model_params["degree"] = trial.suggest_int("degree", 1, 5)
            
            scores = []
            for train_data, val_data in fold_out_cross_validation(x, y):
                model = SVR(**model_params)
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
                        model = SVR(**map_hyparams[target_idx])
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
                    model = SVR(**map_hyparams[target_idx])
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
                if file_p.name.startswith('svr') and timestamp < cutoff:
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
            model_path= self.checkpoint / Path(f'svr.{type}.{timestamp}')
        if type == "joblib":
            dump_joblib({**self.model_info, "features": features, "labels": labels,
                         "data_stats": self._data_stats_for_save(features, labels)}, model_path)
        else:
            with export_dir(model_path) as model_path:
                model_config_path = model_path / Path(f'model_config.json')
                model_config = {
                    "model_name": "svr",
                    "task_type": self._task_type,
                    "n_features": self._num_features,
                    "n_labels": self._num_labels,
                    "features": features,
                    "labels": labels,
                    "data_stats": self._data_stats_for_save(features, labels),
                    "combination": True if self._task_type == 'multi_target_regression' else False
                }
                onnx_target_stems = onnx_model_stems("svr", labels)
                if model_config['combination']:
                    model_config['models'] = [f"{stem}.onnx" for stem in onnx_target_stems]
                else:
                    model_config['model'] = "svr.onnx"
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
                    mix_model_path = model_path / Path('svr.onnx')
                    onx = convert_sklearn(self._models[0]['model'], initial_types=initial_type, name="svr")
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


class SVCModel(ModelABC):

    # 续训等价于仅用新数据重新拟合，统计量直接采用新训练数据
    supports_continue_train: bool = False
    def __init__(
        self,
        checkpoint: str | Path=Path("checkpoints/classification/SVC"),
        kernel: Literal["linear", "poly", "rbf", "sigmoid", "precomputed"]="rbf",
        degree: int=2,
        gamma: Literal["scale", "auto"] | float=0.01,
        coef0: float=0.0,
        tol: float=0.01,
        C: float=1.0,
        shrinking: bool=True,
        cache_size: int=200,
        verbose: bool=False,
        max_iter: int=1000,
        n_trials: int=200
    ):
        if not isinstance(checkpoint, Path):
            checkpoint = Path(checkpoint)
        self.checkpoint = checkpoint
        self.checkpoint.mkdir(parents=True, exist_ok=True)
        self.n_trials = n_trials
        self.hyparams = {
            "kernel": kernel,
            "degree": degree,
            "gamma": gamma,
            "coef0": coef0,
            "tol": tol,
            "C": C,
            "shrinking": shrinking,
            "cache_size": cache_size,
            "verbose": verbose,
            "max_iter": max_iter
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
                "kernel": hyparams["kernel"],
                "degree": hyparams["degree"],
                "gamma": trial.suggest_float("gamma", 1e-3, 10, log=True),
                "coef0": hyparams["coef0"],
                "tol": trial.suggest_float("tol", 1e-5, 1e-3, log=True),
                "C": trial.suggest_float("C", 1e-2, 1e2, log=True),
                "shrinking": hyparams["shrinking"],
                "cache_size": hyparams["cache_size"],
                "verbose": hyparams["verbose"],
                "max_iter": trial.suggest_int("max_iter", 1000, 5000, step=10)
            }

            scores = []
            for train_data, val_data in fold_out_cross_validation(x, y):
                model = SVC(**model_params)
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
                "kernel": self.hyparams["kernel"],
                "degree": self.hyparams["degree"],
                "gamma": trial.suggest_float("gamma", 1e-3, 10, log=True),
                "coef0": self.hyparams["coef0"],
                "tol": trial.suggest_float("tol", 1e-5, 1e-3, log=True),
                "C": trial.suggest_float("C", 1e-2, 1e2, log=True),
                "shrinking": self.hyparams["shrinking"],
                "cache_size": self.hyparams["cache_size"],
                "verbose": self.hyparams["verbose"],
                "max_iter": trial.suggest_int("max_iter", 1000, 5000, step=10)
            }

            scores = []
            for train_data, val_data in fold_out_cross_validation(x_train, y_train):
                model = SVC(**model_params)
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
            map_hyparams = self.tune_hyparams(x_train, y_train, cur_num_classes) if task_type in {'multi_label_multi_classification', 'multi_label_binary_classification'} else {0: self.tune_hyparams_v2(x_train, y_train, cur_num_classes[0])}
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
                            model = SVC(**map_hyparams[target_idx])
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
                        model = SVC(**map_hyparams[target_idx])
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
                        model = SVC(**map_hyparams[0])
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
                    model = SVC(**map_hyparams[0])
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
                if file_p.name.startswith('svc') and timestamp < cutoff:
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
            model_path= self.checkpoint / Path(f'svc.{type}.{timestamp}')
        if type == "joblib":
            dump_joblib({**self.model_info, "features": features, "labels": labels,
                         "data_stats": self._data_stats_for_save(features, labels)}, model_path)
        else:
            with export_dir(model_path) as model_path:
                model_config_path = model_path / Path(f'model_config.json')
                model_config = {
                    "model_name": "svc",
                    "task_type": self._task_type,
                    "n_features": self._num_features,
                    "n_labels": self._num_labels,
                    "features": features,
                    "labels": labels,
                    "data_stats": self._data_stats_for_save(features, labels),
                    "n_classes": self._num_classes,
                    "combination": True if self._task_type in {'multi_label_multi_classification', 'multi_label_binary_classification'} else False
                }
                onnx_target_stems = onnx_model_stems("svc", labels)
                if model_config['combination']:
                    model_config['models'] = [f"{stem}.onnx" for stem in onnx_target_stems]
                else:
                    model_config['model'] = "svc.onnx"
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
                    mix_model_path = model_path / Path('svc.onnx')
                    onx = convert_sklearn(self._models[0]['model'], initial_types=initial_type, name="svc")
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



