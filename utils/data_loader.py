import sys
sys.path.append('.')
import numpy as np
import pandas as pd
from copy import deepcopy
from pathlib import Path
from typing import Sequence, Optional, Literal
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import KNNImputer, IterativeImputer
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.linear_model import Lasso
from sklearn.manifold import TSNE
from umap import UMAP
import torch
from torch.utils.data import Dataset


class DataPreprocess(Dataset):
    def __init__(
        self, 
        data_file_path: str | Path,
        feature_columns: Sequence[str],
        label_columns: Sequence[str],
        empty_method: Optional[Literal["mean", "median", "mode", "knn", "linear", "mice"]] = None,
        denoise_method: Optional[Literal["average", "median", "smooth", "kalman", "wavelet"]] = None,
        normalization_method: Optional[Literal["std", "min-max", "l1", "l2"]] = None,
    ):
        if data_file_path is None:
            raise ValueError("train_data_file_path must be provided.")
        if feature_columns is None:
            raise ValueError("feature_columns must be provided.")
        if label_columns is None:
            raise ValueError("label_columns must be provided.")
        self.data_file_path = data_file_path
        self.feature_columns = feature_columns
        self.label_columns = label_columns
        self.empty_method = empty_method
        self.denoise_method = denoise_method
        self.normalization_method = normalization_method
        self.source_features_array, self.source_labels_array = self._read_csv()
        if self.source_features_array.shape[0] != self.source_labels_array.shape[0]:
            raise ValueError(f"The number of input feature samples is {self.source_features_array.shape[0]}, and the number of target label samples is {self.source_labels_array.shape[0]}; these two must be equal.")
        self.processed_features_array, self.processed_labels_array = self._preprocess(self.source_features_array, self.source_labels_array)

    ## 可自行编排数据预处理方式
    def _preprocess(self, features: np.ndarray, labels: np.ndarray):
        if not self.empty_method and not self.denoise_method and not self.normalization_method:
            return features, labels
        features_array = deepcopy(features)
        if np.all(~np.isnan(features_array)) == False or np.all(~np.isinf(features_array)) == False:
            raise ValueError("The feature value cannot be empty or infinite.")
        if np.all(~np.isnan(labels)) == False or np.all(~np.isinf(labels)) == False:
            raise ValueError("The target value cannot be empty or infinite.")
        ## 处理空值
        if self.empty_method is not None:
            if self.empty_method in {"mean", "median", "mode"}:
                for i in range(features_array.shape[1]):
                    self.fill_missing_by_feature_dim(features_array, feature_dim=i, method=self.empty_method)
            elif self.empty_method == "knn":
                features_array = self.fill_missing_by_knn(features_array)
            elif self.empty_method == "linear":
                features_array = self.fill_missing_by_linear_interpolation(features_array)
            elif self.empty_method == "mice":
                features_array = self.fill_missing_by_mice(features_array)
            else:
                raise ValueError('The empty_method be in ["mean", "median", "mode", "knn", "linear", "mice"].')
        ## 处理噪声
        if self.denoise_method is not None:
            if self.denoise_method == "average":
                features_array = self.reduce_noise_by_moving_average(features_array)
            elif self.denoise_method == "median":
                features_array = self.reduce_noise_by_median_filtering(features_array)
            elif self.denoise_method == "smooth":
                features_array = self.reduce_noise_by_exponential_smoothing(features_array)
            elif self.denoise_method == "kalman":
                features_array = self.reduce_noise_by_kalman_filtering(features_array)
            elif self.denoise_method == "wavelet":
                features_array = self.reduce_noise_by_wavelet_denoising(features_array)
            else:
                raise ValueError('The empty_method be in ["average", "median", "smooth", "kalman", "wavelet"].')
        ## 归一化
        if self.normalization_method is not None:
            if self.normalization_method in {"std", "min-max", "l1", "l2"}:
                features_array = self.value_normalization(features_array, self.normalization_method)
            else:
                raise ValueError('The empty_method be in ["std", "min-max", "l1", "l2"].')
        return features_array, labels

    def get_feature_num(self):
        return self.processed_features_array.shape[1]
    
    def get_label_num(self):
        return self.processed_labels_array.shape[1]

    def __len__(self) -> int:
        return self.processed_features_array.shape[0]

    def __getitem__(self, index: int):
        """按下标取出单个样本，返回 (特征张量, 标签张量)。

        - 支持负下标，与 Python 序列语义一致；越界抛出 IndexError。
        - 特征统一转为 float32；标签保留原始 dtype（整型可直接用于分类损失）。
        - 经 np.array 复制后再建张量，不与源数组共享内存，防止训练中原地写污染数据。
        """
        data_length = len(self)
        if index < 0:
            index += data_length
        if index < 0 or index >= data_length:
            raise IndexError(f"Index {index} out of range for dataset of length {data_length}.")
        features_tensor = torch.from_numpy(np.array(self.processed_features_array[index], dtype=np.float32))
        labels_tensor = torch.from_numpy(np.array(self.processed_labels_array[index]))
        return features_tensor, labels_tensor
    
    ## 数据文件加载
    def _read_csv(self):
        if isinstance(self.data_file_path, str):
            self.data_file_path = Path(self.data_file_path)
        suffix_name = self.data_file_path.suffix.lower()
        if suffix_name == ".csv":
            df_data = pd.read_csv(self.data_file_path)
            return df_data[self.feature_columns].to_numpy(), df_data[self.label_columns].to_numpy()
        elif suffix_name == ".xlsx" or suffix_name == ".xls":
            sheets = pd.read_excel(self.data_file_path, sheet_name=None)
            sheet_0_columns = sheets[list(sheets.keys())[0]].columns
            is_same_columns = all([list(i.columns) == list(sheet_0_columns) for i in sheets.values()])
            if not is_same_columns:
                df_data = list(sheets.values())[0]
                return df_data[self.feature_columns].to_numpy(), df_data[self.label_columns].to_numpy()
            else:
                df_data = pd.concat([i for i in sheets.values()], axis=0, ignore_index=True)
                return df_data[self.feature_columns].to_numpy(), df_data[self.label_columns].to_numpy()
        else:
            raise ValueError("Unsupported data file type. Only .xlsx, .xls, and .csv files are supported.")


    ## 异常值处理
    def physical_threshold_filter(
            self, data: np.ndarray, 
            feature_dim: int, 
            physical_lower: Optional[float | int] = None, 
            physical_upper: Optional[float | int] = None
        ):
        """物理阈值过滤：基于设备参数手册设定硬性边界, 找到超过上界和下界的样本
        """
        physical_lower = physical_lower or self.physical_lower
        physical_upper = physical_upper or self.physical_upper
        if physical_lower >= physical_upper:
            raise ValueError("error: physical_lower >= physical_upper")
        feature_selected = data[:, feature_dim]
        mask = (feature_selected <= physical_lower) | (feature_selected >= physical_upper)
        return np.where(mask)[0]

    def z_score_filter_v1(
            self, data: np.ndarray, 
            feature_dim: int, 
            z_score_threshold: Optional[float | int]=3
        ):
        feature_selected = data[:, feature_dim]
        mean = np.mean(feature_selected)
        std = np.std(feature_selected)
        if std == 0:
            return np.array([])
        z_score = (data - mean) / std
        mask = np.abs(z_score) > z_score_threshold
        return np.where(mask)[0]
    
    def z_score_filter_v2(
            self, data: np.ndarray, 
            feature_dim: int, 
            z_score_threshold: Optional[float | int]=3.5
        ):
        """改进的Z-score进行异常值过滤（针对非正态分布）.
        ```
        """
        feature_selected = data[:, feature_dim]
        median = np.median(feature_selected)
        mad = np.median(np.abs(feature_selected - median))
        if mad == 0:
            return np.array([])
        modified_z = 0.6745 * (feature_selected - median) / mad
        mask = np.abs(modified_z) > z_score_threshold
        return np.where(mask)[0]

    def iqr_filter(
            self, data: np.ndarray, 
            feature_dim: int, 
            iqr_multiplier: Optional[float | int]=1.5
        ):
        """IQR abnormal value filter."""
        feature_selected = data[:, feature_dim]
        q1 = np.percentile(feature_selected, 25, axis=0)
        q3 = np.percentile(feature_selected, 75, axis=0)
        iqr = q3 - q1
        lower_bound = q1 - iqr_multiplier * iqr
        upper_bound = q3 + iqr_multiplier * iqr
        mask = (feature_selected < lower_bound) | (feature_selected > upper_bound)
        return np.where(mask)[0]
    
    def isolation_forest_filter(
        self,
        data: np.ndarray,
        feature_dim: int,
        contamination: str | float = "auto",
        n_estimators: int = 100,
        random_state: int = 42,
    ):
        """Isolation Forest abnormal value filter."""
        data_array = np.asarray(data, dtype=float)
        feature_selected = data_array[:, feature_dim]
        if feature_selected.ndim == 1:
            feature_selected = feature_selected.reshape(-1, 1)

        if len(feature_selected) <= 1:
            return []

        finite_feature = np.where(np.isfinite(feature_selected), feature_selected, np.nan)
        column_median = np.nanmedian(finite_feature, axis=0)
        column_median = np.where(np.isnan(column_median), 0, column_median)
        nan_row, nan_col = np.where(np.isnan(finite_feature))
        finite_feature[nan_row, nan_col] = column_median[nan_col]

        model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
        )
        labels = model.fit_predict(finite_feature)
        anomal_idx = np.where(labels == -1)[0].tolist()
        return anomal_idx

    ## 缺失值处理
    def loc_null_value(
        self, data_array: np.ndarray,
        axis: Literal[0, 1] = 0
    ):
        data,_ = self._to_2d_float_array(data_array)
        missing_mask = pd.isna(data)
        if axis == 0:
            return np.unique(np.where(missing_mask == True)[0])
        else:
            return np.unique(np.where(missing_mask == True)[1])
    
    def drop_missing_by_threshold(
            self, data_array: np.ndarray, 
            axis: int=0, 
            missing_threshold: float=0.8
        ):
        """删除缺失值比例大于设定阈值的数据。
        axis=0: 按行删除，适用于删除缺失比例过高的样本。
        axis=1: 按列删除，适用于删除缺失比例过高的特征。
        """
        data,_ = self._to_2d_float_array(data_array)
        missing_mask = pd.isna(data)

        if data.ndim == 1:
            missing_ratio = np.mean(missing_mask)
            if missing_ratio > self.missing_threshold:
                return data[:0]
            return data

        if axis == 0:
            missing_ratio = np.mean(missing_mask, axis=1)
            return data[missing_ratio <= missing_threshold]

        if axis == 1:
            missing_ratio = np.mean(missing_mask, axis=0)
            return data[:, missing_ratio <= missing_threshold]

        raise ValueError("axis must be 0 for rows or 1 for columns.")


    def fill_missing_by_feature_dim(
            self, data: np.ndarray, 
            feature_dim: int | list[int], 
            method: Literal["mean", "median", "mode"]="mean"
        ):
        """Fill missing values with statistics from the same feature column.
        feature_dims: selected feature column.
        method: use the same feature column's "mean", "median", or "mode".
        """
        data_copy = deepcopy(data)
        data_copy,_ = self._to_2d_float_array(data_copy)
        if method not in {"mean", "median", "mode"}:
            raise ValueError('method must be one of "mean", "median", or "mode".')

        selected_columns = data_copy[:, feature_dim]
        mask_empty = pd.isna(selected_columns)
        if method == 'mean':
            fill_value = np.mean(selected_columns[np.where(mask_empty==False)])
        elif method == 'median':
            fill_value = np.median(selected_columns[np.where(mask_empty==False)])
        else:
            vals, counts = np.unique(selected_columns[np.where(mask_empty==False)], return_counts=True)
            idx_max = np.argmax(counts)
            fill_value = vals[idx_max]
        selected_columns[np.where(mask_empty==True)] = fill_value
        return data_copy

    def fill_missing_all(
            self, data: np.ndarray,
            method: Literal["mean", "median", "mode"]="mean"
        ):
        """对每一列的空缺值用该列自身非缺失值的统计量进行填充。

        - 逐列处理：每一列只要有缺失值，就用该列非缺失值的 平均值/中位数/众数 填充。
        - 若某列全部为缺失值，则无法计算统计量，该列保持原样不填充。
        - 不会修改传入的 data，返回新的数组。

        Args:
            data: 特征数据，一维或多维数组均可。
            method: "mean" | "median" | "mode"。

        Returns:
            填充完成的新数组。

        Raises:
            ValueError: method 不在 {"mean", "median", "mode"} 中。
        """
        data_copy = deepcopy(data)
        data_copy,_ = self._to_2d_float_array(data_copy)
        if method not in {"mean", "median", "mode"}:
            raise ValueError('method must be one of "mean", "median", or "mode".')

        for col in range(data_copy.shape[1]):
            column = data_copy[:, col]
            mask_empty = pd.isna(column)
            mask_valid = ~mask_empty
            if not mask_empty.any() or not mask_valid.any():
                continue
            if method == "mean":
                fill_value = np.mean(column[mask_valid])
            elif method == "median":
                fill_value = np.median(column[mask_valid])
            else:
                vals, counts = np.unique(column[mask_valid], return_counts=True)
                fill_value = vals[np.argmax(counts)]
            column[mask_empty] = fill_value
        return data_copy
            
    def fill_missing_by_knn(
            self, data: np.ndarray, 
            n_neighbors: int=5,
            weights: Literal["uniform", "distance"]="uniform"
        ):
        """Fill missing values with KNN based on sample distances across all features.
        Each row is treated as one sample. Distances between samples are
        calculated with all feature dimensions that are available for both
        samples, then missing values are filled from nearest neighbors.
        """
        imputer = KNNImputer(
            n_neighbors=n_neighbors,
            weights=weights,
            metric="nan_euclidean",
        )
        filled_data = imputer.fit_transform(data)
        return filled_data

    def fill_missing_by_linear_interpolation(
            self,
            data: np.ndarray,
            time_points: Optional[Sequence[str | pd.Timestamp]] = None,
        ):
        """按时间点对多维数据进行线性插值填充缺失值。

        - 不传 time_points：按行序号顺序线性插值，适用于等间隔采样。
        - 传入 time_points：以实际时间点作为插值坐标，适用于时间间隔不均匀的采样，
          缺失值由相邻有效样本按时间间距加权插补。

        Args:
            data: 特征数据，一维或多维数组均可。
            time_points: 与 data 行数相同的时间序列，元素为
                'YYYY-MM-DD HH:MM'、'YYYY-MM-DD HH:MM:SS' 等
                可被 pandas 解析的字符串，或 pd.Timestamp。

        Returns:
            填充完成的新数组，不会修改传入的 data。

        Raises:
            ValueError: time_points 长度与样本数不一致、含无法解析的时间、
                或时间点重复/不单调递增时，无法进行按时间插值。
        """
        data_copy = deepcopy(data)
        data_array = np.asarray(data_copy, dtype=float)
        if data_array.ndim == 1:
            data_array = data_array.reshape(-1, 1)

        if time_points is None:
            data_frame = pd.DataFrame(data_array)
            filled_data = data_frame.interpolate(
                method="linear",
                axis=0,
                limit_direction="both",
            )
            return filled_data.to_numpy()

        if len(time_points) != data_array.shape[0]:
            raise ValueError("time_points length must match the number of samples.")
        time_index = pd.to_datetime(time_points)
        if time_index.hasnans:
            raise ValueError("time_points contains values that cannot be parsed as time.")
        if time_index.has_duplicates or not time_index.is_monotonic_increasing:
            raise ValueError("time_points must be unique and monotonically increasing.")

        data_frame = pd.DataFrame(data_array, index=time_index)
        filled_data = data_frame.interpolate(
            method="time",
            axis=0,
            limit_direction="both",
        )
        return filled_data.to_numpy()

    
    def fill_missing_by_mice(
        self,
        data: np.ndarray,
        max_iter: int = 10,
        random_state: int = 42,
    ):
        """Fill missing values in multidimensional data by MICE
        """
        data_array = np.asarray(data, dtype=float)
        if data_array.ndim == 1:
            data_array = data_array.reshape(-1, 1)

        imputer = IterativeImputer(
            max_iter=max_iter,
            random_state=random_state,
        )
        filled_data = imputer.fit_transform(data_array)
        return filled_data
    
    ## 噪声处理
    def _to_2d_float_array(self, data: np.ndarray):
        data_array = np.asarray(data, dtype=float)
        if data_array.ndim > 2:
            raise ValueError('The array has more than 2 dimensions.')
        is_1d = data_array.ndim == 1
        if is_1d:
            data_array = data_array.reshape(-1, 1)
        return data_array, is_1d

    def _restore_noise_result_shape(self, data: np.ndarray, is_1d: bool):
        return data.reshape(-1) if is_1d else data

    def reduce_noise_by_moving_average(
            self, data: np.ndarray, 
            window_size: int = 3
        ):
        """Moving average denoising."""
        data_array, is_1d = self._to_2d_float_array(data)
        if window_size <= 1:
            return self._restore_noise_result_shape(data_array.copy(), is_1d)
        denoised = pd.DataFrame(data_array).rolling(
            window=window_size,
            center=True,
            min_periods=1,
        ).mean().to_numpy()
        return self._restore_noise_result_shape(denoised, is_1d)

    def reduce_noise_by_median_filtering(
            self, data: np.ndarray, 
            window_size: int = 3
        ):
        """Median filtering denoising."""
        data_array, is_1d = self._to_2d_float_array(data)
        if window_size <= 1:
            return self._restore_noise_result_shape(data_array.copy(), is_1d)
        denoised = pd.DataFrame(data_array).rolling(
            window=window_size,
            center=True,
            min_periods=1,
        ).median().to_numpy()
        return self._restore_noise_result_shape(denoised, is_1d)

    def reduce_noise_by_exponential_smoothing(
            self, data: np.ndarray, 
            alpha: float = 0.3
        ):
        """Exponential smoothing denoising."""
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1].")
        data_array, is_1d = self._to_2d_float_array(data)
        denoised = data_array.copy()
        for row in range(1, len(data_array)):
            denoised[row] = alpha * data_array[row] + (1 - alpha) * denoised[row - 1]
        return self._restore_noise_result_shape(denoised, is_1d)

    def reduce_noise_by_kalman_filtering(
        self,
        data: np.ndarray,
        process_variance: float = 1e-5,
        measurement_variance: float = 1e-2,
    ):
        """One-dimensional Kalman filtering for each feature column."""
        data_array, is_1d = self._to_2d_float_array(data)
        denoised = np.zeros_like(data_array, dtype=float)
        for col in range(data_array.shape[1]):
            estimate = data_array[0, col]
            estimate_error = 1.0
            denoised[0, col] = estimate
            for row in range(1, data_array.shape[0]):
                estimate_error += process_variance
                kalman_gain = estimate_error / (estimate_error + measurement_variance)
                estimate = estimate + kalman_gain * (data_array[row, col] - estimate)
                estimate_error = (1 - kalman_gain) * estimate_error
                denoised[row, col] = estimate
        return self._restore_noise_result_shape(denoised, is_1d)

    def reduce_noise_by_wavelet_denoising(
            self, data: np.ndarray, 
            level: int = 1, 
            threshold: Optional[float] = None
        ):
        """Haar wavelet denoising with soft-thresholded detail coefficients."""
        data_array, is_1d = self._to_2d_float_array(data)
        denoised = np.zeros_like(data_array, dtype=float)
        for col in range(data_array.shape[1]):
            denoised[:, col] = self._haar_wavelet_denoise_1d(data_array[:, col], level, threshold)
        return self._restore_noise_result_shape(denoised, is_1d)

    def _haar_wavelet_denoise_1d(self, series: np.ndarray, level: int, threshold: Optional[float]):
        original_length = len(series)
        if original_length < 2 or level < 1:
            return series.copy()

        padded_length = 1 << (original_length - 1).bit_length()
        padded = np.pad(series, (0, padded_length - original_length), mode="edge")
        approximations = padded.copy()
        details = []
        max_level = int(np.log2(padded_length))
        actual_level = min(level, max_level)
        sqrt2 = np.sqrt(2.0)

        for _ in range(actual_level):
            even = approximations[0::2]
            odd = approximations[1::2]
            details.append((even - odd) / sqrt2)
            approximations = (even + odd) / sqrt2

        if threshold is None:
            detail_values = np.concatenate(details) if details else np.array([])
            sigma = np.median(np.abs(detail_values)) / 0.6745 if detail_values.size else 0
            threshold_value = sigma * np.sqrt(2 * np.log(padded_length))
        else:
            threshold_value = threshold

        thresholded_details = [
            np.sign(detail) * np.maximum(np.abs(detail) - threshold_value, 0)
            for detail in details
        ]

        reconstructed = approximations
        for detail in reversed(thresholded_details):
            merged = np.empty(detail.size * 2, dtype=float)
            merged[0::2] = (reconstructed + detail) / sqrt2
            merged[1::2] = (reconstructed - detail) / sqrt2
            reconstructed = merged

        return reconstructed[:original_length]
    
    ## 数据降维
    def _valid_n_components(self, data: np.ndarray, n_components: int):
        max_components = min(data.shape[0], data.shape[1])
        return max(1, min(n_components, max_components))

    def reduce_dimension_by_pca(self, data: np.ndarray, n_components: int = 2):
        """Reduce data dimension by PCA."""
        data_array = self._prepare_dimension_data(data)
        n_components = self._valid_n_components(data_array, n_components)
        model = PCA(n_components=n_components)
        return model.fit_transform(data_array)

    def reduce_dimension_by_lasso(self, data: np.ndarray, target: np.ndarray, alpha: float = 0.01, max_features: Optional[int] = None):
        """Reduce data dimension by Lasso feature selection.

        Lasso is supervised, so target must be provided.
        """
        data_array = self._prepare_dimension_data(data)
        target_array = np.asarray(target, dtype=float).reshape(-1)
        if len(target_array) != data_array.shape[0]:
            raise ValueError("target length must be equal to sample count.")

        model = Lasso(alpha=alpha, max_iter=10000)
        model.fit(data_array, target_array)
        coef_abs = np.abs(model.coef_)

        if max_features is None:
            selected_idx = np.where(coef_abs > 0)[0]
        else:
            max_features = max(1, min(max_features, data_array.shape[1]))
            selected_idx = np.argsort(coef_abs)[-max_features:]

        if selected_idx.size == 0:
            selected_idx = np.array([int(np.argmax(coef_abs))])
        selected_idx = np.sort(selected_idx)
        return data_array[:, selected_idx]

    def reduce_dimension_by_svd(self, data: np.ndarray, n_components: int = 2):
        """Reduce data dimension by truncated SVD."""
        data_array = self._prepare_dimension_data(data)
        n_components = self._valid_n_components(data_array, n_components)
        model = TruncatedSVD(n_components=n_components, random_state=42)
        return model.fit_transform(data_array)

    def reduce_dimension_by_umap(self, data: np.ndarray, n_components: int = 2, n_neighbors: int = 15, random_state: int = 42):
        """Reduce data dimension by UMAP."""
        if n_components+1 >= data.shape[-2]:
            raise ValueError("ERROR: n_components + 1 >= num_samples")
        data_array = self._prepare_dimension_data(data)
        n_components = max(1, min(n_components, data_array.shape[1]))
        n_neighbors = max(2, min(n_neighbors, data_array.shape[0] - 1))
        model = UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            random_state=random_state,
        )
        return model.fit_transform(data_array)

    def reduce_dimension_by_tsne(self, data: np.ndarray, n_components: int = 2, perplexity: float = 30.0, random_state: int = 42, method: Literal["barnes_hut","exact"]="exact"):
        """Reduce data dimension by t-SNE."""
        data_array = self._prepare_dimension_data(data)
        n_components = max(1, min(n_components, data_array.shape[1]))
        if data_array.shape[0] <= 1:
            raise ValueError("t-SNE requires at least 2 samples.")
        perplexity = min(perplexity, max(1.0, data_array.shape[0] - 1.0))
        model = TSNE(
            n_components=n_components,
            perplexity=perplexity,
            random_state=random_state,
            init="random",
            learning_rate="auto",
            method=method
        )
        return model.fit_transform(data_array)
    
    ## 数据归一化
    def value_normalization(self, data: np.ndarray, method: Literal["std", "min-max", "l1", "l2"]="std"):
        if method not in {"std", "min-max", "l1", "l2"}:
            raise ValueError('method must be in {"std", "min-max", "l1", "l2"}')
        data_copy = deepcopy(data)
        data_copy,_ = self._to_2d_float_array(data_copy)
        if method == "std":
            mean = np.mean(data_copy, axis=-2)
            std = np.std(data_copy, axis=-2)
            for i in range(data_copy.shape[-1]):
                data_copy[:, i] = (data_copy[:, i] - mean[i]) / (std[i] + 1e-5)
            return data_copy
        elif method == "l1":
            for i in range(data_copy.shape[-1]):
                data_copy[:, i] = data_copy[:, i] / np.sum(np.abs(data_copy[:, i]))
            return data_copy
        elif method == "l2":
            for i in range(data_copy.shape[-1]):
                data_copy[:, i] = data_copy[:, i] / np.sqrt(np.sum(data_copy[:, i]**2))
            return data_copy
        else:
            min_values = np.min(data_copy, axis=-2)
            max_values = np.max(data_copy, axis=-2)
            for i in range(data_copy.shape[-1]):
                data_copy[:, i] = (data_copy[:, i]-min_values[i]) / (max_values[i]-min_values[i])
            return data_copy


def fold_out_cross_validation(features: np.ndarray, labels: np.ndarray, k: int=5):
    features_array = deepcopy(features)
    labels_array = deepcopy(labels)
    len_all_data = features_array.shape[0]
    if len_all_data != labels_array.shape[0]:
        raise ValueError("The number of samples for feature data and label data must be equal.")
    len_val_data = len_all_data // k
    for i in range(k):
        idx_val_start = i * len_val_data
        idx_val_end = idx_val_start + len_val_data
        val_features = features_array[idx_val_start:idx_val_end, :]
        val_labels = labels_array[idx_val_start:idx_val_end, :]
        train_features = np.concat([features_array[0:idx_val_start, :], features_array[idx_val_end:, :]], axis=0)
        train_labels = np.concat([labels_array[0:idx_val_start, :], labels_array[idx_val_end:, :]], axis=0)
        yield (train_features, train_labels), (val_features, val_labels)







