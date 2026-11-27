import sys
sys.path.append(".")
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import math
from typing import Optional, Literal, List
import numpy as np
from tqdm import tqdm


class LSTMPRO(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        task_name: Literal['forecast', 'classification', 'anomaly_detection', 'imputation']='forecast',
        pred_seq_len: Optional[int]=None,
        conditional_dim: int=0,
        num_block_layers: int=2,
        num_encode_layers: int=3,
        num_decode_layers: int=2,
        dropout: float=0.2,
        use_residual: bool=True,
    ):
        super().__init__()
        self.task_name = task_name
        self.num_block_layers = num_block_layers
        self.num_encode_layers = num_encode_layers
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.use_residual = use_residual
        if conditional_dim < 0:
            raise ValueError('`conditional_dim` (number of conditional variables) cannot be a negative number')
        self.conditional_dim = conditional_dim

        # PyTorch LSTM 只在 num_layers>1 时层间 dropout 才生效，消除警告
        lstm_dropout = dropout if num_block_layers > 1 else 0.0

        # LSTM Encoder
        self.lstm_encode_layers = nn.ModuleList()
        for i in range(num_encode_layers):
            if task_name == 'imputation':
                in_dim = (
                    input_dim*2 
                    if i == 0 
                    else hidden_dim
                )
            else:
                in_dim = (
                    input_dim
                    if i == 0 
                    else hidden_dim
                )
            self.lstm_encode_layers.append(
                nn.LSTM(
                    input_size=in_dim,
                    hidden_size=hidden_dim,
                    dropout=lstm_dropout,
                    num_layers=num_block_layers,
                    batch_first=True
                )
            )
        self.encoder_norms = nn.ModuleList([
            nn.LayerNorm(self.hidden_dim)
            for _ in range(self.num_encode_layers - 1)
        ])
        if task_name == 'imputation':
            if self.input_dim != self.output_dim:
                print('The output dimension does not match the input dimension.')
                self.output_dim = input_dim
        if task_name == 'forecast':
            if pred_seq_len is None:
                raise ValueError(f'The forecast task must specify the prediction length `pred_len`.')
            if self.input_dim != self.output_dim:
                print('The output dimension does not match the input dimension.')
                self.output_dim = input_dim
            self.num_decode_layers = num_decode_layers
            self.pred_seq_len = pred_seq_len
            # LSTM Decoder
            self.lstm_decode_layers = nn.ModuleList()
            for j in range(num_decode_layers):
                in_dim = input_dim + conditional_dim if j == 0 else hidden_dim
                self.lstm_decode_layers.append(
                    nn.LSTM(
                        input_size=in_dim,
                        hidden_size=hidden_dim,
                        dropout=lstm_dropout,
                        num_layers=num_block_layers,
                        batch_first=True
                    )
                )
            self.decoder_norms = nn.ModuleList([
                nn.LayerNorm(self.hidden_dim)
                for _ in range(self.num_decode_layers - 1)
            ])
            self.decoder_embed = nn.Linear(output_dim, input_dim)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim*2),
            nn.LayerNorm(hidden_dim*2),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim*2, self.output_dim)
        )

    def forward(self, x: torch.Tensor, *, x_mask: Optional[torch.Tensor]=None, conditional_variables: Optional[List[int]]=None, target: Optional[torch.Tensor]=None, teacher_forcing_ratio: float=0.5, training: bool=False, epsilon: float=1e-5):
        x_mean = x.mean(dim=(0, 1), keepdim=True)
        x_std = x.std(dim=(0, 1), keepdim=True)
        x = (x - x_mean) / (x_std + epsilon)
        if self.task_name == 'classification':
            out = self.classification(x)
        if self.task_name == 'anomaly_detection':
            out = self.anomaly_detection(x)
        if self.task_name == 'forecast':
            out = self.forecast(x, conditional_variables, target, teacher_forcing_ratio, training)
        if self.task_name == 'imputation':
            out, imputation_mask = self.imputation(x, x_mask)
        # out = out * (x_std + epsilon) + x_mean
        if self.task_name in {'classification', 'anomaly_detection', 'forecast'}:
            return out
        if self.task_name == 'imputation':
            return out, imputation_mask
        return None

    def imputation(self, x: torch.Tensor, x_mask: torch.Tensor):
        unique_mask = torch.unique(x_mask)
        if not torch.all((unique_mask==1)|(unique_mask==0)):
            raise ValueError('`x_mask` is invalid')
        if x.shape != x_mask.shape:
            raise ValueError(f'The shapes of `x` and `x_mask` do not match, {x.shape} != {x_mask.shape}')
        out = torch.cat(
            [x * x_mask, x_mask],
            dim=-1
        )
        encoder_h, encoder_c = None, None
        for i, lstm_block in enumerate(self.lstm_encode_layers):
            residual = out
            if self.num_encode_layers > 1 and i > 0:
                out = self.encoder_norms[i-1](out)
            if i == 0:
                out, (h, c) = lstm_block(out)
            else:
                out, (h, c) = lstm_block(out, (encoder_h, encoder_c))
            # 第二层开始才允许残差
            if self.use_residual and self.num_encode_layers > 1 and i > 0:
                # residual维度必须一致
                out = out + residual
            encoder_h, encoder_c = h, c
        y = self.fc(out)
        res = torch.where(x_mask, x, y)
        return res, ~x_mask

    def anomaly_detection(self, x: torch.Tensor):
        out = x
        encoder_h, encoder_c = None, None
        for i, lstm_block in enumerate(self.lstm_encode_layers):
            residual = out
            if self.num_encode_layers > 1 and i > 0:
                out = self.encoder_norms[i-1](out)
            if i == 0:
                out, (h, c) = lstm_block(out)
            else:
                out, (h, c) = lstm_block(out, (encoder_h, encoder_c))
            # 第二层开始才允许残差
            if self.use_residual and self.num_encode_layers > 1 and i > 0:
                # residual维度必须一致
                out = out + residual
            encoder_h, encoder_c = h, c
        y = self.fc(out)
        return y

    def classification(self, x: torch.Tensor):
        """x: batch, seq_len, input_dim
        """
        out = x
        encoder_h, encoder_c = None, None
        for i, lstm_block in enumerate(self.lstm_encode_layers):
            residual = out
            if self.num_encode_layers > 1 and i > 0:
                out = self.encoder_norms[i-1](out)
            if i == 0:
                out, (h, c) = lstm_block(out)
            else:
                out, (h, c) = lstm_block(out, (encoder_h, encoder_c))
            # 第二层开始才允许残差
            if self.use_residual and self.num_encode_layers > 1 and i > 0:
                # residual维度必须一致
                out = out + residual
            encoder_h, encoder_c = h, c
        # 取最后时间点
        out = out[:, -1, :]
        y = self.fc(out)
        return y

    def forecast(self, x: torch.Tensor, conditional_variables: Optional[List[int]]=None, target: Optional[torch.Tensor]=None, teacher_forcing_ratio: float=0.5, training: bool=False):
        if self.conditional_dim > 0 and (conditional_variables is None or len(conditional_variables) != self.conditional_dim):
            raise ValueError(f'The shape of the `conditional_variables` do not match; expected ({self.conditional_dim},).')
        out_encoder = x.clone()
        encoder_h, encoder_c = None, None
        for i, lstm_block in enumerate(self.lstm_encode_layers):
            residual = out_encoder
            if self.num_encode_layers > 1 and i > 0:
                out_encoder = self.encoder_norms[i-1](out_encoder)
            if i == 0:
                out_encoder, (h, c) = lstm_block(out_encoder)
            else:
                out_encoder, (h, c) = lstm_block(out_encoder, (encoder_h, encoder_c))
            # 第二层开始才允许残差
            if self.use_residual and self.num_encode_layers > 1 and i > 0:
                # residual维度必须一致
                out_encoder = out_encoder + residual
            encoder_h = h
            encoder_c = c
        outputs = []
        out_decoder = x[:, -1, :].unsqueeze(1).clone()
        decoder_h, decoder_c = encoder_h.clone(), encoder_c.clone()
        for timestep in range(self.pred_seq_len):
            if self.conditional_dim > 0:
                condit_tensor = torch.tensor(conditional_variables).repeat(x.shape[0],1,1)
                out_decoder = torch.cat([out_decoder, condit_tensor], dim=2)
            for j, lstm_block in enumerate(self.lstm_decode_layers):
                residual = out_decoder
                if self.num_decode_layers > 1 and j > 0:
                    out_decoder = self.decoder_norms[j-1](out_decoder)
                out_decoder, (h, c) = lstm_block(out_decoder, (decoder_h, decoder_c))
                # 第二层开始才允许残差
                if self.use_residual and self.num_decode_layers > 1 and j > 0:
                    # residual维度必须一致
                    out_decoder = out_decoder + residual
                decoder_h, decoder_c = h, c
            prediction = self.fc(out_decoder)
            outputs.append(prediction)
            if training and target is not None:
                teacher_forcing = torch.rand(1).item() < teacher_forcing_ratio
                if teacher_forcing:
                    out_decoder = target[:, timestep:timestep+1, :]
                else:
                    out_decoder = prediction
            else:
                out_decoder = prediction
        return torch.cat(outputs, dim=1)

class TimeSeriesDataset(Dataset):
    """
    Convert flat tabular time-series data into sliding-window sequences for LSTM training.

    Given arrays of shape (n_timesteps, n_features) and (n_timesteps, n_outputs),
    creates overlapping windows where each sample is a contiguous block of seq_len
    time steps. Supports all tasks supported by LSTMPRO.

    Args:
        features: Feature array of shape (n_timesteps, n_features).
        labels: Label array of shape (n_timesteps, n_outputs).
        seq_len: Number of consecutive time steps per input sample.
        pred_seq_len: Number of future time steps to predict (forecast task only).
        stride: Step size between consecutive windows (default: 1).
        task_name: One of 'forecast', 'classification', 'anomaly_detection', 'imputation'.
    """
    def __init__(
        self,
        features: np.ndarray | torch.Tensor,
        labels: np.ndarray | torch.Tensor,
        seq_len: int = 24,
        pred_seq_len: int = 1,
        stride: int = 1,
        task_name: str = 'forecast',
    ):
        if isinstance(features, np.ndarray):
            features = torch.FloatTensor(features)
        if isinstance(labels, np.ndarray):
            labels = torch.FloatTensor(labels)
        self.features = features
        self.labels = labels
        self.seq_len = seq_len
        self.pred_seq_len = pred_seq_len
        self.task_name = task_name

        if self.features.shape[0] != self.labels.shape[0]:
            raise ValueError(
                f"features and labels length mismatch: "
                f"{self.features.shape[0]} vs "
                f"{self.labels.shape[0]}"
            )

        n = features.shape[0]
        if task_name == 'forecast':
            self._n_windows = (n - seq_len - pred_seq_len) // stride + 1
        else:
            self._n_windows = (n - seq_len) // stride + 1
        self._stride = stride

        if self._n_windows <= 0:
            need = seq_len + (pred_seq_len if task_name == 'forecast' else 0)
            raise ValueError(
                f'Data too short: {n} timesteps available, '
                f'need at least {need} (seq_len={seq_len}'
                + (f', pred_seq_len={pred_seq_len}' if task_name == 'forecast' else '')
                + ').'
            )

    def __len__(self) -> int:
        return self._n_windows

    def __getitem__(self, idx: int):
        t = idx * self._stride
        x = self.features[t:t + self.seq_len]

        if self.task_name == 'forecast':
            y = self.labels[t + self.seq_len : t + self.seq_len + self.pred_seq_len]
        elif self.task_name == 'classification':
            y = self.labels[t + self.seq_len - 1]
        elif self.task_name == 'anomaly_detection':
            y = self.labels[t:t + self.seq_len]
        elif self.task_name == 'imputation':
            mask = self.labels[t:t + self.seq_len].bool()
            return x, mask
        else:
            raise ValueError(f'Unknown task_name: {self.task_name}')

        return x, y


class LSTMPROTrainer:
    """
    Convenience wrapper combining TimeSeriesDataset construction and
    LSTMPRO training into a single call.

    Args:
        model: LSTMPRO model instance.
        train_features: Training features (n_timesteps, n_features).
        train_labels: Training labels (n_timesteps, n_outputs).
        test_features: Optional test features.
        test_labels: Optional test labels.
        seq_len: Input sequence length.
        pred_seq_len: Prediction sequence length (forecast only).
        stride: Window stride.
        task_name: Task type matching the model.
        batch_size: Batch size.
        shuffle: Whether to shuffle training data.
        epoch_size: Number of training epochs.
        learning_rate: Adam learning rate.
        early_stopping: Whether to stop when loss plateaus.
        early_stopping_patience: Patience for early stopping.
        conditional_variables: Conditional variable values (forecast only).
        device: Training device.
        save_path: Path to save the best model checkpoint.
        criterion: Optional custom loss function. Defaults to
            CrossEntropyLoss for classification, MSELoss otherwise.
        logger: Optional logger instance.

    Returns:
        dict: Training history with loss values per epoch.
    """
    def __init__(
        self,
        model: LSTMPRO,
        train_features: np.ndarray | torch.Tensor,
        train_labels: np.ndarray | torch.Tensor,
        test_features: Optional[np.ndarray | torch.Tensor] = None,
        test_labels: Optional[np.ndarray | torch.Tensor] = None,
        seq_len: int = 24,
        pred_seq_len: int = 1,
        stride: int = 1,
        task_name: str = 'forecast',
        batch_size: int = 16,
        shuffle: bool = True,
        epoch_size: int = 100,
        learning_rate: float = 1e-3,
        early_stopping: bool = False,
        early_stopping_patience: int = 10,
        teacher_forcing_ratio: float=0.3,
        conditional_variables: Optional[List[int]] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        save_path: Optional[str] = None,
        criterion: Optional[nn.Module] = None,
        logger=None,
    ):
        self.model = model
        self.task_name = task_name
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.epoch_size = epoch_size
        self.learning_rate = learning_rate
        self.early_stopping = early_stopping
        self.early_stopping_patience = early_stopping_patience
        self.teacher_forcing_ratio = teacher_forcing_ratio
        self.conditional_variables = conditional_variables
        self.device = device
        self.save_path = save_path
        self.logger = logger

        if criterion is not None:
            self.criterion = criterion
        elif task_name in ('classification', 'anomaly_detection'):
            self.criterion = nn.BCEWithLogitsLoss() if model.output_dim == 1 else nn.CrossEntropyLoss()
        else:
            self.criterion = nn.MSELoss()

        self.train_dataset = TimeSeriesDataset(
            train_features, train_labels,
            seq_len=seq_len, pred_seq_len=pred_seq_len,
            stride=stride, task_name=task_name,
        )
        self.test_dataset = None
        if test_features is not None and test_labels is not None:
            self.test_dataset = TimeSeriesDataset(
                test_features, test_labels,
                seq_len=seq_len, pred_seq_len=pred_seq_len,
                stride=stride, task_name=task_name,
            )

    def run(self) -> dict:
        """
        Execute the training loop.

        Returns:
            dict: Training history containing 'train_loss' and optionally 'test_loss'.
        """
        self.model.to(self.device)
        self.model.train()

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

        best_loss = float('inf')
        patience_counter = 0
        history = {'train_loss': []}
        if self.test_dataset is not None:
            history['test_loss'] = []

        for epoch in range(self.epoch_size):
            # ---- training ----
            self.model.train()
            epoch_loss = 0.0
            num_batches = 0
            train_loader = DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                shuffle=self.shuffle,
                drop_last=True,
            )

            pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{self.epoch_size}')
            for batch in pbar:
                optimizer.zero_grad()
                loss = self._compute_loss(batch, training=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += loss.item()
                num_batches += 1
                pbar.set_postfix({'loss': f'{loss.item():.6f}'})

            avg_loss = epoch_loss / num_batches
            history['train_loss'].append(avg_loss)
            msg = f'Epoch {epoch+1}/{self.epoch_size} - loss: {avg_loss:.6f}'

            # ---- optional evaluation ----
            if self.test_dataset is not None:
                self.model.eval()
                test_loss = 0.0
                test_batches = 0
                test_loader = DataLoader(
                    self.test_dataset,
                    batch_size=self.batch_size,
                    drop_last=True,
                )
                with torch.no_grad():
                    for batch in test_loader:
                        loss = self._compute_loss(batch, training=False)
                        test_loss += loss.item()
                        test_batches += 1

                avg_test_loss = test_loss / test_batches
                history['test_loss'].append(avg_test_loss)
                msg += f' - val_loss: {avg_test_loss:.6f}'

            if self.logger:
                self.logger.info(msg)

            # ---- early stopping ----
            val = history.get('test_loss', history['train_loss'])[-1]
            if self.early_stopping:
                if val < best_loss:
                    best_loss = val
                    patience_counter = 0
                    if self.save_path:
                        torch.save(self.model.state_dict(), self.save_path)
                else:
                    patience_counter += 1
                    if patience_counter >= self.early_stopping_patience:
                        if self.logger:
                            self.logger.info(f'Early stopping triggered at epoch {epoch+1}')
                        break

        if self.save_path and best_loss == float('inf') and not self.early_stopping:
            torch.save(self.model.state_dict(), self.save_path)

        return history

    def _compute_loss(self, batch, training: bool) -> torch.Tensor:
        """Compute the task-specific loss for one batch."""
        if self.task_name == 'imputation':
            x, mask = batch
            x, mask = x.to(self.device), mask.to(self.device)
            pred, _ = self.model(x, x_mask=mask)
            return self.criterion(pred[~mask], x[~mask])

        x, y = batch
        x, y = x.to(self.device), y.to(self.device)

        if self.task_name == 'forecast':
            pred = self.model(
                x,
                conditional_variables=self.conditional_variables,
                target=y if training else None,
                teacher_forcing_ratio=self.teacher_forcing_ratio if training else 0.0,
                training=training
            )
            return self.criterion(pred, y)

        if self.task_name == 'anomaly_detection':
            pred = self.model(x)
            y = self._format_classification_target(pred, y)
            if pred.shape[-1] == 1:
                return self.criterion(pred, y.float())
            # CrossEntropyLoss expects (N, C, seq_len), permute from (N, seq_len, C)
            return self.criterion(pred.permute(0, 2, 1), y.long())

        if self.task_name == 'classification':
            pred = self.model(x)
            y = self._format_classification_target(pred, y)
            return self.criterion(pred, y.float() if pred.shape[-1] == 1 else y.long())

        raise ValueError(f'Unknown task_name: {self.task_name}')

    @staticmethod
    def _format_classification_target(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Convert classification/anomaly target to class indices if needed. Handles 2D and 3D."""
        if pred.shape[-1] <= 1:
            return y.float()
        if y.shape[-1] == pred.shape[-1]:
            return y.argmax(dim=-1)
        if y.shape[-1] == 1:
            return y.squeeze(-1)
        return y


def train(
    model: LSTMPRO,
    train_data: Dataset,
    test_data: Optional[Dataset] = None,
    task_name: Literal['forecast', 'classification', 'anomaly_detection', 'imputation'] = 'forecast',
    batch_size: int = 16,
    shuffle: bool = True,
    epoch_size: int = 100,
    learning_rate: float = 1e-3,
    early_stopping: bool = False,
    early_stopping_patience: int = 10,
    conditional_variables: Optional[List[int]] = None,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    save_path: Optional[str] = None,
    criterion: Optional[nn.Module] = None,
    logger=None,
) -> dict:
    """
    Train an LSTMPRO model on time-series data from a PyTorch Dataset.

    Each batch yielded by the dataset should match the task:
      - forecast / classification / anomaly_detection: (x, y) tensors
      - imputation: (x, mask) tensors

    For convenience, see LSTMPROTrainer which accepts raw arrays and handles
    the dataset construction internally.

    Args:
        model: LSTMPRO model instance.
        train_data: Dataset yielding training batches.
        test_data: Optional Dataset for validation.
        task_name: One of 'forecast', 'classification', 'anomaly_detection', 'imputation'.
        batch_size: Batch size.
        shuffle: Whether to shuffle training data.
        epoch_size: Number of training epochs.
        learning_rate: Adam learning rate.
        early_stopping: Whether to stop when loss plateaus.
        early_stopping_patience: Patience for early stopping.
        conditional_variables: List of conditional variable values (forecast task only).
        device: Device to train on ('cpu' or 'cuda').
        save_path: Path to save the best model checkpoint.
        criterion: Optional custom loss function. Defaults to
            CrossEntropyLoss for classification, MSELoss otherwise.
        logger: Optional logger for progress logging.

    Returns:
        dict: Training history with 'train_loss' (and 'test_loss' if test_data provided).
    """
    model.to(device)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    if criterion is not None:
        loss_fn = criterion
    elif task_name in ('classification', 'anomaly_detection'):
        loss_fn = nn.BCEWithLogitsLoss() if model.output_dim == 1 else nn.CrossEntropyLoss()
    else:
        loss_fn = nn.MSELoss()

    best_loss = float('inf')
    patience_counter = 0
    history = {'train_loss': []}
    if test_data is not None:
        history['test_loss'] = []

    for epoch in range(epoch_size):
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        train_loader = DataLoader(
            train_data,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=True,
        )

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epoch_size}')
        for batch in pbar:
            optimizer.zero_grad()
            loss = _compute_loss_batch(model, loss_fn, batch, task_name,
                                       conditional_variables, device, training=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({'loss': f'{loss.item():.6f}'})

        avg_loss = epoch_loss / num_batches
        history['train_loss'].append(avg_loss)
        msg = f'Epoch {epoch+1}/{epoch_size} - loss: {avg_loss:.6f}'

        if test_data is not None:
            model.eval()
            test_loss = 0.0
            test_batches = 0
            test_loader = DataLoader(
                test_data,
                batch_size=batch_size,
                drop_last=True,
            )
            with torch.no_grad():
                for batch in test_loader:
                    loss = _compute_loss_batch(model, loss_fn, batch, task_name,
                                               conditional_variables, device, training=False)
                    test_loss += loss.item()
                    test_batches += 1

            avg_test_loss = test_loss / test_batches
            history['test_loss'].append(avg_test_loss)
            msg += f' - val_loss: {avg_test_loss:.6f}'

        if logger:
            logger.info(msg)

        val = history.get('test_loss', history['train_loss'])[-1]
        if early_stopping:
            if val < best_loss:
                best_loss = val
                patience_counter = 0
                if save_path:
                    torch.save(model.state_dict(), save_path)
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    if logger:
                        logger.info(f'Early stopping triggered at epoch {epoch+1}')
                    break

    if save_path and best_loss == float('inf') and not early_stopping:
        torch.save(model.state_dict(), save_path)

    return history


def _compute_loss_batch(
    model: LSTMPRO,
    loss_fn: nn.Module,
    batch,
    task_name: str,
    conditional_variables: Optional[List[int]],
    device: str,
    training: bool,
) -> torch.Tensor:
    """Compute task-specific loss for a single batch. Shared by train() and LSTMPROTrainer."""
    if task_name == 'imputation':
        x, mask = batch
        x, mask = x.to(device), mask.to(device)
        pred, _ = model(x, x_mask=mask)
        return loss_fn(pred[~mask], x[~mask])

    x, y = batch
    x, y = x.to(device), y.to(device)

    if task_name == 'forecast':
        pred = model(
            x,
            conditional_variables=conditional_variables,
            target=y if training else None,
            teacher_forcing_ratio=0.5 if training else 0.0,
        )
        return loss_fn(pred, y)

    if task_name == 'anomaly_detection':
        pred = model(x)
        if pred.shape[-1] == 1:
            return loss_fn(pred, y.float())
        # CrossEntropyLoss expects (N, C, seq_len), permute from (N, seq_len, C)
        if y.dim() == pred.dim() and y.shape[-1] == pred.shape[-1]:
            y = y.argmax(dim=-1)
        elif y.dim() == pred.dim() and y.shape[-1] == 1:
            y = y.squeeze(-1)
        return loss_fn(pred.permute(0, 2, 1), y.long())

    if task_name == 'classification':
        pred = model(x)
        # Convert target to class indices if it is one-hot or has a trailing dimension
        if pred.shape[-1] > 1:
            if y.dim() == 2 and y.shape[-1] == pred.shape[-1]:
                y = y.argmax(dim=-1)
            elif y.dim() == 2 and y.shape[-1] == 1:
                y = y.squeeze(-1)
            return loss_fn(pred, y.long())
        return loss_fn(pred, y.float())

    raise ValueError(f'Unknown task_name: {task_name}')


def _eval_forecast(model, features, labels, seq_len, pred_seq_len, device, cond_vars=None):
    dataset = TimeSeriesDataset(features, labels, seq_len=seq_len, pred_seq_len=pred_seq_len, task_name='forecast')
    loader = DataLoader(dataset, batch_size=16, drop_last=True)
    model.to(device).eval()
    all_pred, all_true = [], []
    kwargs = {'target': None, 'teacher_forcing_ratio': 0.0}
    if cond_vars is not None:
        kwargs['conditional_variables'] = cond_vars
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x, **kwargs)
            all_pred.append(pred.cpu())
            all_true.append(y.cpu())
    preds, trues = torch.cat(all_pred), torch.cat(all_true)
    return {'mae': (preds - trues).abs().mean().item(), 'rmse': ((preds - trues)**2).mean().sqrt().item()}

def _eval_cls(model, features, labels, seq_len, device):
    dataset = TimeSeriesDataset(features, labels, seq_len=seq_len, task_name=model.task_name)
    loader = DataLoader(dataset, batch_size=16, drop_last=True)
    model.to(device).eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            if pred.shape[-1] > 1:
                pred_cls = pred.argmax(dim=-1)
            else:
                pred_cls = (pred > 0).long().squeeze(-1)
            if y.shape[-1] == 1:
                y = y.squeeze(-1)
            correct += (pred_cls == y).sum().item()
            total += y.numel()
    return {'acc': correct / total}

def _eval_impute(model, features, masks, seq_len, device):
    dataset = TimeSeriesDataset(features, masks, seq_len=seq_len, task_name='imputation')
    loader = DataLoader(dataset, batch_size=16, drop_last=True)
    model.to(device).eval()
    all_mae, all_rmse = [], []
    with torch.no_grad():
        for x, mask in loader:
            x, mask = x.to(device), mask.to(device)
            pred, _ = model(x, x_mask=mask)
            masked = ~mask.bool()
            all_mae.append((pred[masked] - x[masked]).abs().mean().item())
            all_rmse.append(((pred[masked] - x[masked])**2).mean().sqrt().item())
    return {'mae': sum(all_mae)/len(all_mae), 'rmse': sum(all_rmse)/len(all_rmse)}


