from dataclasses import dataclass
import torch

@dataclass
class ModelConfig:
    feature_dim: int = 90
    hidden_dim: int = 128
    num_lstm_layers: int = 2
    lstm_dropout: float = 0.3
    head_hidden_dim: int = 64
    head_dropout: float = 0.3
    num_conditions: int = 4
    baseline_window: int = 3
    max_sessions: int = 40


@dataclass
class TrainingConfig:
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    batch_size: int = 32
    num_epochs: int = 1000
    gradient_clip_norm: float = 1.0
    early_stopping_patience: int = 7
    checkpoint_dir: str = 'checkpoints'
    save_best_only: bool = True

device = 'cuda' if torch.cuda.is_available() else 'cpu'