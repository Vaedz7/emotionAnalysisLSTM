import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from typing import Tuple, Dict, Optional
from config import ModelConfig, device

class LSTMEncoder(nn.Module):    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.input_projection = nn.Sequential(nn.Linear(config.feature_dim, config.hidden_dim), nn.ReLU(), nn.Dropout(config.lstm_dropout))
        self.lstm = nn.LSTM(input_size=config.hidden_dim, hidden_size=config.hidden_dim, num_layers=config.num_lstm_layers, batch_first=True, dropout=config.lstm_dropout if config.num_lstm_layers > 1 else 0, bidirectional=False)
    
    def forward(self, features, lengths):
        batch_size = features.size(0)
        projected = self.input_projection(features)
        packed = pack_padded_sequence(projected, lengths.to(device), batch_first=True, enforce_sorted=False)
        packed_output, (h_n, c_n) = self.lstm(packed)
        all_hidden, _ = pad_packed_sequence(packed_output, batch_first=True)
        final_hidden = h_n[-1]
        return final_hidden, all_hidden


class PredictionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.shared = nn.Sequential(nn.Linear(config.hidden_dim, config.head_hidden_dim), nn.ReLU(), nn.Dropout(config.head_dropout))
        
        self.condition_heads = nn.ModuleDict({
            'depression': nn.Linear(config.head_hidden_dim, 1),
            'anxiety': nn.Linear(config.head_hidden_dim, 1),
            'anhedonia': nn.Linear(config.head_hidden_dim, 1),
            'emotional_blunting': nn.Linear(config.head_hidden_dim, 1)
        })
    
    def forward(self, encoding):
        shared_repr = self.shared(encoding)
        predictions = {}
        for condition, head in self.condition_heads.items():
            score = torch.sigmoid(head(shared_repr))
            predictions[condition] = score
        return predictions


class PredictionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = LSTMEncoder(config)
        self.predictor = PredictionHead(config)
    
    def forward(self, features, lengths, return_encoding=False):
        final_hidden, all_hidden = self.encoder(features, lengths)
        predictions = self.predictor(final_hidden)
        if return_encoding:
            predictions['encoding'] = final_hidden
            predictions['all_hidden'] = all_hidden
        return predictions
    
    def get_num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)