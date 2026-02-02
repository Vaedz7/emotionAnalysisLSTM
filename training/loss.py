import torch
import torch.nn as nn
from typing import Dict

class SimpleMultiTaskLoss(nn.Module):
    def __init__(self, condition_weights: Dict[str, float] = None):
        super().__init__()
        
        self.conditions = ['depression', 'anxiety', 'anhedonia', 'emotional_blunting']
        if condition_weights is None:
            condition_weights = {c: 1.0 for c in self.conditions} # weighted equally for simplicity
        self.weights = condition_weights
        
        self.mse = nn.MSELoss(reduction='none')
    
    def forward(self, predictions, labels):
        losses = {}
        total_loss = 0.0
        
        for i, condition in enumerate(self.conditions):
            pred = predictions[condition].squeeze(-1)
            target = labels[:, i]
            condition_loss = self.mse(pred, target).mean()
            losses[f'{condition}_loss'] = condition_loss
            total_loss += self.weights[condition] * condition_loss
        
        losses['total_loss'] = total_loss
        
        return losses