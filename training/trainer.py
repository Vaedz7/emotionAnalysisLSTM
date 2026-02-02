import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json
from config import ModelConfig, TrainingConfig
from models.lstm import PredictionModel
from .loss import SimpleMultiTaskLoss
from .metrics import compute_all_metrics


class Trainer:    
    def __init__(self, model, config, device='cpu'):
        self.model = model.to(device)
        self.config = config
        self.device = device
        
        self.criterion = SimpleMultiTaskLoss()

        self.optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.val_metrics: List[Dict] = []
        self.best_val_loss = float('inf')
        self.patience_counter = 0
    
    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch in train_loader:
            features = batch['features'].to(self.device)
            lengths = batch['lengths'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            self.optimizer.zero_grad()
            predictions = self.model(features, lengths)
            
            losses = self.criterion(predictions, labels)
            loss = losses['total_loss']
            
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.gradient_clip_norm
            )
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def validate(self, val_loader):
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        all_predictions = {'depression': [], 'anxiety': [], 'anhedonia': [], 'emotional_blunting': []}
        all_targets = {'depression': [], 'anxiety': [], 'anhedonia': [], 'emotional_blunting': []}
        
        with torch.no_grad():
            for batch in val_loader:
                features = batch['features'].to(self.device)
                lengths = batch['lengths'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                predictions = self.model(features, lengths)
                losses = self.criterion(predictions, labels)
                
                total_loss += losses['total_loss'].item()
                num_batches += 1
                
                conditions = ['depression', 'anxiety', 'anhedonia', 'emotional_blunting']
                for i, condition in enumerate(conditions):
                    all_predictions[condition].extend(predictions[condition].squeeze(-1).detach().cpu().numpy())
                    all_targets[condition].extend(labels[:, i].detach().cpu().numpy())
        
        for condition in all_predictions:
            all_predictions[condition] = np.array(all_predictions[condition])
            all_targets[condition] = np.array(all_targets[condition])
        
        metrics = compute_all_metrics(all_predictions, all_targets)
        
        return total_loss / num_batches, metrics
    
    def train(self, train_loader, val_loader, logging=True):
        for epoch in range(self.config.num_epochs):
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            
            val_loss, val_metrics = self.validate(val_loader)
            self.val_losses.append(val_loss)
            self.val_metrics.append(val_metrics)
            
            if logging:
                avg_r = val_metrics['average']['pearson_r']
                avg_mae = val_metrics['average']['mae']
                print(f"Epoch {epoch+1}/{self.config.num_epochs}: "
                      f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
                      f"avg_r={avg_r:.3f}, avg_mae={avg_mae:.3f}")
            
            loss_data = {
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'avg_r': float(avg_r),
                'avg_mae': float(avg_mae)
            }
            loss_file = Path(self.config.checkpoint_dir) / 'losses.jsonl'
            with open(loss_file, 'a') as f:
                f.write(json.dumps(loss_data) + '\n')

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                
                if self.config.save_best_only:
                    self.save_checkpoint('model.pt')
            else:
                self.patience_counter += 1
            
            if self.patience_counter >= self.config.early_stopping_patience:
                if logging:
                    print(f"Early stopping triggered at epoch {epoch+1}")
                break
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_metrics': self.val_metrics,
            'best_val_loss': self.best_val_loss
        }
    
    def save_checkpoint(self, filename):
        path = Path(self.config.checkpoint_dir)
        path.mkdir(exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss
        }
        
        torch.save(checkpoint, path / filename)
    
    def load_checkpoint(self, filename):
        path = Path(self.config.checkpoint_dir) / filename
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        self.best_val_loss = checkpoint['best_val_loss']