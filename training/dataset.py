import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict
import numpy as np
from data.schemas import SyntheticIndividual
from data.features import FeatureExtractor, FeatureNormalizer

class MentalHealthDataset(Dataset):
    def __init__(self, individuals, feature_extractor, normalizer, max_sessions, include_demographics=False):
        self.individuals = individuals
        self.extractor = feature_extractor
        self.normalizer = normalizer
        self.max_sessions = max_sessions
        self.include_demographics = include_demographics
    
    def __len__(self):
        return len(self.individuals)
    
    def __getitem__(self, id):
        individual = self.individuals[id]
        
        if self.include_demographics and individual.demographics is not None:
            features, time_deltas = self.extractor.extract_features_for_individual_with_demographics(
                individual.sessions, individual.demographics
            )
        else:
            features, time_deltas = self.extractor.extract_features_for_individual(
                individual.sessions
            )

        features = self.normalizer.transform(features)
        final_labels = individual.labels[-1].to_array()
        trajectory_type = individual.trajectory_type.value

        num_sessions = min(len(features), self.max_sessions)
        features = features[:num_sessions]
        time_deltas = time_deltas[:num_sessions]
        
        return {
            'features': torch.tensor(features, dtype=torch.float32),
            'time_deltas': torch.tensor(time_deltas, dtype=torch.float32),
            'labels': torch.tensor(final_labels, dtype=torch.float32),
            'length': torch.tensor(num_sessions, dtype=torch.long),
            'user_id': individual.user_id,
            'trajectory_type': trajectory_type
        }


def collate(batch):
    max_len = max(item['length'].item() for item in batch)
    batch_size = len(batch)
    feature_dim = batch[0]['features'].shape[-1]
    
    padded_features = torch.zeros(batch_size, max_len, feature_dim)
    padded_time_deltas = torch.zeros(batch_size, max_len)
    lengths = torch.zeros(batch_size, dtype=torch.long)
    labels = torch.zeros(batch_size, 4)
    
    user_ids = []
    trajectory_types = []
    
    for i, item in enumerate(batch):
        length = item['length'].item()
        padded_features[i, :length] = item['features']
        padded_time_deltas[i, :length] = item['time_deltas']
        lengths[i] = length
        labels[i] = item['labels']
        user_ids.append(item['user_id'])
        trajectory_types.append(item['trajectory_type'])
    
    return {
        'features': padded_features,
        'time_deltas': padded_time_deltas,
        'lengths': lengths,
        'labels': labels,
        'user_ids': user_ids,
        'trajectory_types': trajectory_types
    }


def create_data_loaders(train_individuals, val_individuals, feature_extractor, batch_size=32, include_demographics=False):
    all_train_features = []
    for i in train_individuals:
        if include_demographics and i.demographics is not None:
            features, _ = feature_extractor.extract_features_for_individual_with_demographics(
                i.sessions, i.demographics
            )
        else:
            features, _ = feature_extractor.extract_features_for_individual(i.sessions)
        all_train_features.append(features)
    
    all_train_features = np.vstack(all_train_features)
    
    normalizer = FeatureNormalizer()
    normalizer.fit(all_train_features)
    
    train_dataset = MentalHealthDataset(train_individuals, feature_extractor, normalizer, max_sessions=40, include_demographics=include_demographics)
    val_dataset = MentalHealthDataset(val_individuals, feature_extractor, normalizer, max_sessions=40, include_demographics=include_demographics)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate, num_workers=0)
    
    return train_loader, val_loader, normalizer