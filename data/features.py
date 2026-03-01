import numpy as np
from typing import List, Dict, Tuple
from .schemas import Session, Utterance, EMOTION_NAMES, POSITIVE_EMOTIONS, NEGATIVE_EMOTIONS, EmotionProbabilities
from datetime import datetime
from .demographics import DEMOGRAPHIC_FEATURE_DIM


class FeatureExtractor:
    def __init__(self):
        self.emotion_names = EMOTION_NAMES
        self.num_emotions = len(EMOTION_NAMES)
        self.positive_indices = [EMOTION_NAMES.index(e) for e in POSITIVE_EMOTIONS]
        self.negative_indices = [EMOTION_NAMES.index(e) for e in NEGATIVE_EMOTIONS]
        self.neutral_id = EMOTION_NAMES.index('neutral')
        self._feature_dim = None
    
    @property
    def feature_dim(self):
        if self._feature_dim is None:
            dummy = self._create_dummy_session()
            features = self.extract_session_features(dummy)
            self._feature_dim = len(features)
        return self._feature_dim
    
    def _create_dummy_session(self):
        probs = EmotionProbabilities(neutral=1.0)
        utterances = [
            Utterance(i, 'neutral', probs, 3) for i in range(5)
        ]
        return Session('dummy', 'dummy', datetime.now(), utterances)
    
    def extract_utterance_features(self, utterance):
        probs = utterance.emotion_probabilities.to_array()
        features = []
        features.extend(probs)
        features.append(utterance.emotion_probabilities.entropy)
        features.append(utterance.expression_accuracy)
        features.append(float(utterance.expressed_expected))

        expected_id = self.emotion_names.index(utterance.expected_emotion)
        dominant_id = self.emotion_names.index(utterance.dominant_emotion)
        margin = probs[dominant_id] - probs[expected_id]
        features.append(margin)
        
        dominant_onehot = np.zeros(self.num_emotions)
        dominant_onehot[dominant_id] = 1.0
        features.extend(dominant_onehot)
        
        pos_prob = probs[self.positive_indices].sum()
        neg_prob = probs[self.negative_indices].sum()
        valence = pos_prob - neg_prob
        features.extend([pos_prob, neg_prob, valence])
        features.append(probs[self.neutral_id])
        
        return np.array(features, dtype=np.float32)
    
    def extract_session_features(self, session):
        utterance_features = np.array([
            self.extract_utterance_features(u) for u in session.utterances
        ])

        emotion_matrix = session.get_emotion_matrix()
        
        aggregated = []
        aggregated.extend(np.mean(utterance_features, axis=0))
        aggregated.extend(np.std(utterance_features, axis=0))
        for i in range(self.num_emotions):
            emotion_probs = emotion_matrix[:, i]
            aggregated.extend([
                np.min(emotion_probs),
                np.max(emotion_probs),
            ])

        for emotion in self.emotion_names:
            relevant = [u for u in session.utterances if u.expected_emotion == emotion]
            if relevant:
                accuracies = [u.expression_accuracy for u in relevant]
                aggregated.append(np.mean(accuracies))
            else:
                aggregated.append(0.5)
        
        happy_prompts = [u for u in session.utterances if u.expected_emotion == 'happy']
        if happy_prompts:
            happy_matrix = np.array([u.emotion_probabilities.to_array() for u in happy_prompts])
            happy_to_neutral = np.mean(happy_matrix[:, self.neutral_id])
            happy_to_sad = np.mean(happy_matrix[:, self.emotion_names.index('sad')])
            aggregated.extend([happy_to_neutral, happy_to_sad])
        else:
            aggregated.extend([0.0, 0.0])
        
        if len(emotion_matrix) > 2:
            pos_probs = emotion_matrix[:, self.positive_indices].sum(axis=1)
            neg_probs = emotion_matrix[:, self.negative_indices].sum(axis=1)
            valence_series = pos_probs - neg_probs

            x = np.arange(len(valence_series))
            slope = np.polyfit(x, valence_series, 1)[0] if len(valence_series) > 1 else 0
            aggregated.append(slope)
            
            diffs = np.diff(valence_series)
            mssd = np.mean(diffs ** 2) if len(diffs) > 0 else 0
            aggregated.append(mssd)
            
            if len(valence_series) > 2:
                autocorr = np.corrcoef(valence_series[:-1], valence_series[1:])[0, 1]
                autocorr = 0.0 if np.isnan(autocorr) else autocorr
            else:
                autocorr = 0.0
            aggregated.append(autocorr)
        else:
            aggregated.extend([0.0, 0.0, 0.0])

        aggregated.append(session.mean_expression_accuracy)
        
        pos_acc = session.positive_expression_accuracy
        neg_acc = session.negative_expression_accuracy
        aggregated.extend([pos_acc, neg_acc, neg_acc - pos_acc])
        
        entropies = [u.emotion_probabilities.entropy for u in session.utterances]
        aggregated.append(np.mean(entropies))
        
        neutral_dominant = sum(
            1 for u in session.utterances 
            if u.emotion_probabilities.dominant_emotion == 'neutral'
        ) / len(session.utterances)
        aggregated.append(neutral_dominant)
        
        return np.array(aggregated, dtype=np.float32)
    
    def extract_features_for_individual(self, sessions):
        features = []
        time_deltas = [0.0]
        for i, session in enumerate(sessions):
            features.append(self.extract_session_features(session))
            
            if i > 0:
                delta = (session.timestamp - sessions[i-1].timestamp).total_seconds()
                delta_days = delta / 86400
                time_deltas.append(delta_days)
        
        return np.array(features, dtype=np.float32), np.array(time_deltas, dtype=np.float32)
    
    def extract_features_for_individual_with_demographics(self, sessions, demographics):
        base_features, time_deltas = self.extract_features_for_individual(sessions)
        demo_vector = demographics.to_feature_vector()  # Shape: (12,)
        num_sessions = base_features.shape[0]
        demo_tiled = np.tile(demo_vector, (num_sessions, 1))  # Shape: (num_sessions, 12)
        combined = np.concatenate([base_features, demo_tiled], axis=1)
        return combined.astype(np.float32), time_deltas
    
    @property
    def demographic_feature_dim(self):
        return self.feature_dim + DEMOGRAPHIC_FEATURE_DIM
    
class FeatureNormalizer:
    def __init__(self):
        self.mean = None
        self.std = None
        self.fitted = False
    
    def fit(self, features):
        if features.ndim == 3:
            # [batch, seq_len, features] -> flatten to [batch*seq_len, features]
            features = features.reshape(-1, features.shape[-1])
        self.mean = np.mean(features, axis=0)
        self.std = np.std(features, axis=0)
        self.std[self.std < 1e-6] = 1.0 # make sure division is not by zero (rounding)
        self.fitted = True
    
    def transform(self, features):
        if not self.fitted:
            features = self.fit(features)
        return (features - self.mean) / self.std
    
    def fit_transform(self, features):
        self.fit(features)
        return self.transform(features)
    
    def save(self, path):
        np.savez(path, mean=self.mean, std=self.std)
    
    def load(self, path):
        data = np.load(path)
        self.mean = data['mean']
        self.std = data['std']
        self.fitted = True