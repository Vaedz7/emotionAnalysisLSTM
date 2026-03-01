from dataclasses import dataclass, field
from typing import List, Dict, Optional
from datetime import datetime
import numpy as np
from enum import Enum

EMOTION_NAMES = [
    'angry', 'disgusted', 'fearful', 'happy', 
    'neutral', 'sad', 'surprised', 'contempt', 'other'
]

POSITIVE_EMOTIONS = ['happy', 'surprised']
NEGATIVE_EMOTIONS = ['angry', 'disgusted', 'fearful', 'sad', 'contempt']
NEUTRAL_EMOTIONS = ['neutral', 'other']


@dataclass
class EmotionProbabilities:
    angry: float = 0.0
    disgusted: float = 0.0
    fearful: float = 0.0
    happy: float = 0.0
    neutral: float = 0.0
    sad: float = 0.0
    surprised: float = 0.0
    contempt: float = 0.0
    other: float = 0.0
    
    def to_array(self):
        return np.array([
            self.angry, self.disgusted, self.fearful, self.happy,
            self.neutral, self.sad, self.surprised, self.contempt, self.other
        ], dtype=np.float32)
    
    @classmethod
    def from_array(self, arr):
        return self(
            angry=float(arr[0]),
            disgusted=float(arr[1]),
            fearful=float(arr[2]),
            happy=float(arr[3]),
            neutral=float(arr[4]),
            sad=float(arr[5]),
            surprised=float(arr[6]),
            contempt=float(arr[7]),
            other=float(arr[8])
        )
    
    @classmethod
    def from_dict(self, dict):
        return self(**{k: dict.get(k, 0.0) for k in EMOTION_NAMES})
    
    def to_dict(self):
        return {name: getattr(self, name) for name in EMOTION_NAMES}
    
    @property
    def dominant_emotion(self):
        arr = self.to_array()
        return EMOTION_NAMES[np.argmax(arr)]
    
    @property
    def dominant_probability(self):
        return float(np.max(self.to_array()))
    
    @property
    def entropy(self):
        probs = self.to_array()
        probs = (probs + 1e-10) / probs.sum()
        return float(-np.sum(probs * np.log(probs)))
    
    @property
    def positive_ratio(self):
        return self.happy + self.surprised
    
    @property
    def negative_ratio(self):
        return self.angry + self.disgusted + self.fearful + self.sad + self.contempt
    
    @property 
    def valence(self):
        return self.positive_ratio - self.negative_ratio
    
@dataclass
class Utterance:
    utterance_id: int
    expected_emotion: str
    emotion_probabilities: EmotionProbabilities
    duration_seconds: float

    @property
    def expression_accuracy(self):
        probs = self.emotion_probabilities.to_dict()
        return probs.get(self.expected_emotion, 0.0)
    
    @property
    def expressed_expected(self):
        return self.emotion_probabilities.dominant_emotion == self.expected_emotion
    
    @property
    def dominant_emotion(self):
        return self.emotion_probabilities.dominant_emotion
    
@dataclass 
class Session:
    session_id: str
    user_id: str
    timestamp: datetime
    utterances: List[Utterance]
    
    @property
    def num_utterances(self):
        return len(self.utterances)
    
    def get_emotion_matrix(self):
        return np.array([u.emotion_probabilities.to_array() for u in self.utterances])
    
    def get_expected_emotions(self):
        return [u.expected_emotion for u in self.utterances]
    
    @property
    def mean_expression_accuracy(self):
        accuracies = [u.expression_accuracy for u in self.utterances]
        return float(np.mean(accuracies))
    
    @property
    def positive_expression_accuracy(self):
        positive_utterances = [u for u in self.utterances 
                             if u.expected_emotion in POSITIVE_EMOTIONS]
        if len(positive_utterances) == 0:
            return 0.0
        return float(np.mean([u.expression_accuracy for u in positive_utterances]))
    
    @property
    def negative_expression_accuracy(self):
        negative_utterances = [u for u in self.utterances 
                             if u.expected_emotion in NEGATIVE_EMOTIONS]
        if len(negative_utterances) == 0:
            return 0.0
        return float(np.mean([u.expression_accuracy for u in negative_utterances]))
    
@dataclass
class GroundTruthLabels:
    depression_severity: float # High Negative Emotions
    anxiety_severity: float # High Nervous/Fearful Emotions
    anhedonia_severity: float # Low Positive Emotions
    emotional_blunting_severity: float # Low Positive and Negative Emotions
    
    def to_array(self) -> np.ndarray:
        return np.array([
            self.depression_severity,
            self.anxiety_severity,
            self.anhedonia_severity,
            self.emotional_blunting_severity
        ], dtype=np.float32)
    
    @property
    def max_severity(self) -> float:
        return max(self.depression_severity, self.anxiety_severity,
                  self.anhedonia_severity, self.emotional_blunting_severity)
    
    @property
    def primary_condition(self) -> str:
        severities = {
            'depression': self.depression_severity,
            'anxiety': self.anxiety_severity,
            'anhedonia': self.anhedonia_severity,
            'emotional_blunting': self.emotional_blunting_severity
        }
        return max(severities, key=severities.get)

class TrajectoryType(Enum):
    HEALTHY = "healthy"
    CHRONIC = "chronic"
    WORSENING = "worsening"
    IMPROVING = "improving"

@dataclass
class SyntheticIndividual:
    user_id: str
    trajectory_type: TrajectoryType
    sessions: List[Session]
    labels: List[GroundTruthLabels]
    
    depression_trajectory: np.ndarray = None
    anxiety_trajectory: np.ndarray = None
    anhedonia_trajectory: np.ndarray = None
    blunting_trajectory: np.ndarray = None

    demographics: object = None
    
    @property
    def num_sessions(self) -> int:
        return len(self.sessions)
    
    def get_session_timestamps(self):
        return [s.timestamp for s in self.sessions]
    
    def get_time_deltas_days(self):
        timestamps = self.get_session_timestamps()
        deltas = []
        for i in range(1, len(timestamps)):
            delta = (timestamps[i] - timestamps[i-1]).total_seconds() / 86400
            deltas.append(delta)
        return np.array(deltas, dtype=np.float32)
    
    def get_days_since_first(self):
        timestamps = self.get_session_timestamps()
        first = timestamps[0]
        return np.array([
            (t - first).total_seconds() / 86400 for t in timestamps
        ], dtype=np.float32)