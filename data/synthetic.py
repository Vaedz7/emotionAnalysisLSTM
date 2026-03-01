import numpy as np
from typing import List, Tuple, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum
from .schemas import TrajectoryType, EmotionProbabilities, Utterance, Session, GroundTruthLabels, SyntheticIndividual, EMOTION_NAMES
from .demographics import Demographics, sample_demographic, get_emotion_modifiers, get_severity_adjustment

@dataclass
class TrajectoryParams:
    initial_severity: float
    final_severity: float
    noise_std: float
    autocorrelation: float
    trajectory_shape: str


class TrajectoryGenerator:
    TRAJECTORY_PARAMS = {
        TrajectoryType.HEALTHY: TrajectoryParams(
            initial_severity=0.1,
            final_severity=0.1,
            noise_std=0.05,
            autocorrelation=0.3,
            trajectory_shape='constant'
        ),
        TrajectoryType.CHRONIC: TrajectoryParams(
            initial_severity=0.6,
            final_severity=0.6,
            noise_std=0.08,
            autocorrelation=0.5,
            trajectory_shape='constant'
        ),
        TrajectoryType.WORSENING: TrajectoryParams(
            initial_severity=0.2,
            final_severity=0.7,
            noise_std=0.08,
            autocorrelation=0.4,
            trajectory_shape='linear'
        ),
        TrajectoryType.IMPROVING: TrajectoryParams(
            initial_severity=0.7,
            final_severity=0.2,
            noise_std=0.08,
            autocorrelation=0.4,
            trajectory_shape='exponential'
        ),
    }
    
    def __init__(self, seed=None):
        self.rng = np.random.RandomState(seed)
    
    def generate(self, num_sessions, trajectory_type):
        params = self.TRAJECTORY_PARAMS[trajectory_type]

        if params.trajectory_shape == 'linear':
            base = np.linspace(params.initial_severity, params.final_severity, num_sessions)  
        elif params.trajectory_shape == 'exponential':
            t = np.linspace(0, 4, num_sessions)
            if params.initial_severity > params.final_severity:
                base = params.final_severity + ((params.initial_severity - params.final_severity) * np.exp(-t))
            else:
                base = params.initial_severity + ((params.final_severity - params.initial_severity) * (1 - np.exp(-t)))
        else:
            base = np.ones(num_sessions) * params.initial_severity
        
        noise = self._generate_ar_noise(num_sessions, params.noise_std, params.autocorrelation)
        trajectory = base + noise
        trajectory = np.clip(trajectory, 0.0, 1.0)
        return trajectory.astype(np.float32)
    
    def _generate_ar_noise(self, length, std, autocorr):
        noise = np.zeros(length)
        innovation_std = std * np.sqrt(1 - autocorr**2)
        noise[0] = self.rng.normal(0, std)
        for i in range(1, length):
            noise[i] = autocorr * noise[i-1] + self.rng.normal(0, innovation_std)
        return noise
    
class EmotionGenerator:
    def __init__(self, seed=None, ser_accuracy=0.72):
        self.rng = np.random.RandomState(seed)
        self.ser_accuracy = ser_accuracy
        self.emotion_names = EMOTION_NAMES
        self.confusion_matrix = self._create_confusion_matrix()
    
    def _create_confusion_matrix(self):
        n = len(self.emotion_names)
        cm = np.eye(n) * self.ser_accuracy
        
        remaining = 1 - self.ser_accuracy

        confusions = [
            ('angry', 'disgusted', 0.25),
            ('angry', 'contempt', 0.20),
            ('angry', 'neutral', 0.15),

            ('disgusted', 'angry', 0.25),
            ('disgusted', 'contempt', 0.20),
            ('disgusted', 'neutral', 0.15),
            
            ('fearful', 'surprised', 0.30),
            ('fearful', 'sad', 0.15),
            ('fearful', 'neutral', 0.15),
            
            ('happy', 'surprised', 0.25),
            ('happy', 'neutral', 0.20),
            
            ('sad', 'neutral', 0.25),
            ('sad', 'fearful', 0.15),
            
            ('surprised', 'fearful', 0.25),
            ('surprised', 'happy', 0.20),
            
            ('contempt', 'angry', 0.25),
            ('contempt', 'disgusted', 0.20),
            ('contempt', 'neutral', 0.15),
            
            ('neutral', 'sad', 0.15),
            ('neutral', 'other', 0.15),
            
            ('other', 'neutral', 0.40),
        ]
        
        for true_emotion, confused, proportion in confusions:
            true_id = self.emotion_names.index(true_emotion)
            confused_id = self.emotion_names.index(confused)
            cm[true_id, confused_id] = remaining * proportion

        for i in range(n):
            row_sum = cm[i].sum()
            if row_sum < 1.0:
                deficit = 1.0 - row_sum
                for j in range(n):
                    if i != j:
                        cm[i, j] += deficit / (n - 1)
    
        cm = cm / cm.sum(axis=1, keepdims=True)    
        return cm
    
    def generate(self, expected_emotion, depression, anxiety, anhedonia, blunting, demographics=None):
        probs = np.zeros(len(self.emotion_names))
        expected_id = self.emotion_names.index(expected_emotion)
        base_accuracy = 0.75 + self.rng.uniform(-0.1, 0.1)
        probs[expected_id] = base_accuracy
        remaining = 1.0 - base_accuracy
        neutral_id = self.emotion_names.index('neutral')
        sad_id = self.emotion_names.index('sad')
        fearful_id = self.emotion_names.index('fearful')
        surprised_id = self.emotion_names.index('surprised')
        happy_id = self.emotion_names.index('happy')

        probs[neutral_id] += remaining * 0.4
        for i in range(len(probs)):
            if i != expected_id and i != neutral_id:
                probs[i] += remaining * 0.6 / (len(probs) - 2)
        
        # Depression effects
        if depression > 0.1:
            # Reduce positive expression
            if expected_id == happy_id:
                reduction = depression * 0.5  # Up to 50% reduction
                probs[happy_id] *= (1 - reduction)
                probs[neutral_id] += reduction * 0.5
                probs[sad_id] += reduction * 0.3
                probs[fearful_id] += reduction * 0.2

            probs[sad_id] += depression * 0.1
        
        # Anxiety effects  
        if anxiety > 0.1:
            probs[fearful_id] += anxiety * 0.15
            probs[surprised_id] += anxiety * 0.1

            if expected_id == neutral_id:
                probs[neutral_id] *= (1 - anxiety * 0.3)
                probs[fearful_id] += anxiety * 0.2
        
        # Anhedonia effects
        if anhedonia > 0.1:
            if expected_id == happy_id:
                reduction = anhedonia * 0.6
                probs[happy_id] *= (1 - reduction)
                probs[neutral_id] += reduction * 0.7
                probs[sad_id] += reduction * 0.2
        
        # Emotional blunting effects
        if blunting > 0.2:
            for i in range(len(probs)):
                if i != neutral_id:
                    shift = probs[i] * blunting * 0.4
                    probs[i] -= shift
                    probs[neutral_id] += shift
        
        if demographics is not None:
            probs = probs * demographics
            probs = np.maximum(probs, 0.001)  # Prevent zeros
            probs = probs / probs.sum()         # Renormalize

        # Add confusion (from SER model inaccuracies)
        confused_probs = np.zeros_like(probs)
        for i in range(len(probs)):
            confused_probs += probs[i] * self.confusion_matrix[i]
        
        noise = self.rng.normal(0, 0.03, len(probs))
        confused_probs += noise
        
        confused_probs = np.maximum(confused_probs, 0.001)
        confused_probs = confused_probs / confused_probs.sum()
        
        return EmotionProbabilities.from_array(confused_probs)
    
class SyntheticDataGenerator:
    TRAJECTORY_DISTRIBUTION = {
        TrajectoryType.HEALTHY: 0.35,
        TrajectoryType.CHRONIC: 0.25,
        TrajectoryType.WORSENING: 0.20,
        TrajectoryType.IMPROVING: 0.20,
    }
    
    def __init__(self, seed=None, include_demographics=False):
        self.rng = np.random.RandomState(seed)
        self.trajectory_gen = TrajectoryGenerator(seed)
        self.emotion_gen = EmotionGenerator(seed)
        self.include_demographics = include_demographics
    
    def generate_dataset(self, num_individuals, min_sessions=8, max_sessions=30, utterances_per_session=12):
        individuals = []   
        for i in range(num_individuals):
            individual = self._generate_individual(
                user_id=f"user_{i:05d}",
                min_sessions=min_sessions,
                max_sessions=max_sessions,
                utterances_per_session=utterances_per_session
            )
            individuals.append(individual)
        return individuals
    
    def _sample_trajectory_type(self):
        types = list(self.TRAJECTORY_DISTRIBUTION.keys())
        probs = list(self.TRAJECTORY_DISTRIBUTION.values())
        return self.rng.choice(types, p=probs)
    
    def _generate_individual(self, user_id, min_sessions, max_sessions, utterances_per_session):
        trajectory_type = self._sample_trajectory_type()
        num_sessions = self.rng.randint(min_sessions, max_sessions + 1)

        demographics = None
        demographic_modifiers = None
        if self.include_demographics:
            demographics = sample_demographic(self.rng)
            demographic_modifiers = get_emotion_modifiers(demographics)

        depression_traj = self.trajectory_gen.generate(num_sessions, trajectory_type)
        
        if self.rng.random() < 0.5:
            anxiety_traj = self.trajectory_gen.generate(num_sessions, trajectory_type)
            anxiety_traj = 0.6 * anxiety_traj + 0.4 * depression_traj
            anxiety_traj = np.clip(anxiety_traj, 0, 1)
        else:
            anxiety_traj = self.trajectory_gen.generate(
                num_sessions, TrajectoryType.HEALTHY
            )
        
        anhedonia_traj = 0.7 * depression_traj + 0.3 * self.rng.uniform(0, 0.3, num_sessions)
        anhedonia_traj = np.clip(anhedonia_traj, 0, 1)
        
        blunting_traj = 0.4 * depression_traj + 0.4 * anhedonia_traj + 0.2 * self.rng.uniform(0, 0.3, num_sessions)
        blunting_traj = np.clip(blunting_traj, 0, 1)

        if self.include_demographics and demographics is not None:
            dep_adj = get_severity_adjustment('depression', demographics)
            anx_adj = get_severity_adjustment('anxiety', demographics)
            anh_adj = get_severity_adjustment('anhedonia', demographics)
            blu_adj = get_severity_adjustment('emotional_blunting', demographics)
            
            depression_traj = np.clip(depression_traj + dep_adj, 0, 1)
            anxiety_traj = np.clip(anxiety_traj + anx_adj, 0, 1)
            anhedonia_traj = np.clip(anhedonia_traj + anh_adj, 0, 1)
            blunting_traj = np.clip(blunting_traj + blu_adj, 0, 1)
        
        timestamps = self._generate_timestamps(num_sessions)
        
        sessions = []
        labels = []
        for id in range(num_sessions):
            session, label = self._generate_session(user_id=user_id, session_id=id, timestamp=timestamps[id], depression=depression_traj[id], anxiety=anxiety_traj[id], anhedonia=anhedonia_traj[id], blunting=blunting_traj[id], num_utterances=utterances_per_session, demographic_modifiers=demographic_modifiers)
            sessions.append(session)
            labels.append(label)
        
        return SyntheticIndividual(user_id=user_id, trajectory_type=trajectory_type, sessions=sessions, labels=labels, depression_trajectory=depression_traj, anxiety_trajectory=anxiety_traj, anhedonia_trajectory=anhedonia_traj, blunting_trajectory=blunting_traj, demographics=demographics)
    
    def _generate_timestamps(self, num_sessions):
        start = datetime(2025, 1, 1)
        timestamps = [start]
        for i in range(num_sessions - 1):
            if self.rng.random() < 0.85:
                gap_days = self.rng.uniform(3, 14)
            else:
                gap_days = self.rng.uniform(14, 30)
            next_time = timestamps[-1] + timedelta(days=gap_days)
            timestamps.append(next_time)
        return timestamps
    
    def _generate_session(self, user_id, session_id, timestamp, depression, anxiety, anhedonia, blunting, num_utterances, demographic_modifiers=None):
        prompt_emotions = self._select_prompt_emotions(num_utterances)
        
        utterances = []
        for utt_id, expected in enumerate(prompt_emotions):
            emotion_probs = self.emotion_gen.generate(expected_emotion=expected, depression=depression, anxiety=anxiety, anhedonia=anhedonia, blunting=blunting, demographics=demographic_modifiers)
            utterance = Utterance(utterance_id=utt_id, expected_emotion=expected, emotion_probabilities=emotion_probs, duration_seconds=self.rng.uniform(2.0, 5.0))
            utterances.append(utterance)
        
        session = Session(session_id=f"{user_id}_session_{session_id:03d}", user_id=user_id, timestamp=timestamp, utterances=utterances)
        labels = GroundTruthLabels(depression_severity=depression, anxiety_severity=anxiety, anhedonia_severity=anhedonia, emotional_blunting_severity=blunting)
        return session, labels
    
    def _select_prompt_emotions(self, num_utterances):
        core = ['happy', 'sad', 'angry', 'fearful', 'neutral']
        additional = ['disgusted', 'surprised', 'contempt']
        prompts = []
        prompts.extend(core)
        remaining = num_utterances - len(core)
        for i in range(remaining):
            if self.rng.random() < 0.6:
                prompts.append(self.rng.choice(core))
            else:
                prompts.append(self.rng.choice(additional))
        self.rng.shuffle(prompts)
        return prompts


def generate_dataset(num_individuals, train_ratio=0.7, val_ratio=0.15, seed=None, include_demographics=False):
    generator = SyntheticDataGenerator(seed=seed, include_demographics=include_demographics)
    rng = np.random.RandomState(seed)
    all_individuals = generator.generate_dataset(num_individuals)
    rng.shuffle(all_individuals)

    num_train = int(num_individuals * train_ratio)
    num_val = int(num_individuals * val_ratio)
    
    train_data = all_individuals[:num_train]
    val_data = all_individuals[num_train:num_train + num_val]
    test_data = all_individuals[num_train + num_val:]
    
    return train_data, val_data, test_data