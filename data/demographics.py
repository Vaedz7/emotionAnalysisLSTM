import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple
from .schemas import EMOTION_NAMES

AGE_GROUPS = ['young_adult', 'middle_adult', 'older_adult']
GENDERS = ['male', 'female', 'nonbinary']
CULTURAL_CONTEXTS = [
    'western',
    'east_asian',
    'latin_american',
    'south_asian',
    'middle_eastern'
]


AGE_DISTRIBUTION = {
    'young_adult': 0.35,
    'middle_adult': 0.40,
    'older_adult': 0.25
}

GENDER_DISTRIBUTION = {
    'male': 0.5,
    'female': 0.5,
}

CULTURE_DISTRIBUTION = {
    'western': 0.40,
    'east_asian': 0.20,
    'latin_american': 0.20,
    'south_asian': 0.12,
    'middle_eastern': 0.08
}

DEMOGRAPHIC_FEATURE_DIM = 12

@dataclass
class Demographics:
    age_group: str
    gender: str
    cultural_context: str

    def to_feature_vector(self):
        features = []

        age_continuous = {
            'young_adult': 0.25,
            'middle_adult': 0.50,
            'older_adult': 0.80
        }
        features.append(age_continuous[self.age_group])
        for group in AGE_GROUPS:
            features.append(float(self.age_group == group))

        for g in GENDERS:
            features.append(float(self.gender == g))

        for c in CULTURAL_CONTEXTS:
            features.append(float(self.cultural_context == c))

        return np.array(features, dtype=np.float32)

    def to_dict(self):
        return {
            'age_group': self.age_group,
            'gender': self.gender,
            'cultural_context': self.cultural_context
        }

def sample_demographic(rng):
    age = rng.choice(
        list(AGE_DISTRIBUTION.keys()),
        p=list(AGE_DISTRIBUTION.values())
    )
    gender = rng.choice(
        list(GENDER_DISTRIBUTION.keys()),
        p=list(GENDER_DISTRIBUTION.values())
    )
    culture = rng.choice(
        list(CULTURE_DISTRIBUTION.keys()),
        p=list(CULTURE_DISTRIBUTION.values())
    )
    return Demographics(age_group=age, gender=gender, cultural_context=culture)

def get_emotion_modifiers(demographics):
    modifiers = np.ones(len(EMOTION_NAMES), dtype=np.float32)

    ANGRY = 0
    DISGUSTED = 1
    FEARFUL = 2
    HAPPY = 3
    NEUTRAL = 4
    SAD = 5
    SURPRISED = 6
    CONTEMPT = 7
    OTHER = 8

    if demographics.age_group == 'young_adult':
        modifiers[FEARFUL] *= 1.02
        modifiers[ANGRY] *= 1.02
        modifiers[SURPRISED] *= 1.03
    elif demographics.age_group == 'older_adult':
        modifiers[HAPPY] *= 0.97
        modifiers[SAD] *= 0.98
        modifiers[FEARFUL] *= 0.98
        modifiers[ANGRY] *= 0.98
        modifiers[NEUTRAL] *= 1.03
        modifiers[SURPRISED] *= 0.97

    if demographics.gender == 'male':
        modifiers[HAPPY] *= 0.94
        modifiers[SAD] *= 0.95
        modifiers[FEARFUL] *= 0.95
        modifiers[ANGRY] *= 1.03
        modifiers[CONTEMPT] *= 1.03
    elif demographics.gender == 'female':
        modifiers[HAPPY] *= 1.06
        modifiers[SAD] *= 1.05
        modifiers[FEARFUL] *= 1.05
        modifiers[ANGRY] *= 0.97
        modifiers[CONTEMPT] *= 0.97

    if demographics.cultural_context == 'western':
        modifiers[HAPPY] *= 1.05
        modifiers[NEUTRAL] *= 0.95
        modifiers[SURPRISED] *= 1.05
    elif demographics.cultural_context == 'east_asian':
        modifiers[HAPPY] *= 0.93
        modifiers[ANGRY] *= 0.97
        modifiers[NEUTRAL] *= 1.07
        modifiers[SURPRISED] *= 0.93
    elif demographics.cultural_context == 'latin_american':
        modifiers[HAPPY] *= 1.02
        modifiers[SAD] *= 1.02
        modifiers[ANGRY] *= 1.02
        modifiers[NEUTRAL] *= 0.97
    elif demographics.cultural_context == 'south_asian':
        modifiers[HAPPY] *= 0.98
        modifiers[ANGRY] *= 0.99
        modifiers[NEUTRAL] *= 1.02
    elif demographics.cultural_context == 'middle_eastern':
        modifiers[HAPPY] *= 1.01
        modifiers[ANGRY] *= 1.01

    return modifiers

def get_severity_adjustment(condition, demographics):
    adjustment = 0.0

    if condition == 'depression':
        if demographics.age_group == 'young_adult':
            adjustment += 0.05
        elif demographics.age_group == 'older_adult':
            adjustment -= 0.02
    elif condition == 'anxiety':
        if demographics.age_group == 'young_adult':
            adjustment += 0.04
        elif demographics.age_group == 'older_adult':
            adjustment -= 0.02
    elif condition == 'anhedonia':
        if demographics.age_group == 'older_adult':
            adjustment += 0.03
    elif condition == 'emotional_blunting':
        if demographics.age_group == 'older_adult':
            adjustment += 0.03

    if condition == 'depression':
        if demographics.gender == 'male':
            adjustment -= 0.01
        elif demographics.gender == 'female':
            adjustment += 0.03
    elif condition == 'anxiety':
        if demographics.gender == 'male':
            adjustment -= 0.02
        elif demographics.gender == 'female':
            adjustment += 0.03
    elif condition == 'emotional_blunting':
        if demographics.gender == 'male':
            adjustment += 0.02

    return adjustment