from data.schemas import EmotionProbabilities, Utterance, Session
from data.features import FeatureExtractor
from data.synthetic import generate_dataset
from datetime import datetime

extractor = FeatureExtractor()

probs = EmotionProbabilities(happy=0.7, neutral=0.2, sad=0.1)
utterances = [Utterance(i, 'happy', probs, 7) for i in range(10)]
session = Session('test', 'user', datetime.now(), utterances)

features = extractor.extract_session_features(session)
print(f"Feature dimension: {len(features)}")
print(f"Feature range: [{features.min():.3f}, {features.max():.3f}]")

t, v, test = generate_dataset(100)
print("Synthetic dataset generation successful.")
print(f"Train sessions: {len(t)}, Val sessions: {len(v)}, Test sessions: {len(test)}")
print("Random train user: ", t[0])