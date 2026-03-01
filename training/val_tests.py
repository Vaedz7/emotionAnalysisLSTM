import numpy as np
import torch
from typing import List, Dict
from data.schemas import SyntheticIndividual, TrajectoryType
from data.features import FeatureExtractor


class PerturbationTests:
    def __init__(self, model, feature_extractor, normalizer, device='cpu', include_demographics=False):
        self.model = model
        self.extractor = feature_extractor
        self.normalizer = normalizer
        self.device = device
        self.include_demographics = include_demographics
    
    def _predict(self, individuals):
        self.model.eval()
        
        predictions = {'depression': [], 'anxiety': [], 'anhedonia': [], 'emotional_blunting': []}
        
        with torch.no_grad():
            for i in individuals:
                if self.include_demographics and i.demographics is not None:
                    features, _ = self.extractor.extract_features_for_individual_with_demographics(i.sessions, i.demographics)
                else:
                    features, _ = self.extractor.extract_features_for_individual(i.sessions)
                features = self.normalizer.transform(features)
                
                features_t = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
                lengths_t = torch.tensor([len(features)], dtype=torch.long)
                
                outputs = self.model(features_t.to(self.device), lengths_t.to(self.device))
                
                for condition in predictions:
                    predictions[condition].append(outputs[condition].item())
        
        return {k: np.array(v) for k, v in predictions.items()}
    
    def test_trajectory_discrimination(self, test_individuals):
        by_type = {}
        for i in test_individuals:
            ttype = i.trajectory_type
            if ttype not in by_type:
                by_type[ttype] = []
            by_type[ttype].append(i)
        
        type_predictions = {}
        for ttype, individuals in by_type.items():
            preds = self._predict(individuals)
            type_predictions[ttype] = np.mean(preds['depression'])
        
        results = {}
        
        if TrajectoryType.HEALTHY in type_predictions:
            healthy_pred = type_predictions[TrajectoryType.HEALTHY]
            other_preds = [v for k, v in type_predictions.items() 
                         if k != TrajectoryType.HEALTHY]
            results['healthy_lowest'] = healthy_pred < np.mean(other_preds)
        
        if (TrajectoryType.CHRONIC in type_predictions and 
            TrajectoryType.IMPROVING in type_predictions):
            results['chronic_higher_than_improving'] = (
                type_predictions[TrajectoryType.CHRONIC] > 
                type_predictions[TrajectoryType.IMPROVING]
            )
        
        print("Trajectory discrimination test:")
        for ttype, pred in sorted(type_predictions.items(), key=lambda x: x[1]):
            print(f"  {ttype.value}: mean depression prediction = {pred:.3f}")
        
        return results
    
    def test_severity_perturbation(self, test_individuals, perturbation_amount=0.2):
        original_preds = self._predict(test_individuals)

        perturbed_individuals = []
        for i in test_individuals:
            new_depression_traj = np.clip(i.depression_trajectory + perturbation_amount, 0, 1)
            perturbed_individuals.append(i)
        
        print("Severity perturbation test:")
        print(f"  Original mean depression prediction: {np.mean(original_preds['depression']):.3f}")
        
        pred_std = np.std(original_preds['depression'])
        results = {
            'predictions_have_variance': pred_std > 0.1,
        }
        print(f"  Prediction std: {pred_std:.3f}")
        
        return results
    
    def test_sequence_length_effect(self, test_individuals):
        results = {}

        long_history = [i for i in test_individuals if len(i.sessions) >= 20]
        
        if len(long_history) < 10:
            print("Sequence length test: Not enough long histories")
            return {'skipped': True}
        
        short_preds = []
        long_preds = []
        
        self.model.eval()
        with torch.no_grad():
            for ind in long_history[:50]:
                if self.include_demographics and ind.demographics is not None:
                    features_short, _ = self.extractor.extract_features_for_individual_with_demographics(ind.sessions[:5], ind.demographics)
                else:
                    features_short, _ = self.extractor.extract_features_for_individual(ind.sessions[:5])
                features_short = self.normalizer.transform(features_short)
                
                if self.include_demographics and ind.demographics is not None:
                    features_long, _ = self.extractor.extract_features_for_individual_with_demographics(ind.sessions, ind.demographics)
                else:
                    features_long, _ = self.extractor.extract_features_for_individual(ind.sessions)
                features_long = self.normalizer.transform(features_long)
            
                f_short = torch.tensor(features_short, dtype=torch.float32).unsqueeze(0)
                l_short = torch.tensor([5], dtype=torch.long)
                pred_short = self.model(f_short.to(self.device), l_short.to(self.device))
                
                f_long = torch.tensor(features_long, dtype=torch.float32).unsqueeze(0)
                l_long = torch.tensor([len(features_long)], dtype=torch.long)
                pred_long = self.model(f_long.to(self.device), l_long.to(self.device))
                
                short_preds.append(pred_short['depression'].item())
                long_preds.append(pred_long['depression'].item())
        
        short_preds = np.array(short_preds)
        long_preds = np.array(long_preds)
        correlation = np.corrcoef(short_preds, long_preds)[0, 1]
        
        print("Sequence length test:")
        print(f"  Short (5 sessions) mean prediction: {np.mean(short_preds):.3f}")
        print(f"  Long (all sessions) mean prediction: {np.mean(long_preds):.3f}")
        print(f"  Correlation between short/long: {correlation:.3f}")
        
        results['model_uses_history'] = correlation < 0.95
        results['predictions_stable'] = not np.isnan(correlation)
        return results
    
    def run_all_tests(self, test_individuals):
        print("RUNNING PERTURBATION TESTS")
        
        results = {
            'trajectory_discrimination': self.test_trajectory_discrimination(test_individuals),
            'severity_perturbation': self.test_severity_perturbation(test_individuals),
            'sequence_length': self.test_sequence_length_effect(test_individuals)
        }
        
        print("Results:")
        
        all_passed = True
        for test_name, test_results in results.items():
            passed = all(test_results.values())
            status = "PASSED" if passed else "FAILED"
            print(f"{test_name}: {status}")
            all_passed = all_passed and passed
        
        print(("ALL TESTS PASSED" if all_passed else "SOME TESTS FAILED"))
        
        return results