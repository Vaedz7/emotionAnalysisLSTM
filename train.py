import numpy as np
import torch
from pathlib import Path
from config import ModelConfig, TrainingConfig
from data.schemas import TrajectoryType
from data.synthetic import generate_dataset
from data.features import FeatureExtractor
from models.lstm import PredictionModel
from training.dataset import create_data_loaders
from training.trainer import Trainer
from training.val_tests import PerturbationTests

INCLUDE_DEMOGRAPHICS = True

def main():
    np.random.seed(8233)
    torch.manual_seed(8233)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    print("1. Generating synthetic data...")
    train_data, val_data, test_data = generate_dataset(num_individuals=100, train_ratio=0.7, val_ratio=0.15, seed=8233, include_demographics=INCLUDE_DEMOGRAPHICS)
    print(f"   Train: {len(train_data)} individuals")
    print(f"   Val: {len(val_data)} individuals")
    print(f"   Test: {len(test_data)} individuals")
    
    for split_name, split_data in [('Train', train_data), ('Val', val_data), ('Test', test_data)]:
        type_counts = {}
        for i in split_data:
            ttype = i.trajectory_type.value
            type_counts[ttype] = type_counts.get(ttype, 0) + 1
        print(f"   {split_name} trajectories: {type_counts}")
    
    print("2. Setting up feature extraction...")
    feature_extractor = FeatureExtractor()
    feature_dim = feature_extractor.feature_dim if not INCLUDE_DEMOGRAPHICS else feature_extractor.demographic_feature_dim
    print(f"   Feature dimension: {feature_dim}")

    print("3. Creating data loaders...")
    model_config = ModelConfig(feature_dim=feature_dim)
    training_config = TrainingConfig()
    train_loader, val_loader, normalizer = create_data_loaders(train_data, val_data, feature_extractor, batch_size=training_config.batch_size, include_demographics=INCLUDE_DEMOGRAPHICS)
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
    
    print("4. Creating model...")
    model = PredictionModel(model_config)
    print(f"   Total parameters: {model.get_num_parameters():,}")
    
    print("5. Training...")
    trainer = Trainer(model, training_config, device=device)
    history = trainer.train(train_loader, val_loader, logging=True)
    
    print("6. Evaluating test set...")
    test_loader, _, _ = create_data_loaders(test_data, test_data, feature_extractor, batch_size=training_config.batch_size, include_demographics=INCLUDE_DEMOGRAPHICS)
    
    trainer.load_checkpoint('model.pt')
    test_loss, test_metrics = trainer.validate(test_loader)
    
    print("Test Set Results:")
    print(f"   Loss: {test_loss:.4f}")
    for condition in ['depression', 'anxiety', 'anhedonia', 'emotional_blunting']:
        r = test_metrics[condition]['pearson_r']
        mae = test_metrics[condition]['mae']
        print(f"   {condition}: r={r:.3f}, MAE={mae:.3f}")
    
    print(f"   Average: r={test_metrics['average']['pearson_r']:.3f}, "
          f"MAE={test_metrics['average']['mae']:.3f}")
    
    print("7. Running validation tests...")
    tests = PerturbationTests(model, feature_extractor, normalizer, device=device, include_demographics=INCLUDE_DEMOGRAPHICS)
    tests.run_all_tests(test_data)

    print("8. Model performance assessment")
    avg_r = test_metrics['average']['pearson_r']
    if avg_r > 0.6:
        print("SUCCESS: Strong correlation (r > 0.6)")
    elif avg_r > 0.4:
        print("MODERATE: Acceptable correlation (0.4 < r < 0.6)")
    else:
        print("WEAK: Low correlation (r < 0.4)")


if __name__ == '__main__':
    main()