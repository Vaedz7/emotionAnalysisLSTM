from config import ModelConfig
from models.lstm import PredictionModel
import torch

config = ModelConfig()
model = PredictionModel(config)

print(f"Total parameters: {model.get_num_parameters():,}")

batch_size = 4
seq_len = 15
feature_dim = config.feature_dim

features = torch.randn(batch_size, seq_len, feature_dim)
lengths = torch.tensor([15, 12, 10, 8])

outputs = model(features, lengths)

print("Output shapes:")
for key, value in outputs.items():
    print(f"  {key}: {value.shape}")

loss = sum(v.sum() for v in outputs.values())
loss.backward()

for name, param in model.named_parameters():
    if param.grad is not None:
        print(f"  {name}: grad norm = {param.grad.norm():.4f}")