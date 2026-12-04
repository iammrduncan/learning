# work.py
import torch
from load import model

mats = [m for m in model.modules()
        if isinstance(m, torch.nn.Linear)]
per_token = sum(m.in_features * m.out_features for m in mats)
head = model.lm_head.in_features * model.lm_head.out_features
params = sum(p.numel() for p in model.parameters())
print("weight matrices:         ", len(mats))
print(f"multiply-adds per token:  {per_token:,}")
print(f"  in the output layer:    {head:,}")
print(f"parameters:               {params:,}")
