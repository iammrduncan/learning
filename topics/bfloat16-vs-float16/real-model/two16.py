# two16.py
import torch

for x in (21.0286, 70000.0):
    t = torch.tensor(x)        # a precise number first
    print(f"{x:>8}:  bfloat16 {t.bfloat16().item():<9}"
          f" float16 {t.half().item()}")
