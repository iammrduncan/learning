# stored.py
import torch
from load import tok, model

def snapshot():
    return [p.detach().clone() for p in model.parameters()]

before = snapshot()
print("parameters:", f"{sum(p.numel() for p in before):,}")
ids = tok("The capital of France is").input_ids
with torch.no_grad():
    model(torch.tensor([ids]))         # one full call
after = snapshot()
same = all(torch.equal(a, b) for a, b in zip(before, after))
print("after one call, every number unchanged:", same)
