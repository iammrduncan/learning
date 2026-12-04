# exact.py
import torch
from load import tok, model

ids = tok("The capital of France is").input_ids
with torch.no_grad():
    s = model(torch.tensor([ids])).logits[0, -1]
p = torch.softmax(s.double(), -1)
v = torch.topk(p, 5).values
print(f"top1 {float(v[0]):.6f}  ranks2-5 {float(v[1:].sum()):.6f}")
print(f"rest {float(1 - v.sum()):.6f}  sum {float(p.sum()):.6f}")
