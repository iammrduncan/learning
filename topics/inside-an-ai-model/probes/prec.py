# prec.py
import torch
from load import tok, model

ids = tok("The capital of France is").input_ids
with torch.no_grad():
    s = model(torch.tensor([ids])).logits[0, -1]
for dt in (torch.float32, torch.float64):
    p = torch.softmax(s.to(dt), -1)
    print(dt, f"{float(p[5242]):.6f}", f"sum {float(p.sum()):.9f}")
