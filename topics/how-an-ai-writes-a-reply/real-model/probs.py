# probs.py
import torch
from load import tok, model

ids = tok("The capital of France is").input_ids
with torch.no_grad():
    scores = model(torch.tensor([ids])).logits[0, -1].float()
probs = torch.softmax(scores, -1)    # e ** score, then shares
top = torch.topk(probs, 5)
for p, i in zip(top.values, top.indices):
    print(f"  {tok.decode([int(i)])!r:14} score"
          f" {float(scores[i]):6.2f}  ->  {float(p):6.2%}")
print("all 65,536 added up:", f"{float(probs.sum()):.4f}")
