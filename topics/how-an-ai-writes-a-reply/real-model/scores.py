# scores.py
import torch
from load import tok, model

ids = tok("The capital of France is").input_ids
with torch.no_grad():
    scores = model(torch.tensor([ids])).logits[0, -1]
    again = model(torch.tensor([ids])).logits[0, -1]
print(len(ids), "IDs in ->", len(scores), "scores out")
top = torch.topk(scores.float(), 5)
for s, i in zip(top.values, top.indices):
    piece = tok.decode([int(i)])
    print(f"  {piece!r:14} score {float(s):6.2f}")
print("lowest score:", f"{float(scores.min()):.2f}")
print("same IDs again, same scores:",
      torch.equal(scores, again))
