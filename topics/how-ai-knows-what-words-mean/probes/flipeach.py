# flipeach.py (research only): transpose square matrices one at a time, then all 20
import torch
from load import tok, model
ids = tok("The capital of France is", return_tensors="pt").input_ids
def top3():
    with torch.no_grad():
        p = torch.softmax(model(ids).logits[0, -1].float(), -1)
    v, i = torch.topk(p, 3)
    return [(tok.decode([int(t)]), round(float(q), 3)) for q, t in zip(v, i)]
def flip(p):
    with torch.no_grad(): p.copy_(p.T.clone())
sq = [(n, p) for n, p in model.named_parameters() if p.dim() == 2 and p.shape[0] == p.shape[1]]
print(len(sq), "square weight matrices")
print("as stored", top3())
for n, p in sq:
    flip(p); print(n.removeprefix("model."), top3()); flip(p)
for n, p in sq: flip(p)
print("all 20 transposed", top3())
for n, p in sq: flip(p)
print("restored", top3())
