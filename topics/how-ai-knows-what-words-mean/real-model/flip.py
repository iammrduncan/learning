# flip.py
import torch
from load import tok, model

P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
def top3():
    with torch.no_grad():
        p = torch.softmax(model(ids).logits[0, -1].float(), -1)
    v, i = torch.topk(p, 3)
    return "  ".join(f"{tok.decode([int(t)])!r} {float(q):.1%}"
                     for q, t in zip(v, i))

W = model.model.layers[0].conv.out_proj.weight   # (1024, 1024)
print("as stored: ", top3())
with torch.no_grad():
    W.copy_(W.T.clone())       # read it the wrong way round
print("shape now: ", tuple(W.shape))
print("transposed:", top3())
