# cosine.py (research only): dot-product ranking vs cosine ranking
import torch
from load import tok, model
ids = tok("The capital of France is", return_tensors="pt").input_ids
seen = {}
model.lm_head.register_forward_hook(lambda m, inp, out: seen.update(h=inp[0]))
with torch.no_grad():
    model(ids)
h = seen["h"][0, -1].float(); E = model.lm_head.weight.float()
dots = E @ h; norms = E.norm(dim=1); cos = dots / (norms * h.norm())
for name, s in (("dot", dots), ("cosine", cos)):
    v, i = torch.topk(s, 5)
    print(name, [(tok.decode([int(a)]), round(float(b), 4)) for b, a in zip(v, i)])
print("length of h", round(float(h.norm()), 2), "; row lengths: Paris", round(float(norms[5242]), 4), "Bordeaux", round(float(norms[40642]), 4), "Re", round(float(norms[1416]), 4), "median", round(float(norms.median()), 4))
