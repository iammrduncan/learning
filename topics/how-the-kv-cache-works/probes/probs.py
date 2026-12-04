# probs.py (research only)
import torch
from load import tok, model

def top3(logits):
    p = torch.softmax(logits.float(), -1)
    v, i = p.topk(3)
    return [(tok.decode([int(j)]), round(float(x), 4))
            for x, j in zip(v, i)]

fr = tok("The capital of France is", return_tensors="pt").input_ids
es = tok("The capital of Spain is", return_tensors="pt").input_ids
both = torch.cat([fr, es])
with torch.no_grad():
    lb = model(both).logits
    lf, le = model(fr).logits, model(es).logits
    cache = model(fr[:, :-1], use_cache=True).past_key_values
    ls = model(es[:, -1:], past_key_values=cache).logits
print("France batch", top3(lb[0, -1]))
print("Spain batch", top3(lb[1, -1]))
print("France alone", top3(lf[0, -1]))
print("Spain alone", top3(le[0, -1]))
for t in range(es.shape[1]):
    print("Spain pos", t, repr(tok.decode([int(es[0, t])])),
          top3(le[0, t]))
print("Spain stale", top3(ls[0, -1]))
d = (lb[0, -1].float() - lf[0, -1].float()).abs().max()
print("diff France batch vs alone max", float(d))
