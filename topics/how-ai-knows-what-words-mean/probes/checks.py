# checks.py (research only): element-wise and hook-count checks behind rows.py and project.py
import torch
from load import tok, model
ids = tok("The capital of France is", return_tensors="pt").input_ids
w1 = model.model.layers[0].feed_forward.w1
seen = {}; calls = {}
w1.register_forward_hook(lambda m, inp, out: seen.update(x=inp[0], y=out))
for n, m in model.named_modules():
    if isinstance(m, torch.nn.Linear):
        m.register_forward_hook(lambda m, i, o, n=n: calls.__setitem__(n, calls.get(n, 0) + 1))
with torch.no_grad():
    model(ids)
    x, y, W = seen["x"], seen["y"], w1.weight
    v = x[0, -1]
    per_row = torch.stack([W[j] @ v for j in range(W.shape[0])])
print("rows.py: all 2560 row dot products equal the layer output bit for bit:", torch.equal(per_row, y[0, -1]))
print("project.py: linear modules hooked", len(calls), "each called once:", set(calls.values()) == {1})
