# rows.py
import torch
from load import tok, model

P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
w1 = model.model.layers[0].feed_forward.w1
seen = {}
w1.register_forward_hook(
    lambda m, inp, out: seen.update(x=inp[0], y=out))
with torch.no_grad():
    model(ids)
x, y, W = seen["x"], seen["y"], w1.weight
print("x", tuple(x.shape), " W", tuple(W.shape),
      " y", tuple(y.shape))
with torch.no_grad():
    print("x @ W.T equals the layer's output:",
          torch.equal(x @ W.T, y))
    v = x[0, -1]               # the last token's 1,024 numbers
    for j in (0, 1, 2559):
        d = W[j] @ v           # row j of W, dotted with v
        print(f"  output {j:>4}: row {j:>4} . v ="
              f" {float(d):7.4f}   layer gave"
              f" {float(y[0, -1, j]):7.4f}")
