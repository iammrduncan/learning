# batch.py
import torch
from load import tok, model

texts = ["The capital of France is",
         "The capital of Spain is"]
ids = tok(texts, return_tensors="pt").input_ids
w1 = model.model.layers[0].feed_forward.w1
seen = {}
w1.register_forward_hook(
    lambda m, inp, out: seen.update(x=inp[0]))
with torch.no_grad():
    model(ids)
x, W = seen["x"], w1.weight    # x: batch, position, width
with torch.no_grad():
    batch = x @ W.T            # every row at once
    rows = batch.reshape(12, 2560)
    alone = [x[b, t] @ W.T for b in range(2) for t in range(6)]
    flat = x.reshape(12, 1024) @ W.T   # the same 12 rows
print("x", tuple(x.shape), "@ W.T", tuple(W.T.shape),
      "->", tuple(batch.shape))
print("each row alone == its row in the batch:",
      all(torch.equal(a, r) for a, r in zip(alone, rows)))
print("flat", tuple(flat.shape), "== batch:",
      torch.equal(flat, rows))
