# dot.py
import torch
from load import tok, model
torch.set_grad_enabled(False)  # we only read

P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
seen = {}                      # what the output layer receives
model.lm_head.register_forward_hook(
    lambda m, inp, out: seen.update(h=inp[0]))
with torch.no_grad():
    logits = model(ids).logits
h = seen["h"][0, -1]           # last position: 1,024 numbers
paris = tok(" Paris", add_special_tokens=False).input_ids[0]
row = model.lm_head.weight[paris]   # Paris's row: 1,024 numbers
print("h", tuple(h.shape), " row", tuple(row.shape),
      " id", paris)
for a, b in zip(h[:3].tolist(), row[:3].tolist()):
    print(f"  {a:8.4f} x {b:8.4f} = {a * b:7.4f}")
print("  ... 1,021 more pairs")
score = (h * row).sum()        # multiply pairs, add them up
print("our dot product:    ", float(score))
print("model's Paris score:", float(logits[0, -1, paris]))
