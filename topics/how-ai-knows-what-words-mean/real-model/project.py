# project.py
import torch
from load import tok, model

P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
names = {m: n.removeprefix("model.")
         for n, m in model.named_modules()
         if isinstance(m, torch.nn.Linear)}
seen = []                      # (matrix, input, output)
for m in names:
    m.register_forward_hook(
        lambda m, inp, out: seen.append((m, inp[0], out)))
with torch.no_grad():
    model(ids)
    same = sum(torch.equal(x @ m.weight.T, y)
               for m, x, y in seen)
print(same, "of", len(seen),
      "weight matrices: output == x @ W.T")
print("biases added:", sum(m.bias is not None for m in names))
for m, x, y in seen:
    n, a, b = names[m], x.shape[-1], y.shape[-1]
    if n.startswith("layers.2.") or n == "lm_head":
        print(f"  {n:28} {a:>5} in -> {b:>5} out")
