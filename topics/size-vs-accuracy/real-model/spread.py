# spread.py
import torch
from load import tok, model
torch.set_grad_enabled(False)  # we only read

w = torch.cat([p.flatten() for p in model.parameters()])
a = w.double().abs()
print(f"weights: smallest {a.min():.12f}")
print(f"         typical  {a.median():.3f},"
      f"  largest {a.max():.2f}")
seen = {}                      # what the output layer receives
model.lm_head.register_forward_hook(
    lambda m, inp, out: seen.update(h=inp[0]))
P = "The capital of France is"
model(tok(P, return_tensors="pt").input_ids)
print("largest number the output layer receives:",
      float(seen["h"].abs().max()))
for step in (0.0001, 0.003):   # one fixed step for all
    zeros = int(((w.double() / step).round() == 0).sum())
    print(f"step {step}: reaches {32767 * step:.4g},"
          f" {zeros / len(w):.1%} of weights become 0")
