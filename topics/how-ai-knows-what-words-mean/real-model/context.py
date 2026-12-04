# context.py
import torch
from load import tok, model
torch.set_grad_enabled(False)

S = {"money":   "I put my money in the bank",
     "account": "He opened an account at the bank",
     "fished":  "We fished from the river bank",
     "boat":    "The boat drifted toward the bank"}
seen = {}                      # listen in: first and last step
model.model.embed_tokens.register_forward_hook(
    lambda m, inp, out: seen.update(row=out[0, -1]))
model.lm_head.register_forward_hook(
    lambda m, inp, out: seen.update(h=inp[0][0, -1]))
rows, H = [], []
for s in S.values():
    model(tok(s, return_tensors="pt").input_ids)
    rows.append(seen["row"])   # ' bank' looked up
    h = seen["h"].float()      # ' bank' after the blocks
    H.append(h / h.norm())     # even out the sizes
print("looked-up ' bank' list same in all four:",
      all(torch.equal(r, rows[0]) for r in rows))
print(" " * 9 + "".join(f"{k:>9}" for k in S))
for k, a in zip(S, H):
    print(f"{k:>9}" + "".join(f"{float(a @ b):9.2f}"
                              for b in H))
