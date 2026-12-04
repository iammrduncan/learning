# once.py
import torch
from load import tok, model
torch.set_grad_enabled(False)  # we only read

P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
seen = {}                      # what the output layer receives
model.lm_head.register_forward_hook(
    lambda m, inp, out: seen.update(h=inp[0]))
scores = model(ids).logits[0, -1]   # 65,536 bfloat16 scores
h, E = seen["h"][0, -1], model.lm_head.weight
once = (E.float() @ h.float()).bfloat16()  # round once, at end
each = (E * h).float().sum(1).bfloat16()   # each product first
for name, s in (("round once, at the end:  ", once),
                ("round each product first:", each)):
    n = int((s == scores).sum())
    print(name, f"{n:,} of 65,536 scores match")
