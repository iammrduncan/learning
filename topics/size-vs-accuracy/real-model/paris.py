# paris.py
import torch
from load import tok, model
torch.set_grad_enabled(False)  # we only read

P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
seen = {}                      # what the output layer receives
model.lm_head.register_forward_hook(
    lambda m, inp, out: seen.update(h=inp[0]))
score = model(ids).logits[0, -1, 5242]   # the model's score
h, row = seen["h"][0, -1], model.lm_head.weight[5242]
precise = (h.float() * row.float()).sum()   # 4-byte numbers
print("Paris, summed precisely:", round(float(precise), 4))
print("rounded to bfloat16:    ", float(precise.bfloat16()))
print("the model's score:      ", float(score))
