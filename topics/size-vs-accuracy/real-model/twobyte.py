# twobyte.py
import torch
from load import tok, model
torch.set_grad_enabled(False)  # we only read

P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
seen = {}                      # what the output layer receives
model.lm_head.register_forward_hook(
    lambda m, inp, out: seen.update(h=inp[0]))
scores = model(ids).logits[0, -1].float()
h, E = seen["h"][0, -1].float(), model.lm_head.weight.float()
total = torch.zeros(65536)     # one running total per row
for i in range(1024):          # add one product at a time
    total = (total + E[:, i] * h[i]).bfloat16().float()
print("Paris, 2-byte running total:", float(total[5242]))
print("Paris, the model's score:   ", float(scores[5242]))
for name, s in (("2-byte total", total), ("the model", scores)):
    top = s.topk(5).indices.tolist()
    words = [tok.decode([i]).strip() for i in top]
    print(f"{name:13}", ", ".join(words))
n = int((total == scores).sum())
print(f"scores that match: {n:,} of 65,536")
