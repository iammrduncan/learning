# where.py (research only): where does the Paris score get rounded? Four ways to add 1,024 products, against the model
import torch
from load import tok, model
torch.set_grad_enabled(False)
ids = tok("The capital of France is", return_tensors="pt").input_ids
seen = {}
model.lm_head.register_forward_hook(lambda m, inp, out: seen.update(h=inp[0]))
L = model(ids).logits[0, -1]                       # the model's 65,536 bf16 scores
h = seen["h"][0, -1]; E = model.lm_head.weight
x64 = E.double() @ h.double()                      # products exact; float64 sum, as good as exact here
x32 = E.float() @ h.float()                        # float32 running total (products exact in float32)
pb = (E * h).double().sum(1)                       # every product rounded to bf16 first, then summed exactly
tot = torch.zeros(65536, dtype=torch.bfloat16)     # running total rounded to bf16 after every product
for k in range(1024):
    tot = (tot.float() + E[:, k].float() * h[k].float()).bfloat16()
for name, s in (("exact sum, rounded once", x64), ("float32 sum, rounded once", x32),
                ("products rounded first", pb), ("bf16 running total", tot)):
    print(f"{name:27} == model: {int((s.bfloat16() == L).sum()):>6} of 65536   Paris {float(s[5242]):.4f}")
print("bf16 running total, largest gap to the exact sum:", round(float((tot.double() - x64).abs().max()), 4))
for name, s in (("bf16 running total", tot.float()), ("model", L.float())):
    v, i = s.topk(5); print(f"{name:19}", [(tok.decode([int(a)]), float(b)) for b, a in zip(v, i)])
