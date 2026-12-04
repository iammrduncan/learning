# ties.py (research only): the rows where "rounded once" misses the model, and summation orders
import math, torch
from load import tok, model
torch.set_grad_enabled(False)
ids = tok("The capital of France is", return_tensors="pt").input_ids
seen = {}
model.lm_head.register_forward_hook(lambda m, inp, out: seen.update(h=inp[0]))
L = model(ids).logits[0, -1]
h = seen["h"][0, -1]; E = model.lm_head.weight
x64 = E.double() @ h.double(); x32 = (E.float() @ h.float()).double()
def report(name, s):
    for i in (s.bfloat16() != L).nonzero().flatten().tolist():
        e = float(x64[i]); m, p = math.frexp(abs(e)); step = 2.0 ** (p - 8)
        lo = math.floor(abs(e) / step) * step; mid = lo + step / 2
        print(f"  {name} miss row {i:5} {tok.decode([i])!r:13} exact {e:+.9f} float32 {float(x32[i]):+.9f} "
              f"model {float(L[i]):+.9f}  bf16 step {step:g}  |exact|-midpoint = {(abs(e)-mid)/(step/2**16):+.2f} float32 steps")
        run = torch.cumsum(E[i].double() * h.double(), 0).abs().max().item()
        m2, p2 = math.frexp(run); ulp = 2.0 ** (p2 - 24)
        print(f"      largest running total along the way {run:.4f}; one float32 step there = {ulp/step:.4f} bf16 steps of the result")
report("float64-once", x64); report("float32-once", x32)
P = E.float() * h.float()                     # exact products in float32
for lanes in (1, 4, 8, 16, 64):
    acc = torch.zeros(65536, lanes)
    for k in range(0, 1024, lanes):
        acc = acc + P[:, k:k + lanes]         # each lane its own float32 running total
    tot = acc[:, 0].clone()
    for j in range(1, lanes): tot = tot + acc[:, j]
    print(f"{lanes:>2} float32 running totals, then added: match {int((tot.bfloat16() == L).sum())} of 65536")
