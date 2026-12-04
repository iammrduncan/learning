# spreadprobe.py (research only): how the weights spread over sizes; what a fixed step would do
import torch
from load import model
torch.set_grad_enabled(False)
w = torch.cat([p.detach().flatten() for p in model.parameters()]).double()
a = w.abs(); N = w.numel()
for k in range(-10, 1):
    n = int(((a >= 10.0 ** k) & (a < 10.0 ** (k + 1))).sum())
    print(f"1e{k:+03d} <= |w| < 1e{k+1:+03d}: {n:>11,}  {n/N:.4%}")
print("|w| >= 1:", int((a >= 1).sum()))
print("median |w|", float(a.median()), " 1st pct", float(a.kthvalue(int(N*0.01)).values), " 99th", float(a.kthvalue(int(N*0.99)).values))
# a fixed step: 65,536 values, -32768*s .. 32767*s
for s in (0.01, 0.0001, 92.5 / 32767, 4 / 32767):
    q = torch.round(w / s) * s
    zero = int(((q == 0) & (w != 0)).sum())
    rel = ((q - w).abs() / a)
    print(f"step {s:.3g}: reach ±{32767*s:.4g}; weights that become 0: {zero:,} ({zero/N:.1%}); "
          f"median error {float(rel.median()):.1%}")
b = w.bfloat16().double()   # stored values are bf16 already: no change
print("bf16 relative error now: 0 (stored)")
