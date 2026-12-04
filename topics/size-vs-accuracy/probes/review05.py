# review05.py (research only): checks behind review iteration 05's fixes
import math, torch
from load import model
torch.set_grad_enabled(False)
f32max = torch.tensor(torch.finfo(torch.float32).max)
print("float32 largest", float(f32max), "as bfloat16:", float(f32max.bfloat16()))
print("bfloat16 largest", torch.finfo(torch.bfloat16).max)
x = torch.tensor(70000.0)
cut = (x.view(torch.int32) & ~0xFFFF).view(torch.float32)   # drop the low 16 bits
print("70000 with its low 16 bits dropped:", float(cut), " rounded to bfloat16:", float(x.bfloat16()))
def bf16_up(v):                # total.py's rule, but halves rounded up
    if v == 0: return 0.0
    p = 0
    while abs(v) >= 2.0 ** (p + 1): p += 1
    while abs(v) < 2.0 ** p: p -= 1
    s = 2.0 ** (p - 7)
    return math.floor(v / s + 0.5) * s
t = 0.0
for i in range(1000): t = bf16_up(t + 1)
print("1 added 1,000 times, halves rounded up:", t)
w = torch.cat([p.flatten() for p in model.parameters()])
s73 = 73.0 / 32767
zeros = int(((w.double() / s73).round() == 0).sum())
print(f"smallest fixed step reaching 73: {s73:.6g}, weights that become 0: {zeros / len(w):.2%}")
chg = w.half().float() != w.float()
print("change in float16:", int(chg.sum()), " of them below 2^-14:", int((chg & (w.float().abs() < 2.0 ** -14)).sum()))
v = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16).float()
fin = v[v.isfinite()]
for lo in (1, 16, 512):
    r = fin[(fin >= lo) & (fin < 2 * lo)].unique()
    print(f"bfloat16 values from {lo} up to {2 * lo}: {len(r)}, step {float(r[1] - r[0]):g}")
pats = torch.arange(65536, dtype=torch.int32)
ones = ((pats >> 7) & 0xFF) == 0xFF
print("bfloat16 patterns with an all-ones exponent:", int(ones.sum()), " every one inf or NaN:", bool((~v[ones].isfinite()).all()))
one16 = torch.tensor([0b0011110000000000], dtype=torch.int32).to(torch.uint16).view(torch.float16)
print("float16 bits 0 01111 0000000000:", float(one16[0]))
