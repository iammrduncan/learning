# ruler.py
import torch

def held(lo, hi):              # every bfloat16 value, lo to hi
    tries = torch.linspace(lo, hi, 100001, dtype=torch.float64)
    return tries.bfloat16().unique().tolist()

r = held(20, 22)
print(len(r), "bfloat16 values from 20 to 22:")
for i in range(0, len(r), 6):
    print("  ", "  ".join(f"{v:g}" for v in r[i:i + 6]))
for x in (1, 21, 1000):
    v = held(x, x * 1.05)
    print(f"step near {x}: {v[1] - v[0]:g}")
