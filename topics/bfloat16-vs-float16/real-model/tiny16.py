# tiny16.py
import torch
from load import model

w = torch.cat([p.flatten() for p in model.parameters()])
w16 = w.half()                 # every weight stored as float16
changed = int((w16.float() != w.float()).sum())
zeroed = int(((w16 == 0) & (w != 0)).sum())
to32 = int((w.float().bfloat16() != w).sum())
print(f"weights:              {len(w):,}")
print(f"change in float16:    {changed:,}")
print(f"become 0 in float16:  {zeroed:,}")
print(f"change in float32:    {to32:,}")
s = w.abs().min()
print(f"smallest weight {s.item():.3g},"
      f" as float16: {s.half().item()}")
