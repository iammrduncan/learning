# bits16.py
import torch
from load import model

v = model.model.embed_tokens.weight[5242, 0]  # Paris's first
b16 = f"{v.view(torch.uint16).item():016b}"   # its 16 bits
b32 = f"{v.float().view(torch.uint32).item():032b}"  # float32
print("value:   ", v.item())
print("bfloat16:", b16)
print("float32: ", b32[:16], b32[16:])
