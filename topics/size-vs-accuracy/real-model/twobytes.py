# twobytes.py
from load import model

formats = {p.dtype for p in model.parameters()}
count = sum(p.numel() for p in model.parameters())
size = model.lm_head.weight.element_size()  # bytes per number
print("number format of every table:", formats)
print(f"numbers: {count:,}   bytes per number: {size}")
print(f"bytes in all: {count * size:,}")
