# size.py
import json, os, struct
from huggingface_hub import hf_hub_download

path = hf_hub_download("LiquidAI/LFM2.5-230M",
    "model.safetensors",
    revision="40cb2ad3b3044d5a41eee083a6103c8b523afa45")
with open(path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]  # header length
    head = json.loads(f.read(n))       # names, formats, shapes
head.pop("__metadata__")
count = 0
for t in head.values():                # numbers in each table
    k = 1
    for size in t["shape"]:
        k *= size
    count += k
print("tables:", len(head), "  formats:",
      {t["dtype"] for t in head.values()})
print(f"numbers: {count:,} x 2 bytes = {count * 2:,}")
total = 8 + n + count * 2
print(f"8 + {n:,} header bytes + numbers = {total:,}")
print(f"the file on disk:{os.path.getsize(path):>32,}")
for label, b in [("4 bytes (float32)", 4), ("2 bytes", 2),
                 ("1 byte", 1), ("half a byte", 0.5)]:
    print(f"  {label:18} {count * b / 1e6:4.0f} MB")
