# labels.py (research only): what the weights file says about one row
import json, os, struct
from huggingface_hub import hf_hub_download
path = hf_hub_download("LiquidAI/LFM2.5-230M", "model.safetensors",
    revision="40cb2ad3b3044d5a41eee083a6103c8b523afa45")
with open(path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    head = json.loads(f.read(n))
meta = head.pop("__metadata__", {})
emb = [k for k in head if "embed_tokens" in k]
print("tensors:", len(head), " metadata:", meta)
for k in emb:
    print(k, head[k])
print("keys of one entry:", sorted(head[emb[0]]))
