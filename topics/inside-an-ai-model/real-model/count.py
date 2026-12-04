# count.py
from load import model

params = sum(p.numel() for p in model.parameters())
saved = sum(t.numel() for t in model.state_dict().values())
print(f"parameters  {params:>12,}")
print(f"state_dict  {saved:>12,}")
sd = model.state_dict()
print("lm_head.weight listed:", "lm_head.weight" in sd)
print("same storage:", sd["lm_head.weight"].data_ptr()
      == sd["model.embed_tokens.weight"].data_ptr())
