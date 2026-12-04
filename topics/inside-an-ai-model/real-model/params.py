# params.py
from collections import Counter
from load import model

def group(name):
    if "embed_tokens" in name: return "embedding table"
    if ".conv." in name: return "conv mixers"
    if "self_attn" in name and "layernorm" not in name:
        return "attention mixers"
    if "feed_forward" in name: return "feed-forward"
    return "norms"

sizes = Counter()
for name, p in model.named_parameters():  # shared: once
    sizes[group(name)] += p.numel()
total = sum(sizes.values())
for g, n in sizes.most_common():
    print(f"{g:17} {n:>12,}  {100 * n / total:5.1f}%")
print(f"{'total':17} {total:>12,}")
out = model.lm_head.weight
emb = model.model.embed_tokens.weight
print("output layer reuses the table:",
      out.data_ptr() == emb.data_ptr())
