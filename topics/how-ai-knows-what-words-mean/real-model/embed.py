# embed.py
import torch
from load import tok, model

table = model.model.embed_tokens.weight
print("table:", table.shape[0], "rows of", table.shape[1])
ids = tok("The capital of France is").input_ids
with torch.no_grad():
    out = model.model.embed_tokens(torch.tensor([ids]))[0]
for pos, i in enumerate(ids):
    first = [round(float(v), 4) for v in out[pos, :3]]
    print(f"{tok.decode([i])!r:17} id {i:>5} -> {first} ...")
print("each list is its row of the table:",
      torch.equal(out, table[ids]))
