# rank.py
import torch
from load import tok, model
torch.set_grad_enabled(False)  # we only read

P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
seen = {}
model.lm_head.register_forward_hook(
    lambda m, inp, out: seen.update(h=inp[0]))
with torch.no_grad():
    logits = model(ids).logits
h = seen["h"][0, -1]           # (1024,)
E = model.lm_head.weight       # (65536, 1024): a row per token
scores = h @ E.T               # 65,536 dot products at once
print("h", tuple(h.shape), "@ E.T", tuple(E.T.shape),
      "->", tuple(scores.shape))
print("equals the model's scores:",
      torch.equal(scores, logits[0, -1]))
emb = model.model.embed_tokens.weight
print("same table as the embeddings:",
      E.data_ptr() == emb.data_ptr())
for s, i in zip(*torch.topk(scores.float(), 5)):
    t = tok.decode([int(i)])
    print(f"  {t!r:14} row {int(i):>5}  score {float(s):5.2f}")
