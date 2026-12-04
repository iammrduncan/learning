# mass.py
import sys, torch
from load import tok, model

prompt = sys.argv[1] if len(sys.argv) > 1 else "The capital of France is"
ids = tok(prompt).input_ids
k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
with torch.no_grad():
    s = model(torch.tensor([ids])).logits[0, -1]
p = torch.softmax(s.float(), -1)
top = torch.topk(p, k)
for r, (q, i) in enumerate(zip(*top), 1):
    piece = tok.decode([int(i)])
    print(f"{r:>2} {piece!r:12} {float(q):.4f}")
v = top.values
print(f"top 1 {float(v[0]):.4f}"
      f"  ranks 2-5 {float(v[1:5].sum()):.4f}"
      f"  rest {1 - float(v[:5].sum()):.4f}"
      f"  ({len(p) - 5:,} tokens)")
