# next.py
import sys, torch
from load import tok, model

text = sys.argv[1] if len(sys.argv) > 1 else "The capital of France is"
if "--chat" in sys.argv:
    msgs = [{"role": "user", "content": text}]
    ids = tok.apply_chat_template(
        msgs, add_generation_prompt=True,
        tokenize=True)["input_ids"]
else:
    bos = "--no-bos" not in sys.argv
    ids = tok(text, add_special_tokens=bos).input_ids

with torch.no_grad():
    out = model(torch.tensor([ids]))
scores = out.logits[0, -1].float()   # the last position
probs = torch.softmax(scores, -1)    # 65,536 values, sum 1
print(len(ids), "IDs in ->", len(scores), "scores out")
for p, i in zip(*torch.topk(probs, 5)):
    piece = tok.decode([int(i)])
    print(f"  {piece!r:14} id {int(i):>5}  p {float(p):.4f}")
