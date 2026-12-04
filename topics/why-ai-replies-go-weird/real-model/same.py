# same.py
import sys, torch
from load import tok, model

text = sys.argv[1] if len(sys.argv) > 1 else "What is the capital of France? Answer in one sentence."
plain = tok(text).input_ids           # BOS + text
msgs = [{"role": "user", "content": text}]
chat = tok.apply_chat_template(
    msgs, add_generation_prompt=True,
    tokenize=True)["input_ids"]
for name, ids in (("plain", plain), ("chat", chat)):
    with torch.no_grad():
        s = model(torch.tensor([ids])).logits[0, -1]
    p = torch.softmax(s.float(), -1)
    print(name, len(ids), "IDs")
    for q, i in zip(*torch.topk(p, 5)):
        piece = tok.decode([int(i)])
        print(f"  {piece!r:14} id {int(i):>5}"
              f"  p {float(q):.4f}")
