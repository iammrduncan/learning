# firststep.py
import torch
from load import tok, model

Q = "Write a one-line slogan for a coffee shop."
msgs = [{"role": "user", "content": Q}]
ids = tok.apply_chat_template(
    msgs, add_generation_prompt=True,
    tokenize=True)["input_ids"]
with torch.no_grad():
    s = model(torch.tensor([ids])).logits[0, -1].float()
for t in (1.0, 0.1):
    p = torch.softmax(s / t, -1)
    top = torch.topk(p, 3)
    row = "  ".join(f"{tok.decode([int(i)])!r} {float(q):.2%}"
                    for q, i in zip(top.values, top.indices))
    print(f"temperature {t}: {row}")
