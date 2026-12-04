# loop.py
import sys, torch
from load import tok, model

prompt = sys.argv[1] if len(sys.argv) > 1 else "What is the capital of France? Answer in one sentence."
msgs = [{"role": "user", "content": prompt}]
ids = tok.apply_chat_template(
    msgs, add_generation_prompt=True,
    tokenize=True)["input_ids"]
print(len(ids), "prompt IDs")
for step in range(40):
    with torch.no_grad():
        scores = model(torch.tensor([ids])).logits[0, -1]
    probs = torch.softmax(scores.float(), -1)
    p, i = torch.topk(probs, 2)
    ids.append(int(i[0]))              # greedy: take the top
    a, b = tok.decode([int(i[0])]), tok.decode([int(i[1])])
    print(f"{step} {a!r:12} {float(p[0]):.3f}"
          f"  runner-up {b!r:12} {float(p[1]):.3f}")
    if ids[-1] == 7:                   # <|im_end|>: stop
        break
