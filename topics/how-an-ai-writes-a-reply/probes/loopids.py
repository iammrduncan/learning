# loopids.py
import torch
from load import tok, model
Q="What is the capital of France? Answer in one sentence."
ids = tok.apply_chat_template([{"role":"user","content":Q}], add_generation_prompt=True, tokenize=True)["input_ids"]
print("prompt", len(ids), ids)
print("pieces", tok.convert_ids_to_tokens(ids))
for step in range(40):
    with torch.no_grad():
        scores = model(torch.tensor([ids])).logits[0, -1]
    probs = torch.softmax(scores.float(), -1)
    p, i = torch.topk(probs, 2)
    ids.append(int(i[0]))
    print(step, int(i[0]), repr(tok.convert_ids_to_tokens(int(i[0]))), f"{float(p[0]):.4f}", int(i[1]), repr(tok.convert_ids_to_tokens(int(i[1]))), f"{float(p[1]):.4f}", "len", len(ids)-1)
    if ids[-1]==7: break
