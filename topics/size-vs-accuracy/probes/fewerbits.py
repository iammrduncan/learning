# fewerbits.py (research only): keep fewer fraction bits in every weight; when does Paris stop winning?
import torch
from load import tok, model
torch.set_grad_enabled(False)
ids = tok("The capital of France is", return_tensors="pt").input_ids
x = tok.apply_chat_template([{"role": "user", "content": "What is the capital of France?"}], add_generation_prompt=True, return_tensors="pt", tokenize=True)["input_ids"]
orig = [p.detach().clone() for p in model.parameters()]
def keep(t, k):                # nearest value with k fraction bits (k+1 significant bits), ties to even
    f = t.float(); m, e = torch.frexp(f)
    step = torch.ldexp(torch.ones_like(f), e - 1 - k)
    return (torch.round(f / step) * step).to(t.dtype)
for k in (7, 6, 5, 4, 3, 2, 1, 0):
    for p, o in zip(model.parameters(), orig):
        p.copy_(keep(o, k))
    pr = torch.softmax(model(ids).logits[0, -1].float(), -1); v, i = pr.topk(3)
    rep = tok.decode(model.generate(x, max_new_tokens=12, do_sample=False, repetition_penalty=1.0)[0, x.shape[1]:], skip_special_tokens=True)
    print(f"{k} fraction bits:", [(tok.decode([int(a)]), round(float(b), 3)) for b, a in zip(v, i)], " chat:", repr(rep))
for p, o in zip(model.parameters(), orig):
    p.copy_(o)
