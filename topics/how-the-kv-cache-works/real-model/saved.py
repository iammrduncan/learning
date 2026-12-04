# saved.py
import torch
from load import tok, model

Q = "What is the capital of France? Answer in one sentence."
msgs = [{"role": "user", "content": Q}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt")["input_ids"]

def run(steps, keep):
    cache, new, sent, toks = None, ids, 0, []
    for _ in range(steps):
        with torch.no_grad():
            out = model(new, past_key_values=cache,
                        use_cache=keep)
        sent += new.shape[1]
        nxt = out.logits[0, -1].argmax().view(1, 1)
        toks.append(int(nxt))
        if keep:              # remember: cache + one token
            cache, new = out.past_key_values, nxt
        else:                 # redo: resend everything
            new = torch.cat([new, nxt], 1)
    return toks, sent

redo, remember = run(64, False), run(64, True)
print("64 steps, redo:     tokens sent", redo[1])
print("64 steps, remember: tokens sent", remember[1])
print("same 64 tokens:", redo[0] == remember[0])
