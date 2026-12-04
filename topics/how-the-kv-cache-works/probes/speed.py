# speed.py (research only, measured on this machine)
import time, torch
from load import tok, model
Q = "What is the capital of France? Answer in one sentence."
msgs = [{"role": "user", "content": Q}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", tokenize=True)["input_ids"]
N = 64
def recompute():
    seq = ids.clone(); pos = 0; toks = []
    for _ in range(N):
        with torch.no_grad():
            nxt = model(seq).logits[0, -1].argmax().view(1, 1)
        pos += seq.shape[1]; toks.append(int(nxt)); seq = torch.cat([seq, nxt], 1)
    return toks, pos
def cached():
    cache, new, pos, toks = None, ids, 0, []
    for _ in range(N):
        with torch.no_grad():
            out = model(new, past_key_values=cache, use_cache=True)
        cache = out.past_key_values; pos += new.shape[1]
        nxt = out.logits[0, -1].argmax().view(1, 1); toks.append(int(nxt)); new = nxt
    return toks, pos
recompute(); cached()  # warm-up
for name, f in (("recompute", recompute), ("cached", cached), ("recompute", recompute), ("cached", cached)):
    t = time.perf_counter(); toks, pos = f(); dt = time.perf_counter() - t
    print(f"{name:9} {N} steps  {pos:>5} positions processed  {dt:6.2f} s  first8 {toks[:8]}")
