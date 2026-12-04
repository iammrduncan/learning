# cache.py
import torch
from load import tok, model

Q = "What is the capital of France? Answer in one sentence."
msgs = [{"role": "user", "content": Q}]
ids = tok.apply_chat_template(
    msgs, add_generation_prompt=True,
    return_tensors="pt", tokenize=True)["input_ids"]
cache, new = None, ids                   # first call: the prompt
for step in range(40):
    with torch.no_grad():
        out = model(new, past_key_values=cache, use_cache=True)
    cache = out.past_key_values          # kept for the next call
    nxt = int(out.logits[0, -1].argmax())
    keys = cache.layers[2].keys          # attention block 2
    conv = cache.layers[0].conv_states[0]  # conv block 0
    print(f"{step} in {new.shape[1]:>2} {tok.decode([nxt])!r:12}"
          f" keys {tuple(keys.shape)} conv {tuple(conv.shape)}")
    if nxt == 7:
        break
    new = torch.tensor([[nxt]])          # next call: one token
