# gen.py
import torch
from load import tok, model
Q = "Write a one-line slogan for a coffee shop."
ids = tok.apply_chat_template([{"role": "user", "content": Q}], add_generation_prompt=True, return_tensors="pt", tokenize=True)["input_ids"]
for name, kw in (("greedy", dict(do_sample=False, repetition_penalty=1.0)), ("file-penalty", dict(do_sample=False))):
    out = model.generate(ids, max_new_tokens=40, **kw)
    new = out[0, ids.shape[1]:].tolist()
    print(name, len(new), [(tok.convert_ids_to_tokens(i), i) for i in new])
print(model.generation_config.repetition_penalty)
