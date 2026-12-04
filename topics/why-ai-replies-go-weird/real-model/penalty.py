# penalty.py
import torch
from load import tok, model

Q = "Write a one-line slogan for a coffee shop."
msgs = [{"role": "user", "content": Q}]
ids = tok.apply_chat_template(
    msgs, add_generation_prompt=True,
    return_tensors="pt", tokenize=True)["input_ids"]
out = model.generate(ids, max_new_tokens=40,
                     do_sample=False,   # file's penalty on
                     output_logits=True,     # keep raw scores
                     return_dict_in_generate=True)
new = out.sequences[0, ids.shape[1]:].tolist()
s = out.logits[6][0].float()         # step 6, after Community
print("so far:", repr(tok.decode(new[:6])))
seen = ids[0].tolist() + new[:6]     # prompt and reply so far
for i in (511, 535):                 # '"' and ':'
    used = i in seen
    after = s[i] / 1.05 if used else s[i]
    print(f"{tok.decode([i])!r:4} score {float(s[i]):6.2f}"
          f"  used {used!s:5}  penalized {float(after):6.2f}")
print("picked:", repr(tok.decode(new[6])))
