# sample2.py
import sys, textwrap, torch
from load import tok, model

Q = "Write a one-line slogan for a coffee shop."
msgs = [{"role": "user", "content": Q}]
ids = tok.apply_chat_template(
    msgs, add_generation_prompt=True,
    return_tensors="pt", tokenize=True)["input_ids"]
off = dict(repetition_penalty=1.0)   # override the file
rules = {
    "greedy": dict(do_sample=False, **off),
    "shipped": dict(do_sample=True, temperature=0.1,
                    top_k=50, repetition_penalty=1.05),
    "hot": dict(do_sample=True, temperature=1.0,
                top_k=50, **off)}
if len(sys.argv) > 2:
    torch.manual_seed(int(sys.argv[2]))
out = model.generate(ids, max_new_tokens=40,
                     **rules[sys.argv[1] if len(sys.argv) > 1 else "hot"])
new = out[0, ids.shape[1]:]
print(len(new), "tokens, last ID", int(new[-1]))
text = tok.decode(new, skip_special_tokens=True)
print(textwrap.fill(text, 56))
