# recompute.py (research only): step 6 of the 17-token run,
# scored by generate() (with its cache) and by one full call
import torch
from load import tok, model
Q = "Write a one-line slogan for a coffee shop."
ids = tok.apply_chat_template([{"role": "user", "content": Q}],
    add_generation_prompt=True, tokenize=True)["input_ids"]
t = torch.tensor([ids])
out = model.generate(t, max_new_tokens=8, do_sample=False,
    output_logits=True, return_dict_in_generate=True)
new = out.sequences[0, len(ids):].tolist()
with torch.no_grad():
    full = model(torch.tensor([ids + new[:6]])).logits[0, -1]
for name, s in (("generate", out.logits[6][0]), ("full call", full)):
    s = s.float(); p = torch.softmax(s, -1)
    print(f"{name:9} '\"' {float(s[511]):.4f} p {float(p[511]):.4f}"
          f"  ':' {float(s[535]):.4f} p {float(p[535]):.4f}")
