# run16.py
import torch
from transformers import AutoModelForCausalLM
from load import tok, REPO, REV
torch.set_grad_enabled(False)  # we only read

m16 = AutoModelForCausalLM.from_pretrained(
    REPO, revision=REV, dtype=torch.float16).eval()  # float16
big = []                       # largest number after each block
for block in m16.model.layers:
    block.register_forward_hook(
        lambda m, inp, out: big.append(float(out.abs().max())))
P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
logits = m16(ids).logits[0, -1]
p = torch.softmax(logits.float(), -1)
print("largest number after any block:", max(big))
print("float16 holds up to:           ",
      torch.finfo(torch.float16).max)
print("any inf or NaN in the scores:",
      bool((~logits.isfinite()).any()))
top = tok.decode([int(p.argmax())])
print(f"top word: {top!r} {float(p.max()):.1%}")
