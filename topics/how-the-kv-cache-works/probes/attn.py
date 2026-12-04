# attn.py (research only)
import torch
from transformers import AutoModelForCausalLM
from load import tok, REPO, REV
m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.bfloat16, attn_implementation="eager").eval()
for text in ("The capital of France is", "The capital of France is Paris. " * 50):
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        out = m(ids, output_attentions=True)
    a = [x for x in out.attentions if x is not None]
    print(ids.shape[1], len(a), tuple(a[0].shape), a[0].numel())
