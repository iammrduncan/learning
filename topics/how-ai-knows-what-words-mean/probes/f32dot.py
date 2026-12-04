# f32dot.py (research only): the Paris score in float32 and bf16
import torch
from load import tok, model
ids = tok("The capital of France is", return_tensors="pt").input_ids
seen = {}
model.lm_head.register_forward_hook(lambda m, inp, out: seen.update(h=inp[0]))
with torch.no_grad():
    logits = model(ids).logits
h = seen["h"][0, -1]; E = model.lm_head.weight
s32 = h.float() @ E.float().T
print("Paris float32 dot", round(float(s32[5242]), 4), "bf16 model", float(logits[0, -1, 5242]))
print("float32 scores rounded to bf16 equal model scores in", int((s32.bfloat16() == logits[0, -1]).sum()), "of 65536 rows; max abs diff", float((s32 - logits[0, -1].float()).abs().max()))
print("logit range", float(logits[0, -1].min()), float(logits[0, -1].max()))
