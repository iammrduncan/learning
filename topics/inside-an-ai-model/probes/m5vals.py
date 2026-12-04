# m5vals.py
import torch
from load import tok, model
text = "The capital of France is"
ids = tok(text, return_tensors="pt").input_ids
print("ids", ids[0].tolist())
E = model.model.embed_tokens.weight
print("table", tuple(E.shape))
for i in ids[0].tolist():
    print(i, [round(float(v),4) for v in E[i,:4]])
model.config._attn_implementation = "eager"
with torch.no_grad():
    out = model(ids, output_attentions=True)
att = out.attentions
print("n att", len(att), [None if a is None else tuple(a.shape) for a in att])
for li,a in enumerate(att):
    if a is None: continue
    w = a[0].float().mean(0)[-1]
    print("block", li, "last-pos weights (mean over heads)", [round(float(v),3) for v in w])
print("conv L", model.config.conv_L_cache, "ff", model.config.intermediate_size, "heads", model.config.num_attention_heads)
