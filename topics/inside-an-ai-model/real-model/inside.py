# inside.py
import torch
from load import tok, model

text = "The capital of France is"
ids = tok(text, return_tensors="pt").input_ids
m = model.model
def show(name):
    def hook(module, inputs, out):
        print(f"{name:25} {tuple(out.shape)}")
    return hook
m.embed_tokens.register_forward_hook(show("embeddings"))
for i, layer in enumerate(m.layers):
    kind = model.config.layer_types[i]
    hook = show(f"block {i:>2} ({kind})")
    layer.register_forward_hook(hook)
m.embedding_norm.register_forward_hook(show("final norm"))
model.lm_head.register_forward_hook(show("output layer"))
print("token IDs", tuple(ids.shape), ids[0].tolist())
with torch.no_grad():
    model(ids)
