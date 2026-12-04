# activations.py
import torch
from load import tok, model

made = []                    # numbers each layer hands on
def hook(module, inputs, out):
    made.append(out.numel())
for m in model.modules():    # every layer that holds weights
    if list(m.parameters(recurse=False)):
        m.register_forward_hook(hook)

params = sum(p.numel() for p in model.parameters())
for text in ("The capital of France is",
             "The capital of France is Paris. " * 50):
    ids = tok(text, return_tensors="pt").input_ids
    made.clear()
    with torch.no_grad():
        model(ids)
    print(f"{ids.shape[1]:>4} IDs  activations {sum(made):>12,}"
          f"  parameters {params:,}")
