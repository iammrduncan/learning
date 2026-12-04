# pairs.py
import torch
from load import tok, model
torch.set_grad_enabled(False)

E = model.model.embed_tokens.weight.float()
E = E / E.norm(dim=1, keepdim=True)    # even out the sizes
def row(word):
    return E[tok(word, add_special_tokens=False).input_ids[0]]
for a, b in [(" big", " large"), (" big", " bag"),
             (" doctor", " physician"),
             (" doctor", " doctrine"),
             (" Mike", " Michael"), (" Mike", " Robert")]:
    print(f"{a!r:9} vs {b!r:12} closeness"
          f" {float(row(a) @ row(b)):.2f}")
