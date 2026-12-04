# near.py
import torch
from load import tok, model
torch.set_grad_enabled(False)

E = model.model.embed_tokens.weight.float()
E = E / E.norm(dim=1, keepdim=True)    # even out the sizes
for word in [" Paris", " doctor", " king"]:
    i = tok(word, add_special_tokens=False).input_ids[0]
    close = (E @ E[i]).topk(12).indices.tolist()[1:]
    names = [tok.decode([j]) for j in close]
    same = [n for n in names if n.strip().lower()
            == word.strip().lower()]
    other = [n for n in names if n not in same][:5]
    print(f"{word!r}  same word: {' '.join(map(repr, same))}")
    print(f"   nearest: {' '.join(map(repr, other))}")
