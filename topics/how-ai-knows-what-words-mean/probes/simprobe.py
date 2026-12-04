# simprobe.py (research only): every closeness probe behind M02, unfiltered
import torch
from load import tok, model
torch.set_grad_enabled(False)
E = model.model.embed_tokens.weight.float(); E = E / E.norm(dim=1, keepdim=True)
def i1(w):
    i = tok(w, add_special_tokens=False).input_ids; return i[0] if len(i) == 1 else None
print("== nearest rows (cosine on the embedding table), top 10, unfiltered")
for w in [" Paris", " doctor", " king", " car", " cat", " big", " happy", " bank", " Mike", " NYC", " Liz"]:
    top = (E @ E[i1(w)]).topk(11)
    print(repr(w), [(tok.decode([j]), round(v, 3)) for v, j in zip(top.values.tolist(), top.indices.tolist())][1:])
print("== pairs (None = not one token)")
for a, b in [("cat","car"),("cat","cut"),("cat","kitten"),("happy","glad"),("Bob","Robert"),("Bob","Michael"),("Bill","William"),("Bill","Robert"),("Mike","Michael"),("Mike","Robert"),("Tom","Thomas"),("Tom","Michael"),("Jim","James"),("Jim","Thomas"),("Liz","Elizabeth"),("Liz","Margaret"),("Dick","Richard"),("Dick","James")]:
    x, y = i1(" " + a), i1(" " + b)
    print(a, b, None if x is None or y is None else round(float(E[x] @ E[y]), 3))
seen = {}
model.lm_head.register_forward_hook(lambda m, i, o: seen.update(h=i[0]))
def run(t):
    lg = model(tok(t, return_tensors="pt").input_ids).logits[0, -1].float()
    h = seen["h"][0, -1].float(); return h / h.norm(), torch.softmax(lg, -1)
for g in [["I put my money in the bank", "She deposited cash at the bank", "I sat on the grass by the bank", "We fished from the river bank", "He opened an account at the bank", "The boat drifted toward the bank"],
          ["I flew to New York", "I flew to the Big Apple", "I flew to NYC", "I flew to Chicago", "I ate a big apple"]]:
    print("== last-position closeness after the blocks")
    H = [run(t)[0] for t in g]
    for i, t in enumerate(g): print("  ".join(f"{float(H[i] @ H[j]):.3f}" for j in range(len(g))), t)
print("== next-word top 3")
for t in ["The Big Apple is a nickname for", "The Windy City is a nickname for", "The Eternal City is a nickname for"]:
    v, i = run(t)[1].topk(3); print(t, "->", [(tok.decode([int(a)]), round(float(b), 3)) for b, a in zip(v, i)])
