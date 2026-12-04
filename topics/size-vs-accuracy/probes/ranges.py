# ranges.py (research only): how big and how small are the model's numbers?
import torch
from load import tok, model
torch.set_grad_enabled(False)
W = torch.cat([p.detach().flatten().float() for p in model.parameters()])
a = W.abs(); nz = a[a > 0]
print("parameters", W.numel(), "zeros", int((a == 0).sum()))
print("largest |w|", float(a.max()), " smallest nonzero |w|", float(nz.min()))
print("|w| < 2^-14 (below float16 normals):", int(((a > 0) & (a < 2**-14)).sum()))
print("|w| < 2^-24 (below every float16 > 0):", int(((a > 0) & (a < 2**-24)).sum()))
w16 = W.half()
print("change when stored as float16:", int((w16.float() != W).sum()), " become 0:", int(((w16 == 0) & (W != 0)).sum()), " inf:", int(w16.isinf().sum()))
for n, p in model.named_parameters():
    pa = p.detach().abs().float()
    if pa.max() > 20 or n.endswith("embed_tokens.weight"):
        print(f"  {n:45} max {float(pa.max()):9.4f} min>0 {float(pa[pa>0].min()):.3e}")
# activations
blocks = model.model.layers
prompts = {"france": "The capital of France is", "spain": "The capital of Spain is",
           "bank": "I put my money in the bank", "long": "The capital of France is Paris. " * 50}
chat = {"chat-france": "What is the capital of France?", "chat-slogan": "Write a one-line slogan for a coffee shop.",
        "chat-colors": "Name three colors.", "chat-cando": "What can this model do?"}
lin = {}
for n, m in model.named_modules():
    if isinstance(m, torch.nn.Linear):
        m.register_forward_hook(lambda m, i, o, n=n: lin.update({n + ".in": max(lin.get(n + ".in", 0), float(i[0].abs().max())), n + ".out": max(lin.get(n + ".out", 0), float(o.abs().max()))}))
outs = {}
for i, b in enumerate(blocks):
    b.register_forward_hook(lambda m, inp, out, i=i: outs.__setitem__(i, out[0] if isinstance(out, tuple) else out))
emb = {}
model.model.embed_tokens.register_forward_hook(lambda m, i, o: emb.update(x=o))
def run(name, ids):
    model(ids)
    mx = [float(outs[i].abs().max()) for i in range(14)]
    pos = [int(outs[i].abs().amax(-1)[0].argmax()) for i in range(14)]
    print(f"{name:12} {ids.shape[1]:4} tok  emb {float(emb['x'].abs().max()):.3f}  block outs max:", " ".join(f"{v:.0f}" for v in mx), " at pos", pos[-1])
for k, t in prompts.items():
    run(k, tok(t, return_tensors="pt").input_ids)
for k, t in chat.items():
    ids = tok.apply_chat_template([{"role": "user", "content": t}], add_generation_prompt=True, return_tensors="pt", tokenize=True)["input_ids"]
    run(k, ids)
top = sorted(lin.items(), key=lambda kv: -kv[1])[:8]
print("largest linear inputs/outputs over all prompts:")
for k, v in top: print(f"  {k:40} {v:.1f}")
