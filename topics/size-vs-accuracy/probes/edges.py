# edges.py (research only): token IDs as bfloat16; two-byte running totals over many positions; the tie prefix
import torch
from load import tok, model
torch.set_grad_enabled(False)
for i in (5242, 1098, 5706, 803, 4481, 856, 65535):
    b = int(torch.tensor(float(i)).bfloat16().item())
    print(f"ID {i:5} {tok.decode([i])!r:12} as bfloat16 -> {b:5} {tok.decode([b]) if b < 65536 else '(none)'!r}")
ids = tok("The capital of France is", return_tensors="pt").input_ids
bad = torch.tensor(ids.float().bfloat16().long())
print("France prompt as bf16 IDs:", bad.tolist(), repr(tok.decode(bad[0])))
p = torch.softmax(model(bad).logits[0, -1].float(), -1); v, i = p.topk(3)
print("  its top 3:", [(tok.decode([int(a)]), round(float(b), 3)) for b, a in zip(v, i)])
# two-byte running total in the output layer, at every position of several prompts
texts = ["The capital of France is", "The capital of Spain is", "I put my money in the bank",
         "Once upon a time there was a small robot who wanted to learn how to paint the sea.",
         "The capital of France is Paris. The capital of Spain is Madrid. The capital of Italy is"]
seen = {}
model.lm_head.register_forward_hook(lambda m, inp, out: seen.update(h=inp[0]))
E = model.lm_head.weight.float()
flips = pos = 0
for t in texts:
    x = tok(t, return_tensors="pt").input_ids
    L = model(x).logits[0]
    H = seen["h"][0].float()
    for j in range(H.shape[0]):
        tot = torch.zeros(65536)
        for k in range(1024):
            tot = (tot + E[:, k] * H[j, k]).bfloat16().float()
        a, b = int(tot.argmax()), int(L[j].argmax())
        pos += 1; flips += a != b
        if a != b: print(f"  flip in {t[:30]!r} pos {j}: model {tok.decode([b])!r} 2-byte total {tok.decode([a])!r}")
print("positions:", pos, " top word changed by a 2-byte running total:", flips)
gen = [9151, 938, 2204]
print("'Here are three' tokenizes to", tok("Here are three", add_special_tokens=False).input_ids, "; generate produced", gen)
