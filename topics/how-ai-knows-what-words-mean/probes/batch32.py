# batch32.py (research only): row alone vs in a batch, bf16 and float32, real activations
import torch
from load import tok, model
w1 = model.model.layers[0].feed_forward.w1
seen = {}
w1.register_forward_hook(lambda m, inp, out: seen.update(x=inp[0]))
for text in ("The capital of France is", "The capital of France is Paris. " * 50):
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        model(ids)
    x = seen["x"][0]
    for dt in (torch.bfloat16, torch.float32):
        X, W = x.to(dt), w1.weight.to(dt)
        with torch.no_grad():
            full = X @ W.T
            alone = torch.stack([X[t] @ W.T for t in range(X.shape[0])])
        diff = (full.float() - alone.float()).abs()
        print(f"{X.shape[0]:>4} rows {str(dt):15} rows identical {int((diff.amax(1) == 0).sum()):>4}/{X.shape[0]}  max abs diff {diff.max().item():.3g}")
