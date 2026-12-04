# dtypes.py (research only): the number format of what flows through the bf16 model on this laptop
import torch
from load import tok, model
torch.set_grad_enabled(False)
kinds = {}
for n, m in model.named_modules():
    if n.count(".") <= 2 and n:
        m.register_forward_hook(lambda m, i, o, n=n: kinds.setdefault(str(o.dtype) if torch.is_tensor(o) else str(type(o).__name__), set()).add(n.split(".")[-1] if n.count(".") < 2 else "layers.*"))
ids = tok("The capital of France is", return_tensors="pt").input_ids
out = model(ids)
print("input IDs:", ids.dtype, " scores:", out.logits.dtype)
for k, v in kinds.items(): print(k, sorted(v))
print("parameter formats:", {str(p.dtype) for p in model.parameters()}, " buffers:", {(n, str(b.dtype)) for n, b in model.named_buffers()})
