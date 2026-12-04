# naive_one_byte_lfm.py (pending_local_model_run)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "LiquidAI/LFM2.5-230M"
REV = "40cb2ad3b3044d5a41eee083a6103c8b523afa45"
torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
m = AutoModelForCausalLM.from_pretrained(
    REPO, revision=REV, dtype=torch.bfloat16).eval()

peak = max(float(p.abs().max()) for p in m.parameters())
step = peak / 127.0            # one global 256-value grid
z = n = 0
for p in m.parameters():
    q = torch.round(p.float() / step).clamp(-128, 127) * step
    z += int(((q == 0) & (p != 0)).sum()); n += p.numel()
    p.copy_(q.to(p.dtype))
print(f"step: {step:.4f}  zeroed: {z:,} ({z / n:.1%})")
ids = tok("The capital of France is", return_tensors="pt")
pr = torch.softmax(m(ids.input_ids).logits[0, -1].float(), -1)
v, i = pr.topk(3)
print("top 3:", [(tok.decode([int(a)]), round(float(b), 3))
                 for b, a in zip(v, i)])
q = [{"role": "user", "content": "What is the capital of France?"}]
x = tok.apply_chat_template(q, add_generation_prompt=True,
    return_tensors="pt", tokenize=True)["input_ids"]
out = m.generate(x, max_new_tokens=20, do_sample=False,
    repetition_penalty=1.0)[0, x.shape[1]:]
print("reply:", repr(tok.decode(out, skip_special_tokens=True)))
