# formats.py (research only): the same model loaded as bfloat16, float16 and float32
import sys, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_grad_enabled(False)
REPO = "LiquidAI/LFM2.5-230M"; REV = "40cb2ad3b3044d5a41eee083a6103c8b523afa45"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
models = {d: AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=getattr(torch, d)).eval()
          for d in ("bfloat16", "float16", "float32")}
ids = tok("The capital of France is", return_tensors="pt").input_ids
for d, m in models.items():
    lg = m(ids).logits[0, -1]
    p = torch.softmax(lg.float(), -1); v, i = p.topk(5)
    print(f"{d:9} inf/nan {bool(~torch.isfinite(lg).all())}  Paris score {float(lg[5242]):.4f}  top5",
          [(tok.decode([int(a)]), round(float(b), 4)) for b, a in zip(v, i)])
qs = ["What is the capital of France?", "What is the capital of France? Answer in one sentence.",
      "Write a one-line slogan for a coffee shop.", "Name three colors.", "What can this model do?"]
for q in qs:
    x = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                return_tensors="pt", tokenize=True)["input_ids"]
    outs = {}
    for d, m in models.items():
        o = m.generate(x, max_new_tokens=40, do_sample=False, repetition_penalty=1.0)[0, x.shape[1]:]
        outs[d] = o.tolist()
        print(f"  {d:9} {tok.decode(o, skip_special_tokens=True)!r}")
    print("  same tokens bf16/f16/f32:", outs["bfloat16"] == outs["float16"], outs["bfloat16"] == outs["float32"])
