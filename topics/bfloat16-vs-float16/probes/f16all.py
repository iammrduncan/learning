# f16all.py (research only): the float16 model's largest numbers over many prompts
import torch
from transformers import AutoModelForCausalLM
from load import tok, REPO, REV
torch.set_grad_enabled(False)
m16 = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float16).eval()
big = {}
def hook(name):
    return lambda m, inp, out: big.update({name: max(big.get(name, 0.0), float(inp[0].abs().max()), float(out.abs().max()))})
for n, mod in m16.named_modules():
    if isinstance(mod, torch.nn.Linear) or n.endswith("layers." + n.split(".")[-1]) and n.count(".") == 2:
        mod.register_forward_hook(hook(n))
chat = ["What is the capital of France?", "Write a one-line slogan for a coffee shop.", "Name three colors.",
        "What can this model do?", "Explain what a byte is in one sentence.", "Write a haiku about the sea.",
        "Tell me a fun fact about octopuses."]
raw = ["The capital of France is", "The capital of France is Paris. " * 50, "0 1 2 3 4 5 6 7 8 9 " * 40,
       "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!", "\n" * 200]
nonfinite = 0
for p in chat:
    x = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt", tokenize=True)["input_ids"]
    nonfinite += int((~m16(x).logits.isfinite()).sum())
for p in raw:
    x = tok(p, return_tensors="pt").input_ids
    nonfinite += int((~m16(x).logits.isfinite()).sum())
print("prompts:", len(chat) + len(raw), " inf or NaN scores:", nonfinite)
for k, v in sorted(big.items(), key=lambda kv: -kv[1])[:6]:
    print(f"  {k:40} largest |number| in or out: {v:.1f}")
print("float16 limit", torch.finfo(torch.float16).max)
