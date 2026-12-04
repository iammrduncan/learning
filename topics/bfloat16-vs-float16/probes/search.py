# search.py (research only): greedy replies in bfloat16, float16 and float32, every prompt recorded
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_grad_enabled(False)
REPO = "LiquidAI/LFM2.5-230M"; REV = "40cb2ad3b3044d5a41eee083a6103c8b523afa45"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
M = {d: AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=getattr(torch, d)).eval()
     for d in ("bfloat16", "float16", "float32")}
chat = ["What is the capital of France?", "What is the capital of France? Answer in one sentence.",
        "Write a one-line slogan for a coffee shop.", "Name three colors.", "What can this model do?",
        "What is the capital of Spain?", "Name three animals.", "Name three fruits.",
        "Write a haiku about the sea.", "What is 12 times 7?", "Explain what a byte is in one sentence.",
        "Give me a name for a pet cat.", "Translate 'good morning' into French.",
        "List three programming languages.", "What color is the sky?", "Tell me a fun fact about octopuses."]
raw = ["The capital of France is", "The capital of Spain is", "I put my money in the bank",
       "We fished from the river bank", "Once upon a time"]
def ids_of(p, is_chat):
    if is_chat:
        return tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                       return_tensors="pt", tokenize=True)["input_ids"]
    return tok(p, return_tensors="pt").input_ids
ties = steps = 0
for p, c in [(p, True) for p in chat] + [(p, False) for p in raw]:
    x = ids_of(p, c)
    o = {d: m.generate(x, max_new_tokens=40, do_sample=False, repetition_penalty=1.0)[0, x.shape[1]:].tolist()
         for d, m in M.items()}
    b, h, f = o["bfloat16"], o["float16"], o["float32"]
    def first(a, z):
        return next((i for i, (u, v) in enumerate(zip(a, z)) if u != v), None if len(a) == len(z) else min(len(a), len(z)))
    kb, kh = first(b, f), first(h, f)
    # top-score ties along the bf16 reply
    full = torch.cat([x, torch.tensor([b])], 1)
    lg = M["bfloat16"](full).logits[0, x.shape[1] - 1: x.shape[1] - 1 + len(b)]
    top = lg.max(-1).values
    nt = int(((lg == top[:, None]).sum(-1) > 1).sum()); ties += nt; steps += len(b)
    print(f"{'chat' if c else 'raw '} {p!r}\n   bf16 vs f32 first diff: {kb}   f16 vs f32: {kh}   bf16 steps with a tie at the top: {nt}/{len(b)}")
    if kb is not None:
        ctx = torch.cat([x, torch.tensor([f[:kb]])], 1)
        for d, m in M.items():
            l = m(ctx).logits[0, -1].float(); v, i = l.topk(3)
            print(f"     {d:9}", [(tok.decode([int(a)]), round(float(s), 4)) for s, a in zip(v, i)])
        print("     bf16:", repr(tok.decode(b, skip_special_tokens=True))[:110])
        print("     f32: ", repr(tok.decode(f, skip_special_tokens=True))[:110])
print("bf16 reply steps with an exact tie at the top:", ties, "of", steps)
