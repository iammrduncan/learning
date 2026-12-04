# answers.py
import torch
from transformers import AutoModelForCausalLM
from load import tok, model, REPO, REV
torch.set_grad_enabled(False)  # we only read

m32 = AutoModelForCausalLM.from_pretrained(
    REPO, revision=REV, dtype=torch.float32).eval()  # 4 bytes
P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
for name, m in (("bfloat16", model), ("float32", m32)):
    p = torch.softmax(m(ids).logits[0, -1].float(), -1)
    v, i = p.topk(3)
    top = [f"{tok.decode([int(t)]).strip()} {float(q):.1%}"
           for q, t in zip(v, i)]
    print(f"{name:9}", "  ".join(top))
asks = {"capital": "What is the capital of France?",
        "colors": "Name three colors.",
        "slogan": "Write a one-line slogan for a coffee shop."}
for name, q in asks.items():
    msgs = [{"role": "user", "content": q}]
    x = tok.apply_chat_template(msgs,
        add_generation_prompt=True, return_tensors="pt",
        tokenize=True)["input_ids"]
    a, b = (m.generate(x, max_new_tokens=40, do_sample=False,
            repetition_penalty=1.0)[0] for m in (model, m32))
    print(f"{name:8} same reply in both: {torch.equal(a, b)}")
