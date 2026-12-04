# tie_gen.py (research only): the colors tie inside generate(); the same model with only its final scores kept in float32
import torch
from transformers import AutoModelForCausalLM
from load import tok, model, REPO, REV
torch.set_grad_enabled(False)
x = tok.apply_chat_template([{"role": "user", "content": "Name three colors."}], add_generation_prompt=True,
                            return_tensors="pt", tokenize=True)["input_ids"]
g = model.generate(x, max_new_tokens=40, do_sample=False, repetition_penalty=1.0, output_logits=True, return_dict_in_generate=True)
l3 = g.logits[3][0]; v, i = l3.topk(4); p = torch.softmax(l3, -1)
print("generate() step 3:", [(tok.decode([int(a)]), float(b), round(float(p[a]), 4)) for b, a in zip(v, i)])
print("picked:", repr(tok.decode([int(g.sequences[0, x.shape[1] + 3])])), " IDs well/commonly/classic:",
      [tok(w, add_special_tokens=False).input_ids[0] for w in (" well", " commonly", " classic")])
bf = g.sequences[0, x.shape[1]:]
print("bf16 reply:   ", repr(tok.decode(bf, skip_special_tokens=True)))
m32 = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32).eval()
f32 = m32.generate(x, max_new_tokens=40, do_sample=False, repetition_penalty=1.0)[0, x.shape[1]:]
print("float32 reply:", repr(tok.decode(f32, skip_special_tokens=True)))
W = model.lm_head.weight
model.lm_head.forward = lambda hh: hh.float() @ W.float().T      # scores summed in float32, never rounded to 2 bytes
o = model.generate(x, max_new_tokens=40, do_sample=False, repetition_penalty=1.0)[0, x.shape[1]:]
print("bf16 model, float32 scores:", repr(tok.decode(o, skip_special_tokens=True)))
print("same tokens as the float32 model:", torch.equal(o, f32), " first", next((k for k in range(min(len(o), len(f32))) if o[k] != f32[k]), None), "differs")
