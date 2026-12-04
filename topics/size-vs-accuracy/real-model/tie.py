# tie.py
import torch
from load import tok, model
torch.set_grad_enabled(False)  # we only read

msgs = [{"role": "user", "content": "Name three colors."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              tokenize=True)["input_ids"]
ids += tok("Here are three", add_special_tokens=False).input_ids
seen = {}                      # what the output layer receives
model.lm_head.register_forward_hook(
    lambda m, inp, out: seen.update(h=inp[0]))
scores = model(torch.tensor([ids])).logits[0, -1]
h, E = seen["h"][0, -1].float(), model.lm_head.weight.float()
print("reply so far: 'Here are three'")
print(f"{'':13}{'precise sum':>12}{'bfloat16':>10}{'ID':>7}")
for w in (" commonly", " well", " classic"):
    i = tok(w, add_special_tokens=False).input_ids[0]
    print(f"{w!r:13}{float(E[i] @ h):>12.4f}"
          f"{float(scores[i]):>10}{i:>7}")
pick = int(scores.argmax())
print("the model picks:", repr(tok.decode([pick])))
