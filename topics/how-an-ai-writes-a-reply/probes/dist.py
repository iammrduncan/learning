# For each slogan run, record every generated token and, per step, the top-5 of the
# distribution the rule actually drew from (softmax of processed scores) and of the raw logits.
import sys, torch
from load import tok, model
Q = "Write a one-line slogan for a coffee shop."
ids = tok.apply_chat_template([{"role": "user", "content": Q}], add_generation_prompt=True,
    return_tensors="pt", tokenize=True)["input_ids"]
off = dict(repetition_penalty=1.0)
rules = {"greedy": dict(do_sample=False, **off),
         "shipped": dict(do_sample=True, temperature=0.1, top_k=50, repetition_penalty=1.05),
         "hot": dict(do_sample=True, temperature=1.0, top_k=50, **off)}
for name, seed in [("greedy", None), ("shipped", 0), ("shipped", 1), ("shipped", 2), ("hot", 0)]:
    if seed is not None: torch.manual_seed(seed)
    o = model.generate(ids, max_new_tokens=40, output_scores=True, output_logits=True,
                       return_dict_in_generate=True, **rules[name])
    new = o.sequences[0, ids.shape[1]:]
    print(f"== {name} seed={seed} {len(new)} tokens last={int(new[-1])}")
    for s, t in enumerate(new):
        pr = torch.softmax(o.scores[s][0].float(), -1)
        raw = torch.softmax(o.logits[s][0].float(), -1)
        tp = torch.topk(pr, 4); tr = torch.topk(raw, 4)
        f = lambda tk: " | ".join(f"{tok.decode([int(i)])!r}:{int(i)}:{float(p):.4f}" for p, i in zip(*tk))
        print(f"{s:2d} pick {tok.decode([int(t)])!r} id {int(t)} p_rule {float(pr[t]):.4f} p_raw {float(raw[t]):.4f}")
        print(f"     rule: {f(tp)}")
        print(f"     raw : {f(tr)}")
