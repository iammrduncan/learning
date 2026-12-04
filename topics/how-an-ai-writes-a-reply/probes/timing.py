# timing.py
import time, torch
from load import tok, model

msgs = [{"role": "user", "content": "Name three colors."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt", tokenize=True)["input_ids"]
print("torch", torch.__version__, "threads", torch.get_num_threads())
for dtype in (torch.bfloat16, torch.float32):
    model.to(dtype)
    model.generate(ids, max_new_tokens=8, do_sample=False)      # warm-up
    for _ in range(3):
        t0 = time.perf_counter()
        out = model.generate(ids, max_new_tokens=64, min_new_tokens=64,
                             do_sample=False)
        dt = time.perf_counter() - t0
        n = out.shape[1] - ids.shape[1]
        print(f"{str(dtype):15} {n} new tokens in {dt:.2f} s = {n/dt:.1f} tok/s")
