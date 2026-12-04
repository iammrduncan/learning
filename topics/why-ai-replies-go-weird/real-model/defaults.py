# defaults.py
from load import model

g = model.generation_config        # loaded from the file
for k in ("do_sample", "temperature", "top_k",
          "repetition_penalty", "eos_token_id"):
    print(f"{k:20} {getattr(g, k)}")
