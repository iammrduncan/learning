# config.py
from load import model

c = model.config
for k in ("vocab_size", "hidden_size", "intermediate_size",
          "num_hidden_layers", "num_attention_heads",
          "num_key_value_heads", "conv_L_cache"):
    print(f"{k:20} {getattr(c, k)}")
