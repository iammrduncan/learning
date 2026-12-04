# ids.py
from load import tok, model

for text in ("The capital of France is", " Parisian"):
    ids = tok(text).input_ids
    print(" ".join(repr(tok.decode([i])) for i in ids))
    print(ids)
print("vocabulary:", model.config.vocab_size, "tokens")
