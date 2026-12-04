# vector.py
from load import tok, model

paris = tok(" Paris", add_special_tokens=False).input_ids[0]
v = model.model.embed_tokens.weight[paris].tolist()
print("' Paris' is token ID", paris)
print("its list holds", len(v), "numbers")
print("first five:", [round(n, 4) for n in v[:5]])
print("last one:  ", round(v[-1], 4))
