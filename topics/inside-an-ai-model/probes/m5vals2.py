# m5vals2.py
import torch, json
from load import tok, model
ids = tok("The capital of France is", return_tensors="pt").input_ids
E = model.model.embed_tokens.weight.detach().float()
emb = [[round(float(v),4) for v in E[i,:48]] for i in ids[0].tolist()]
with torch.no_grad():
    lg = model(ids).logits[0].float()
samp = [[round(float(v),2) for v in lg[p, ::512]] for p in range(6)]
top = [(tok.convert_ids_to_tokens(int(lg[p].argmax())), int(lg[p].argmax()), round(float(torch.softmax(lg[p],-1).max()),4)) for p in range(6)]
print(json.dumps({"emb48": emb, "logits_every512": samp, "top_per_pos": top, "logit_range": [float(lg.min()), float(lg.max())]}))
