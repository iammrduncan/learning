# paris_rank.py
import torch
from load import tok, model
text = "The capital of France is"
for bos in (True, False):
    ids = tok(text, add_special_tokens=bos).input_ids
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor([ids])).logits[0, -1].float(), -1)
    p = float(probs[5242]); rank = int((probs > probs[5242]).sum()) + 1
    print("bos" if bos else "no-bos", ids, f"' Paris' id 5242 p {p:.6f} rank {rank}")
