# names.py
from load import model

params = list(model.named_parameters())
print(len(params), "tensors")
for name, p in params:
    block = name.split(".")[2] if ".layers." in name else ""
    if block in ("", "0", "2"):          # one conv block, one attention block
        print(f"{name.removeprefix('model.'):38} {tuple(p.shape)}")
