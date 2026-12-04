# names_census.py (probe): full list of parameter tensor names, shapes, and counts
from load import model

for name, p in model.named_parameters():
    print(name, tuple(p.shape), p.numel())
