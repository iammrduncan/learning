# match.py
import textwrap, torch
from load import model

ff = model.model.layers[0].feed_forward
w1 = ff.w1.weight              # (2560, 1024)
w2 = ff.w2.weight              # (1024, 2560)
x = torch.zeros(2, 6, 1024, dtype=torch.bfloat16)
tries = {"x @ w1.T":        lambda: x @ w1.T,
         "x @ w1.T @ w2.T": lambda: x @ w1.T @ w2.T,
         "x @ w1":          lambda: x @ w1,
         "x @ w1.T @ w1.T": lambda: x @ w1.T @ w1.T}
for label, f in tries.items():
    try:
        print(f"{label:16} -> {tuple(f().shape)}")
    except RuntimeError as e:
        print(f"{label:16} -> RuntimeError:")
        print(textwrap.fill(str(e), 58, initial_indent="    ",
                            subsequent_indent="    "))
