# checks.py (research only): answers to the chapter's comprehension checks
import torch
bf = lambda x: torch.tensor(x, dtype=torch.float64).bfloat16().item()
f16 = lambda x: torch.tensor(x, dtype=torch.float64).half().item()
print("12 bits:", 2 ** 12, " int16 32767 + 2:", (torch.tensor([32767], dtype=torch.int16) + 2).item())
print("fixed step 0.001 reaches:", 32767 * 0.001)
print("0.00123456 to 3 digits:", f"{0.00123456:.2e}", " step there:", 10.0 ** (-3 - 2))
v = torch.linspace(42, 44, 10001, dtype=torch.float64).bfloat16().unique().tolist(); print("bf16 step near 42:", v[1] - v[0])
print("21.07 ->", bf(21.07), " 512 + 1 ->", bf(513.0), " 100000 -> bf16", bf(100000.0), " f16", f16(100000.0))
b = "0100000000000000"; print(b, "->", torch.tensor([int(b, 2)], dtype=torch.int32).to(torch.uint16).view(torch.bfloat16).item())
print("21.30 ->", bf(21.30), " 21.40 ->", bf(21.40), " 21.33 ->", bf(21.33), " 21.42 ->", bf(21.42))
print("459,401,112 / 229,693,184 =", 459401112 / 229693184, "; x4", 229693184 * 4, " x1", 229693184, " x0.5", 229693184 // 2)
