# sig3.py
numbers = [0.000000000267391, 0.031494140625,
           21.0286, 229693184.0]
for x in numbers:
    kept = f"{x:.2e}"          # 3 significant digits, a power
    off = abs(float(kept) - x) / x
    print(f"{x:>16} -> {kept}   off by {off:.2%}")
