# cents.py
def store(x, step):            # nearest whole number of steps
    n = round(x / step)
    if not -32768 <= n <= 32767:
        return "too big"       # 16 bits: 65,536 whole numbers
    return f"{n * step:.4g}"
for step in [0.01, 0.0001]:
    lo, hi = -32768 * step, 32767 * step
    print(f"step {step}: from {lo:.6g} to {hi:.6g}")
for x in [12.34, 0.0315, 0.000123, 92.5]:
    print(f"{x:>8}:  step 0.01 -> {store(x, 0.01):<7}"
          f"  step 0.0001 -> {store(x, 0.0001)}")
