# onebyte.py
def q8(xs, peak):              # 1 byte: 256 even values
    s = peak / 127             # signed steps: -128 to +127
    return [max(-128, min(127, round(x / s))) * s for x in xs]

# Verified LFM2.5-230M landmarks: max weight 3.89, output 73.0
for name, peak in (("weights (3.89)", 3.890625),
                   ("output  (73.0)", 73.0)):
    s = peak / 127
    n = 2 * round(0.0693 / s) + 1  # 99th pct weight = 0.0693
    u = "value" if n == 1 else "values"
    print(f"{name}: step {s:.4f}, zero < {s / 2:.4f},"
          f" 99% in {n} {u}")

# 1,024-pair score at Paris scale (median 0.016 + max 3.89)
w = [((-1) ** i) * (0.001 + ((i * 17) % 30) * 0.001)
     for i in range(1023)] + [3.890625]
r = [((-1) ** i) * (0.5 + ((i * 13) % 7) * 0.3)
     for i in range(1023)] + [0.0]
k = 21.0286 / sum(a * b for a, b in zip(w, r))
x = [b * k for b in r]
wg = q8(w, max(abs(v) for v in w))
wgrp = [v for i in range(0, 1024, 64)
        for v in q8(w[i:i + 64], max(map(abs, w[i:i + 64])))]
dot = lambda vs: sum(a * b for a, b in zip(vs, x))
print(f"exact score:      {dot(w):.4f}")
print(f"global 1-byte:    {dot(wg):.4f}"
      f"  ({wg.count(0)} of 1,024 -> 0)")
print(f"grouped (per 64): {dot(wgrp):.4f}"
      f"  ({wgrp.count(0)} of 1,024 -> 0)")
