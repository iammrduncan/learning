# total.py
def bf16(x):                   # keep 8 significant bits
    if x == 0:
        return 0.0
    power = 0
    while abs(x) >= 2.0 ** (power + 1):
        power += 1
    while abs(x) < 2.0 ** power:
        power -= 1
    step = 2.0 ** (power - 7)  # 1 bit before the point, 7 after
    return round(x / step) * step     # nearest, ties to even
print("256 + 1 =", bf16(256 + 1))
total = 0.0
for i in range(1000):
    total = bf16(total + 1)    # a running total in two bytes
print("1 added 1,000 times:", total)
