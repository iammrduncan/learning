# split.py
print(f"{'':9}{'bits':8}{'step near 1':13}largest")
for name, e, f in [("float16", 5, 10), ("bfloat16", 8, 7)]:
    step = f"1/{2 ** f}"       # the gap just above 1
    top = 2 ** (e - 1) - 1     # the biggest power of 2 it uses
    largest = (2 - 2.0 ** -f) * 2.0 ** top
    print(f"{name:9}{f'1+{e}+{f}':8}{step:13}{largest:.6g}")
