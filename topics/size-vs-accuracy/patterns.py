# patterns.py
patterns = [""]                # no bits yet: one empty pattern
for n in range(1, 17):         # add one bit at a time
    patterns = [p + b for p in patterns for b in "01"]
    if n == 2:
        print("2 bits:", patterns)
    if n in (2, 8, 16):
        print(f"{n:>2} bits: {len(patterns):>6,} patterns")
print("first:", patterns[0], " last:", patterns[-1])
