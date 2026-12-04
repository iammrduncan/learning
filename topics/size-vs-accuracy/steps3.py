# steps3.py
def step3(x):                  # gap to the next 3-digit value
    power = int(f"{x:.2e}".split("e")[1])
    return 10.0 ** (power - 2)
for x in [1.0, 21.0, 1000.0]:
    s = step3(x)
    print(f"near {x:g}: {x:g}, {x + s:g}, {x + 2 * s:g}, ..."
          f"  step {s:g}")
