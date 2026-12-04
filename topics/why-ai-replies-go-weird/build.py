# build.py
def grid(rows, cols):             # an empty grid of zeros
    return [[0] * cols for _ in range(rows)]

def build(config):                # every array, sized by config
    w, inner = config["width"], config["inner"]
    arrays = {"table": grid(config["vocab"], w)}
    for b in range(config["blocks"]):
        arrays[f"layers.{b}.w1"] = grid(inner, w)
        arrays[f"layers.{b}.w2"] = grid(w, inner)
    return arrays

def size(a):
    return f"{len(a)} rows of {len(a[0])}"

config = {"vocab": 5, "width": 3, "inner": 4, "blocks": 2}
saved = build(config)             # stands in for the saved file
for name, a in saved.items():
    print(f"{name:11} {size(a)}")

config["inner"] = 6               # edit one setting, then load
for name, a in build(config).items():
    if size(a) != size(saved[name]):
        print("cannot load", name)
        print("  saved:", size(saved[name]))
        print("  config wants:", size(a))
        break
