# lookback.py
everything = []                   # every token so far
window = []                       # only the last three
new = [3, 1, 4]                   # the prompt
for step in range(5):
    for t in new:
        everything.append(t)
        window = (window + [t])[-3:]
    # rule A reads every token: how many beat the newest?
    a = sum(1 for t in everything if t > everything[-1])
    # rule B reads the last three: their sum, last digit
    b = sum(window) % 10
    print(f"step {step} sent {len(new)} | A kept "
          f"{len(everything)} says {a} | B kept {len(window)}"
          f" says {b}")
    new = [b]
