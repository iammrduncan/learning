# redo.py
prompt = [3, 1, 4]
def step(prev, t):                # one token's work:
    return prev + t               # its running total

def redo(n):                      # resend everything
    seq, work = list(prompt), 0
    for _ in range(n):
        total = 0
        for t in seq:
            total = step(total, t); work += 1
        seq.append(total % 10)
    return seq, work

def remember(n):                  # keep each result: a cache
    seq, cache, work, new = list(prompt), [0], 0, list(prompt)
    for _ in range(n):
        for t in new:
            cache.append(step(cache[-1], t)); work += 1
        new = [cache[-1] % 10]
        seq += new
    return seq, work

for name, f in (("redo", redo), ("remember", remember)):
    seq, work = f(5)
    print(f"{name:8} tokens {seq}  work {work}")
