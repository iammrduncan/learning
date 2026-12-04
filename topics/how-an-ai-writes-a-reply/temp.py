# temp.py
import math


def softmax(scores, temperature=1.0):
    scaled = [s / temperature for s in scores]
    top = max(scaled)                  # shifting keeps all gaps
    powers = [math.exp(s - top) for s in scaled]
    total = sum(powers)
    return [p / total for p in powers]


words = [" tired", " great", " hungry"]
scores = [2.0, 1.0, -1.0]
for t in (0.1, 1.0, 2.0):
    ps = softmax(scores, t)
    row = "  ".join(f"{w.strip()} {p:6.1%}"
                    for w, p in zip(words, ps))
    print(f"temp {t}: {row}")
