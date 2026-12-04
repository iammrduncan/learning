# softmax.py
import math


def softmax(scores):
    top = max(scores)                  # shifting keeps all gaps
    powers = [math.exp(s - top) for s in scores]
    total = sum(powers)
    return [p / total for p in powers]


words = [" tired", " great", " hungry"]
scores = [2.0, 1.0, -1.0]
probs = softmax(scores)
for w, s, p in zip(words, scores, probs):
    print(f"{w!r:9} score {s:5.1f} -> {p:6.1%}")
print("sum:", f"{sum(probs):.0%}")
shifted = softmax([s + 10.0 for s in scores])
print("same after +10:", [round(p, 4) for p in probs]
      == [round(p, 4) for p in shifted])
