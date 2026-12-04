# pick.py
import random

probs = {" tired": 0.5, " great": 0.3, " hungry": 0.2}


def greedy(probs):
    return max(probs, key=probs.get)   # always the top choice


def sample(probs):                     # weighted random draw
    return random.choices(list(probs), list(probs.values()))[0]


print("greedy: ", *[greedy(probs).strip() for _ in range(6)])
random.seed(0)
draws = [sample(probs) for _ in range(1000)]
print("sampled:", *[w.strip() for w in draws[:6]])
for w in probs:
    print(f"  {w!r:9} drawn {draws.count(w):4} of 1000")
