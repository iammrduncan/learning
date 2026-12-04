# reply_loop.py
import math
import random

VOCAB = ["<start>", " Coffee", " Brew", " meets", " warms",
         " people.", " mornings.", "<end>"]
STOP_ID = 7
SCORES = {                   # example scores by last token ID
    0: [0.0, 2.0, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0],
    1: [0.0, 0.0, 0.0, 2.4, 1.4, 0.0, 0.0, 0.0],
    2: [0.0, 0.0, 0.0, 1.2, 2.2, 0.0, 0.0, 0.0],
    3: [0.0, 0.0, 0.0, 0.0, 0.0, 2.5, 1.1, 0.0],
    4: [0.0, 0.0, 0.0, 0.0, 0.0, 1.1, 2.5, 0.0],
    5: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0],
    6: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0],
}


def softmax(scores, temperature=1.0):
    scaled = [s / temperature for s in scores]
    top = max(scaled)                  # prevents exp overflow
    powers = [math.exp(s - top) for s in scaled]
    total = sum(powers)
    return [p / total for p in powers]


def generate(ids, temperature=1.0, greedy=False):
    out = list(ids)
    for _ in range(10):
        probs = softmax(SCORES[out[-1]], temperature)
        if greedy:
            nxt = max(range(len(probs)), key=probs.__getitem__)
        else:
            nxt = random.choices(range(len(probs)), probs)[0]
        out.append(nxt)
        if nxt == STOP_ID:             # outer code stops
            break
    return out


for label, kw in (("greedy", dict(greedy=True)),
                  ("temp 1", dict(temperature=1.0)),
                  ("temp 0.1", dict(temperature=0.1))):
    random.seed(1)
    seq = generate([0], **kw)
    reply = "".join(VOCAB[i] for i in seq[1:-1]).strip()
    print(f"{label:8} {seq} -> {reply!r}")
