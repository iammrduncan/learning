# vote_dot.py
def dot(a, b):
    total = 0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


target = [2, -1, 0]
candidates = {
    "match":   [3, -2, 0],     # same signs in active slots
    "clash":   [-3, 2, 0],     # opposite signs
    "abstain": [0, 0, 5],      # nonzero only where target is 0
    "cancel":  [1, 2, 0],      # +2 and -2 balance to 0
}
for label, vec in candidates.items():
    votes = [target[i] * vec[i] for i in range(len(target))]
    print(f"{label:7} {str(vec):11} votes {str(votes):11}"
          f" -> {dot(target, vec)}")
