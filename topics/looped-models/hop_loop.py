# hop_loop.py
names = ["Clue 0", "Clue 1", "Clue 2", "Vault"]
# One 4x4 grid (16 weights): 0->2, 2->1, 1->3, 3->3
W = [
    [0, 0, 0, 0],  # nothing points to Clue 0
    [0, 0, 1, 0],  # Clue 2 -> Clue 1
    [1, 0, 0, 0],  # Clue 0 -> Clue 2
    [0, 1, 0, 1],  # Clue 1 -> Vault, Vault stays
]
w = sum(len(row) for row in W)


def step(state):
    return [sum(a * b for a, b in zip(r, state)) for r in W]


state, ops = [1, 0, 0, 0], 0  # start: Clue 0 (3 hops)
print(f"stored weights: {w} (3 stacked = {w * 3})")
for k in range(1, 5):
    state = step(state)
    ops += w
    pos = names[state.index(max(state))]
    print(f"loop {k}: {state} -> {pos:<6} ops {ops:>2} w {w}")

easy = step([0, 1, 0, 0])     # Clue 1 is 1 hop away
pos = names[easy.index(max(easy))]
print(f"easy 1: {easy} -> {pos:<6} ops {w:>2} w {w}")
