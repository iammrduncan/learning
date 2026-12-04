# grid_projection.py
def dot(a, b):
    total = 0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


def apply_grid(grid, vec):
    return [dot(row, vec) for row in grid]


target = [2, -1, 0]
candidates = [[-3, 2, 0], [0, 0, 5], [3, -2, 0]]
scores = apply_grid(candidates, target)
print("rank scores:", scores,
      "winner: row", scores.index(max(scores)))

narrow = [[1, 1, 1], [1, 0, -1]]         # 3 in -> 2 out
widen = [[1, 1, 1], [1, 0, -1],
         [0, 2, 0], [-1, 1, 1]]          # 3 in -> 4 out
sample = [4, 1, 3]
print("narrow (3 -> 2):", apply_grid(narrow, sample))
print("widen  (3 -> 4):", apply_grid(widen, sample))
