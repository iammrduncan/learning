# count_ops.py
grid = [
    [1, 0],
    [0, 1],
    [1, 1],
]                                  # 3 rows of 2 -> 6 weights
tokens = [[5, 7], [1, 2]]          # 2 tokens, 2 numbers each
ops = 0
for vec in tokens:
    out = []
    for row in grid:
        total = 0
        for i in range(len(vec)):
            total += row[i] * vec[i]
            ops += 1               # one multiply-add
        out.append(total)
    print(f"token {vec} -> {out}  multiply-adds: {ops}")
weights = sum(len(row) for row in grid)
print(f"weights: {weights}  tokens: {len(tokens)}"
      f"  multiply-adds: {ops}")
