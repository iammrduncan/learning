# matmul_shapes.py
def dot(a, b):
    total = 0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


def transpose(grid):
    cols = range(len(grid[0]))
    return [[row[c] for row in grid] for c in cols]


def list_first(vec, grid):         # vec meets each column
    rows = range(len(grid))
    cols = range(len(grid[0]))
    return [sum(vec[r] * grid[r][c] for r in rows)
            for c in cols]


# Batching: two lists through the same rows never mix
W = [[1, 1, 1], [1, 0, -1]]
xs = [[4, 1, 3], [0, 2, 5]]
batch = [[dot(row, x) for row in W] for x in xs]
alone = [dot(row, xs[1]) for row in W]
print("batch:", batch,
      " list 1 alone == batch[1]:", alone == batch[1])

# Length check: indexed loop crashes; zip drops silently
a, b = [2, 0, 1], [3, 5]
try:
    dot(a, b)
except IndexError as err:
    print("indexed loop:", type(err).__name__, "-", err)
print("zip pairs (2 of 3):", list(zip(a, b)))

# Side rule: grid-first (rows) vs list-first (columns)
G = [[1, 2, 3], [4, 5, 6]]         # 2 rows of 3
GT = transpose(G)                  # 3 rows of 2, same numbers
v = [1, 0, 1]
print("grid-first (rows):      ", [dot(row, v) for row in G])
print("list-first (columns):   ", list_first([1, 1], G))
print("list-first on G.T:      ", list_first(v, GT))

# Square-matrix trap: identical 2x2 size, different answers
S = [[1, 2], [0, 1]]
ST = transpose(S)
u = [3, 4]
s_out = [dot(row, u) for row in S]
st_out = [dot(row, u) for row in ST]
same_shape = (len(S), len(S[0])) == (len(ST), len(ST[0]))
print("square stored: ", S, "->", s_out)
print("square flipped:", ST, "->", st_out,
      "same shape:", same_shape)
