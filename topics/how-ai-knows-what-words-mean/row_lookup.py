# row_lookup.py
TABLE = [
    [0.0, 0.0, 0.0],       # row 0
    [0.1, -0.2, 0.3],      # row 1
    [0.5, 0.4, -0.1],      # row 2
    [-0.3, 0.2, 0.2],      # row 3
]

ids = [2, 3, 2]
picked = [TABLE[i] for i in ids]     # row lookup, zero math
for token_id, row in zip(ids, picked):
    print(f"ID {token_id} -> {row}")
print("same ID gives same row:", picked[0] == picked[2])
print(f"{len(ids)} IDs in -> {len(picked)} lists of"
      f" {len(picked[0])} numbers out")
