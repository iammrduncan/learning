# slice_trap.py
vocab = ["of", "is", "Paris", "Madrid"]
scores = [                                 # (2, 3, 4)
    [[5, 1, 0, 0], [0, 6, 1, 0], [0, 0, 9, 2]],  # France
    [[5, 1, 0, 0], [0, 6, 1, 0], [0, 0, 2, 9]],  # Spain
]


def top_word(row):
    return vocab[row.index(max(row))]


right = [p[-1] for p in scores]            # all prompts, last
wrong = scores[-1]                         # last prompt, all

print("Spain positions:", [top_word(r) for r in scores[1]])
print("right:", len(right), "rows ->",
      [top_word(r) for r in right])
print("wrong:", len(wrong), "rows ->",
      [top_word(r) for r in wrong])
