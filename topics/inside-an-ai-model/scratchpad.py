# scratchpad.py
stored = {
    "The": [1, 0, 2], "capital": [0, 3, 1], "of": [2, 2, 0],
    "France": [1, 4, 1], "is": [0, 1, 1],
}
weight_count = sum(len(row) for row in stored.values())


def run_call(words):
    """Read stored rows and create temporary per-word lists."""
    scratch, prev = [], [0, 0, 0]
    for word in words:
        row = list(stored[word])
        blended = [a + b for a, b in zip(row, prev)]
        scratch.extend([row, blended])
        prev = row
    return scratch


snapshot = {k: list(v) for k, v in stored.items()}
short_words = "The capital of France is".split()
long_words = short_words * 10

for words in (short_words, long_words):
    made = sum(len(vec) for vec in run_call(words))
    print(f"{len(words):>2} words -> scratchpad {made:>3}"
          f"  stored {weight_count}")
print("stored table unchanged:", stored == snapshot)
