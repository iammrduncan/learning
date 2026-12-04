# tie3.py
scores = {"B": 1.002, "A": 1.004, "C": 1.001}   # A leads
kept = {k: float(f"{v:.2e}") for k, v in scores.items()}
print("kept 3 digits:", kept)
print("best before:", max(scores, key=scores.get),
      "  best after:", max(kept, key=kept.get))
