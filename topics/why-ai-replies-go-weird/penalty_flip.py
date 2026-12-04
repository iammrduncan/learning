# penalty_flip.py
# Transformers repetition penalty (logits_process.py lines 409-412):
# positive scores divide by penalty; negative scores multiply by it.
def apply_penalty(score, used, penalty=1.05):
    if not used:
        return score
    return score / penalty if score > 0 else score * penalty


candidates = [
    ('"', 22.875, True),    # closing quote, used at step 0
    (":", 22.125, False),   # colon, unused so far
    ("neg", -4.000, True),  # negative score, also lowered
]
print(f"{'token':6}{'raw':>8}{'used':>7}{'after 1.05':>12}")
for tok, raw, used in candidates:
    after = apply_penalty(raw, used, 1.05)
    print(f"{tok:6}{raw:8.3f}{str(used):>7}{after:12.3f}")

winner_raw = max(candidates[:2], key=lambda c: c[1])[0]
winner_pen = max(candidates[:2], key=lambda c: apply_penalty(c[1], c[2]))[0]
print(f"raw winner: {winner_raw!r}  penalized winner: {winner_pen!r}")
