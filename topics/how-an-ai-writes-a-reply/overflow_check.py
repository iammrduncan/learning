# overflow_check.py
import math

scores = [21.0, 15.88, -14.06]     # top 2 and min from LFM2.5
for t in (1.0, 0.1, 0.02):
    try:
        raw = [math.exp(s / t) for s in scores]
        status = f"ok (max exp {max(raw):.2e})"
    except OverflowError as err:
        status = f"OverflowError ({err})"
    scaled = [s / t for s in scores]
    top = max(scaled)
    safe = [math.exp(s - top) for s in scaled]
    print(f"temp {t:4} naive:  {status}")
    print(f"temp {t:4} stable: ok (max exp {max(safe):.1f})")
