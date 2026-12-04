# text_vs_meaning.py
notes = [
    "see a physician today",
    "the doctor is in",
    "he doctored the photos",
]
for line in notes:
    print(f"{str('doctor' in line):5}  {line}")


def matching_spots(a, b):
    return sum(x == y for x, y in zip(a, b))


for a, b in (("big", "bag"), ("big", "large"),
             ("doctor", "doctrine"), ("doctor", "physician")):
    hits = matching_spots(a, b)
    print(f"{a} vs {b}: {hits} matching letters")
