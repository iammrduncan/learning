# tokens.py
VOCAB = {"<start>": 1, "The": 2, " cap": 3, " capital": 4,
         " of": 5, " France": 6, " is": 7, " Paris": 8,
         "ian": 9}


def tokenize(text):
    pieces = ["<start>"]               # added, never typed
    while text:
        piece = max((p for p in VOCAB if text.startswith(p)),
                    key=len)           # longest piece that fits
        pieces.append(piece)
        text = text[len(piece):]
    return pieces, [VOCAB[p] for p in pieces]


for text in ("The capital of France is", " Parisian"):
    pieces, ids = tokenize(text)
    print(pieces)
    print(ids)
