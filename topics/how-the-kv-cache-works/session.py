# session.py
capitals = {"France": "Paris", "Spain": "Madrid"}

def model(words):                 # reads every word it is given
    for w in words:
        if w in capitals:
            return capitals[w]

caches = {}                       # kept between requests
def serve(key, words):
    earlier = caches.setdefault(key, words[:-1])
    return model(earlier + words[-1:])   # cache + last word

fr = "The capital of France is".split()
es = "The capital of Spain is".split()
print("keyed by length:      ",
      serve(len(fr), fr), serve(len(es), es))
caches.clear()
print("keyed by conversation:",
      serve("chat 1", fr), serve("chat 2", es))
