# block_reach.py
tokens = ["The", "capital", "of", "France", "is"]

print("pos token    conv (self + 2)         attention (all)")
for i, tok in enumerate(tokens):
    conv_seen = tokens[max(0, i - 2):i + 1]
    attn_seen = tokens[:i + 1]
    print(f"{i:>2}  {tok:<7}  {str(conv_seen):<24} {attn_seen}")

incoming = [1.0, 2.0, -1.0]
update = [0.2, -0.5, 0.4]
after = [round(a + b, 1) for a, b in zip(incoming, update)]
print("residual:", incoming, "+", update, "->", after)
