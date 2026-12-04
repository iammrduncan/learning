# verify_counts.py
# Arithmetic checks on carried-forward LFM2.5-230M counts.
hidden = 1024
inner = 2560
vocab = 65536
n_conv = 8
n_attn = 6
n_blocks = n_conv + n_attn

ff = n_blocks * 3 * (inner * hidden)
emb = vocab * hidden
conv = n_conv * (hidden * 3 + (3 * hidden) * hidden + hidden * hidden)
attn = n_attn * (hidden * hidden + 2 * (512 * hidden) + hidden * hidden)
norms = (n_blocks * 2 * hidden) + (n_attn * 2 * 64) + hidden
total = ff + emb + conv + attn + norms
state_dict_sum = total + emb
tensors = 1 + n_conv * 8 + n_attn * 11 + 1

per_token_act = (
    hidden + n_conv * 12288 + n_attn * 12800 + hidden + vocab
)

print(f"feed-forward: {ff:>12,} ({100 * ff / total:4.1f}%)")
print(f"shared table: {emb:>12,} ({100 * emb / total:4.1f}%)")
print(f"conv mixers:  {conv:>12,} ({100 * conv / total:4.1f}%)")
print(f"attn mixers:  {attn:>12,} ({100 * attn / total:4.1f}%)")
print(f"norms:        {norms:>12,} ({100 * norms / total:4.1f}%)")
print(f"total params: {total:>12,}")
print(f"state_dict:   {state_dict_sum:>12,} (diff {state_dict_sum - total:,})")
print(f"tensors:      {tensors} (state_dict keys: {tensors + 1})")
print(f"act / token:  {per_token_act:,}")
print(f"act   6 IDs:  {per_token_act * 6:>12,}")
print(f"act 352 IDs:  {per_token_act * 352:>12,}")
