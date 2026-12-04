# cache_size.py
# Exact LFM2.5-230M cache counts from config.json dimensions.
ATTN_BLOCKS, KV_HEADS, HEAD_DIM = 6, 8, 64
CONV_BLOCKS, WIDTH, CONV_WINDOW = 8, 1024, 3
BYTES_PER_VALUE = 2               # two-byte bfloat16

attn_per_token = ATTN_BLOCKS * 2 * KV_HEADS * HEAD_DIM  # keys + values
conv_total = CONV_BLOCKS * WIDTH * CONV_WINDOW

print(f"attention per token: {attn_per_token:,} numbers"
      f" ({attn_per_token * BYTES_PER_VALUE:,} bytes)")
print(f"conv fixed total:    {conv_total:,} numbers"
      f" ({conv_total * BYTES_PER_VALUE:,} bytes)")
for tokens in (28, 10_000):
    attn = attn_per_token * tokens
    total = attn + conv_total
    print(f"at {tokens:>6,} tokens: attn {attn:>10,}"
          f"  conv {conv_total:>6,}  total {total:>10,}")
