# kv_compare.py
# Exact BF16 KV math: Inkling 2 Mini (5:1 SWA) vs GLM-5.4.
BPV = 2                        # 2 bytes per bfloat16 number
PER_L = 2 * 8 * 128 * BPV      # K+V, 8 KV heads, 128 dim
GIB = 1024 ** 3

# Inkling 2 Mini: 24 phys -> 6 + 12*3 + 6 = 48 logical
# Full attn at layers 5, 11, 17, 23 -> 8 full + 40 SWA-1024
swa_cap = 40 * 1024 * PER_L    # 160 MiB fixed SWA cap

for tag, ctx in (("32K", 32_768), ("128K", 131_072),
                 ("1M", 1_048_576)):
    act = (8 * ctx * PER_L + swa_cap) / GIB
    nol = (4 * ctx * PER_L + 20 * 1024 * PER_L) / GIB
    all48 = (48 * ctx * PER_L) / GIB
    print(f"Inkling @{tag:<4}: {act:5.2f} GiB"
          f" (no-loop {nol:5.2f}, all-48 {all48:6.2f})")

# GLM-5.4: 78 phys -> 26 + 28*2 + 24 = 106 logical passes
# Pass 2 reuses Pass-1 sparse KV + 128-tok local window
pct = 100.0 * 128 / 1_000_000
print(f"GLM-5.4: 78 -> 106 layers; pass-2 = {pct:.4f}% of 1M")
