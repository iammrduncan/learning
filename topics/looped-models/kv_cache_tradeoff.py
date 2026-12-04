# kv_cache_tradeoff.py
# Part 1: Live allocated 2-byte buffers (Python array('H') = BF16 element size).
# Part 2: Controlled 24-effective-layer LLM weight, KV, and HBM-bandwidth budget.
# Part 3: Documented Nov-2026 production KV designs (Inkling 2 Mini vs GLM-5.4).
from array import array

BPV = 2  # 2 bytes per value (bfloat16 / float16 storage width)


def alloc_2byte(shape):
    """Allocate a real dense 2-byte numeric buffer and measure exact bytes."""
    n = 1
    for dim in shape:
        n *= dim
    buf = array("H", [0]) * n
    return shape, len(buf) * buf.itemsize


def block_params(d, kv_heads, head_dim, ffn):
    q_o = 2 * d * d
    k_v = 2 * (kv_heads * head_dim) * d
    mlp = 3 * d * ffn  # SwiGLU: gate, up, down
    norms = 2 * d
    return q_o + k_v + mlp + norms


print("=== PART 1: LIVE ALLOCATED 2-BYTE BUFFERS (24 eff layers) ===")
sd, skv, shd, sff, sseq = 64, 2, 16, 160, 128
s_blk = block_params(sd, skv, shd, sff)
act_shape, act_bytes = alloc_2byte((1, sseq, sd))
print(f"activation stream {act_shape}: {act_bytes:,} B (reused across loops)")
for label, uniq_blk, kv_slots in [
    ("Stacked 24x1",           24, 24),
    ("Looped 6x4 (per-loop)",   6, 24),
    ("Looped 6x4 (shared KV)",  6,  6),
    ("Hybrid 2+4x5+2 (shared)", 8,  8),
]:
    w_shape, w_bytes = alloc_2byte((uniq_blk, s_blk))
    kv_shape, kv_bytes = alloc_2byte((kv_slots, 2, skv, sseq, shd))
    print(f"{label:<24} | W {str(w_shape):<11} {w_bytes:>9,} B"
          f" | KV {str(kv_shape):<18} {kv_bytes:>8,} B")

print("\n=== PART 2: 24-EFF-LAYER LLM BUDGET (d=2048, BF16, 32K ctx) ===")
D, KV_H, HD, FFN, VOCAB = 2048, 8, 64, 5504, 65536
BLK_P = block_params(D, KV_H, HD, FFN)
EMB_P = VOCAB * D + D  # tied embed/output table + final norm
MB = 1_000_000

hdr = f"{'Design':<26} {'Weights':>8} {'KV@4K':>8} {'KV@32K':>8} {'Tot@32K':>8} {'HBM/tok':>8}"
print(hdr)
print("-" * len(hdr))
for name, non_loop, core, loops, kv_slots in [
    ("Stacked 24x1 (24 uniq)",    24,  0, 1, 24),
    ("Looped-A 6x4 (per-loop)",    0,  6, 4, 24),
    ("Looped-B 6x4 (shared KV)",   0,  6, 4,  6),
    ("Looped-C 2+4x5+2 (shared)",  4,  4, 5,  8),
]:
    uniq = non_loop + core
    w_mb = (EMB_P + uniq * BLK_P) * BPV / MB
    kv_4k = kv_slots * 2 * KV_H * HD * 4096 * BPV / MB
    kv_32k = kv_slots * 2 * KV_H * HD * 32768 * BPV / MB
    tot_32k = w_mb + kv_32k
    eff_layers = non_loop + core * loops
    # Single-token decode HBM traffic when core exceeds on-chip SRAM:
    hbm_tok = (EMB_P + eff_layers * BLK_P) * BPV / MB
    print(f"{name:<26} {w_mb:>6.1f}MB {kv_4k:>6.1f}MB"
          f" {kv_32k:>6.1f}MB {tot_32k:>6.1f}MB {hbm_tok:>6.1f}MB")

core_mb = 6 * BLK_P * BPV / MB
print(f"1 unique block = {BLK_P:,} params ({BLK_P * BPV / MB:.2f} MB BF16)")
print(f"6-block core = {core_mb:.1f} MB -> SRAM-resident HBM/tok = {(EMB_P + 6 * BLK_P) * BPV / MB:.1f} MB")
print(f"1-token decode residual vector = {D * BPV:,} B (constant across loops)")

print("\n=== PART 3: INKLING 2 MINI vs GLM-5.4 KV-CACHE ARITHMETIC ===")
# Inkling 2 Mini (documented config.json): 24 phys -> 6 + 12*3 + 6 = 48 logical
# 8 KV heads x 128 head_dim x 2 (K,V) x 2 B (BF16) = 4,096 B (4 KiB)/layer/tok
# 5:1 SWA-1024 to full attn (layers 5,11,17,23) -> 8 full + 40 SWA logical visits
KIB, MIB, GIB = 1024, 1024**2, 1024**3
ink_per_layer_tok = 2 * 8 * 128 * BPV  # 4,096 B
ink_full_logical = 1 + 2 * 3 + 1       # layers 5 (1x), 11 (3x), 17 (3x), 23 (1x) = 8
ink_swa_logical = 5 + 10 * 3 + 5       # 40 SWA-1024 visits
ink_swa_cap = ink_swa_logical * 1024 * ink_per_layer_tok  # 160 MiB
print(f"Inkling 2 Mini: {ink_full_logical} full + {ink_swa_logical} SWA-1024 = {ink_full_logical + ink_swa_logical} logical visits")
print(f"  growth = {ink_full_logical * ink_per_layer_tok // KIB} KiB/tok | SWA cap = {ink_swa_cap // MIB} MiB")
for label, ctx in (("32K", 32_768), ("128K", 131_072), ("1M", 1_048_576)):
    bf16_gib = (ink_full_logical * ctx * ink_per_layer_tok + ink_swa_cap) / GIB
    all_full_gib = (48 * ctx * ink_per_layer_tok) / GIB
    noloop_gib = (4 * ctx * ink_per_layer_tok + 20 * 1024 * ink_per_layer_tok) / GIB
    print(f"  @{label:<4} ({ctx:>9,} tok): actual {bf16_gib:5.2f} GiB | no-loop {noloop_gib:5.2f} GiB | all-48-full {all_full_gib:6.2f} GiB")

# GLM-5.4 (documented z.ai/blog/glm-5.4 + GLM-5 78-layer base):
# 26 prelude + 28 core x 2 + 24 coda = 106 logical passes
# Pass 2 reuses Pass 1 sparse global KV + sparse indices + adds 128-tok local window
glm_phys = 26 + 28 + 24
glm_log = 26 + 28 * 2 + 24
pct_dec = 100.0 * 128 / 1_000_000
pct_bin = 100.0 * 128 / 1_048_576
print(f"GLM-5.4: {glm_phys} phys -> {glm_log} logical (+{100*(glm_log-glm_phys)/glm_phys:.1f}% depth)")
print(f"  Pass-2 extra KV window: 128 tokens = {pct_dec:.4f}% of 1,000,000 ({pct_bin:.4f}% of 1M binary)")
