# grad_cliff.py
import struct

def bf16(x):                   # top 16 bits of float32
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", u))[0]

def f16(x):                    # float16 (inf past 65,504)
    if abs(x) >= 65520.0:
        return float("inf") if x > 0 else float("-inf")
    return struct.unpack("<e", struct.pack("<e", x))[0]

small, big = 0.00000001, 100.0   # tiny update, large value
print(f"tiny update:       float16 {f16(small):<10}"
      f" bfloat16 {bf16(small):.8f}")
print(f"scaled x1,000:     float16 {f16(small * 1000):<10.5f}"
      f" big x1,000 -> {f16(big * 1000)}")
print(f"unscaled bfloat16: tiny {bf16(small):.8f}"
      f"   big {bf16(big):g}")
