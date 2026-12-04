# roundcheck.py (research only): the plain-Python roundings used by the small scripts, checked against torch
import random, struct, sys, torch
def bf16_plain(x):             # total.py's rule: keep 8 significant bits, ties to even
    if x == 0: return 0.0
    power = 0
    while abs(x) >= 2.0 ** (power + 1): power += 1
    while abs(x) < 2.0 ** power: power -= 1
    step = 2.0 ** (power - 7)
    return round(x / step) * step
def bf16_struct(x):            # top two bytes of a float32, rounded to nearest even
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", u))[0]
def f16_struct(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]
random.seed(0)
xs = [random.uniform(-1000, 1000) for _ in range(5000)] + [random.uniform(-1, 1) for _ in range(5000)] \
   + [i + 0.5 for i in range(256, 2048)] + [float(i) for i in range(0, 5000)] + [21.0286, 257.0, 70144.0, 1e-8, 2.673914423212409e-10]
t = torch.tensor(xs, dtype=torch.float64)
ref_bf = t.float().bfloat16().double().tolist()   # float64 -> float32 -> bf16 (each step nearest-even)
ref_bf_direct = t.bfloat16().double().tolist()
ref_f16 = t.half().double().tolist()
a = sum(bf16_plain(x) == r for x, r in zip(xs, ref_bf_direct))
b = sum(bf16_struct(x) == r for x, r in zip(xs, ref_bf))
c = sum(f16_struct(x) == r for x, r in zip(xs, ref_f16) if abs(x) < 65504)
n16 = sum(abs(x) < 65504 for x in xs)
print("values tested:", len(xs))
print("plain 8-bit rule == torch bfloat16:", a, "of", len(xs))
print("struct top-two-bytes == torch bfloat16 (via float32):", b, "of", len(xs))
print("struct 'e' == torch float16 (|x| < 65504):", c, "of", n16)
print("direct vs via-float32 bf16 differ on", sum(p != q for p, q in zip(ref_bf, ref_bf_direct)), "values")
# distinct values in two bytes
pats = torch.arange(65536, dtype=torch.int32).to(torch.uint16)
for name, dt in (("bfloat16", torch.bfloat16), ("float16", torch.float16)):
    v = pats.view(dt).float()
    fin = v.isfinite(); 
    print(f"{name}: patterns 65536, NaN {int(v.isnan().sum())}, inf {int(v.isinf().sum())}, finite {int(fin.sum())}, distinct finite values {len(set(v[fin].tolist()))}")
print("torch.finfo bf16:", torch.finfo(torch.bfloat16))
print("torch.finfo f16:", torch.finfo(torch.float16))
print("Python float: mant_dig", sys.float_info.mant_dig, " max", sys.float_info.max, " bytes", struct.calcsize("d"))
