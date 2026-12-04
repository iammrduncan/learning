# engine_kv_remap.py
# Inference-engine KV bug vs fix for a looped Transformer:
# decouple physical weight index from logical KV slot.
import math


def kv_slot(phys, p, pre=6, core=12, passes=3):
    if phys < pre:
        return phys
    if phys < pre + core:
        return pre + p * core + (phys - pre)
    return pre + passes * core + (phys - pre - core)


def attend(q, kv):
    w = [math.exp(q * k) for k, _ in kv]
    return sum(wi * v for wi, (_, v) in zip(w, kv)) / sum(w)


# 1. Inkling 2 Mini remap: 24 phys weights -> 48 KV slots
s6 = [kv_slot(6, p) for p in range(3)]
s17 = [kv_slot(17, p) for p in range(3)]
coda_last = kv_slot(23, 0)
print(f"24 phys weights -> 48 KV slots (23->{coda_last})")
print(f"phys  6 -> slots {s6} (W[6] reused 3x)")
print(f"phys 17 -> slots {s17} (W[17] reused 3x)")

# 2. Worked 2-token, 2-pass trace at physical core layer 6
# tok 0: P1 writes (K=1, V=10), P2 writes (K=9, V=90)
# tok 1: P1 has Q=1, (K=1, V=20); true out = 0.5*(10+20)=15
bug = {6: {}}
bug[6][0] = (1, 10)   # tok 0, pass 1
bug[6][0] = (9, 90)   # tok 0, pass 2 OVERWRITES pass 1!
bug[6][1] = (1, 20)   # tok 1, pass 1
o_bug = attend(1, [bug[6][0], bug[6][1]])

fix = {kv_slot(6, 0): {}, kv_slot(6, 1): {}}
fix[kv_slot(6, 0)][0] = (1, 10)  # slot  6: tok 0 pass 1
fix[kv_slot(6, 1)][0] = (9, 90)  # slot 18: tok 0 pass 2
fix[kv_slot(6, 0)][1] = (1, 20)  # slot  6: tok 1 pass 1
o_fix = attend(1, [fix[6][0], fix[6][1]])

# 3. Hybrid GLM-5.4 mode: read-only P1 global + 128 ring
glob, ring, CAP = {6: {}}, [None] * 128, 128
glob[6][0] = (1, 10)        # tok 0 P1 -> global slot 6
ring[0 % CAP] = (9, 90)     # tok 0 P2 -> local ring only
glob[6][1] = (1, 20)        # tok 1 P1 -> global slot 6
o_hyb = attend(1, [glob[6][0], glob[6][1]])

e_bug, e_fix = o_bug - 15.0, abs(o_fix - 15.0)
print(f"buggy  kv[6]  : {o_bug:5.2f} (err {e_bug:+6.2f})")
print(f"fixed  kv[6]  : {o_fix:5.2f} (err {e_fix:6.2f})")
print(f"hybrid g+ring : {o_hyb:5.2f} (extra=0, ring={CAP})")
