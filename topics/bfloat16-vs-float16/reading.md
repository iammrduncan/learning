# bfloat16 vs. float16

> **Topic:** bfloat16 vs. float16  
> **Web page:** https://hackersintheloop.org/learn/topics/bfloat16-vs-float16/  
> **Quick study notes:** [notes.md](notes.md)  
> **Runnable code & quickstart:** [README.md](README.md)  
> **Printable PDF:** [bfloat16-vs-float16.pdf](bfloat16-vs-float16.pdf)  
> **Watch full lesson:** https://www.youtube.com/watch?v=oVCFoFab_FM  
> **Watch In Code companion:** https://www.youtube.com/watch?v=i3Dg3yAOHzk  
> **Discord community:** https://discord.gg/3Qs2uejUf9

Most modern AI models store their learned numbers using **floating point**: storing a number as a few significant digits plus where the decimal point goes. Tiny and huge numbers keep the same number of digits.

Two widespread formats both pack every number into two bytes, about 459 MB for LiquidAI's 230-million-parameter LFM2.5-230M. **bfloat16** is a two-byte floating-point format that keeps about three significant digits. **float16** is another two-byte floating-point format that keeps about four significant digits, but stops at 65,504.

On a direct accuracy test, float16 looks like the clear winner. We ran 21 prompts (16 chat questions and 5 plain continuations) on a laptop CPU and compared both two-byte formats against precise four-byte **float32**: a four-byte floating-point format that keeps about seven significant digits.

| Two-byte format | Model file size | Replies matching 4-byte float32 (21 prompts) |
|---|---|---|
| bfloat16 | 459 MB | 15 of 21 |
| float16 | 459 MB | 21 of 21 |

Same 459 MB footprint, eight times finer steps, and a perfect 21 out of 21 match on our prompts (avoiding bfloat16's rounding tie on "Name three colors."). If float16 matches four-byte replies better at the exact same size, why do modern AI models ship in bfloat16 instead?

This guide answers that paradox without requiring any programming background. First, how both formats divide the same two-byte budget between precision and reach. Next, what happens past float16's ceiling and floor on real model numbers. Then, the training trap that made bfloat16 the modern default. If you want to inspect raw bits in memory, read the optional **In code** section at the end.

## What you will be able to do

1. State the two-byte paradox: float16 and bfloat16 take the exact same storage (459 MB for LFM2.5-230M), yet float16 has eight times finer steps and matched four-byte float32 on 21 of 21 prompts against bfloat16's 15 of 21.
2. Explain how two bytes divide between significant digits and reach: float16 keeps about four significant digits and stops at 65,504, while bfloat16 keeps about three digits and reaches a 39-digit number, nearly matching float32's reach.
3. Trace both cliffs of float16: past 65,504 numbers silently become infinity and nothing warns you; below about 0.00000006 nonzero numbers underflow to zero, erasing 221 of LFM2.5-230M's weights.
4. Explain why bfloat16 won modern AI training: tiny training gradients fall below float16's floor and require loss scaling against its 65,504 ceiling, while bfloat16 reaches nearly as far as float32 directly and models ship in the format they trained in.
5. (In code) Unpack a 16-bit bfloat16 weight into sign, exponent, and fraction, verify it is the exact top half of a 32-bit float32, and derive float16's finer step and ceiling from its bit split.

## Digits against reach

Both formats have the exact same two-byte storage budget per number. Every floating-point format divides that fixed budget between two jobs: how many **significant digits** to keep (the digits of a number from its first nonzero digit on; kept to three significant digits, 21.0286 is 21.0), and how far the decimal point can slide.

A **step** is the gap between a value a format can hold and the next one up. The **range** is how far a format reaches: its largest value, and its smallest above zero. Spending more of the budget on digits shrinks the step, leaving less room to move the decimal point and shrinking the range.

| Property | float16 (2 bytes) | bfloat16 (2 bytes) |
|---|---|---|
| Significant digits kept | about 4 | about 3 |
| Step near 1 | 1/1,024 | 1/128 |
| Largest value | 65,504 | about 3.4 × 10^38 (a 39-digit number) |
| Smallest value above zero | about 0.00000006 | far below a billionth |

Compare how both formats store two plain numbers: Paris's precise score (21.0286) and 70,000.

- For 21.0286, float16's finer steps hold 21.03125 (within three thousandths of exact), while bfloat16 rounds to 21.0.
- For 70,000, bfloat16 rounds cleanly to 70,144. float16 stops at 65,504, so it cannot hold 70,000 at all.

Even at the exact same file size, two bytes force a sharp trade: finer steps for everyday values, or massive reach at the extremes.

**Check.** What does 100,000 become in float16, and what does it become in bfloat16? In float16 it becomes infinity because 100,000 exceeds 65,504. In bfloat16 it rounds to 99,840, the nearest stored value.

### In code: storing 21.0286 and 70,000 in both formats

```python
# two16.py
import torch

for x in (21.0286, 70000.0):
    t = torch.tensor(x)        # a precise number first
    print(f"{x:>8}:  bfloat16 {t.bfloat16().item():<9}"
          f" float16 {t.half().item()}")
```

```text
$ python3 two16.py
 21.0286:  bfloat16 21.0      float16 21.03125
 70000.0:  bfloat16 70144.0   float16 inf
```

## Too big and too small

float16 puts a cliff at both ends of its narrow range.

Past the top ceiling of 65,504, a number turns into **infinity**: the value a floating-point number becomes when it is too big for its format. Code prints it as inf. Nothing warns you when that happens during model execution. No alert fires; the number is quietly replaced with infinity, and downstream sums involving infinity can turn into invalid results.

Does LFM2.5-230M ever get close to that ceiling while answering prompts? We loaded the full model in float16 and watched the largest numbers passing through it:

| Check on LFM2.5-230M running in float16 | Observed result |
|---|---|
| Largest number after any block on "The capital of France is" | 25.328125 |
| Largest number into or out of any block or linear layer across 12 prompts | 92.2 |
| float16 ceiling | 65,504 |
| Scores becoming infinity or invalid | 0 |
| Top next word on "The capital of France is" | ` Paris` (95.4%) |

Across 12 prompts, including long repeated text and strings of punctuation, the running model stayed below 93, nowhere near 65,504.

The bottom cliff is where float16 actually touches LFM2.5-230M. **Underflow** is a nonzero number too small for its format, so it becomes zero. float16's smallest value above zero is about 0.00000006 (less than a ten-millionth), and numbers below about 0.000061 already lose digits of precision as float16 runs out of room near zero.

We checked all 229,693,184 of the model's **parameters** (the model's learned numbers, also called weights; training sets them and running the model only reads them) by converting them from bfloat16 to float16 and to float32:

| Conversion of all 229,693,184 stored weights | Weights changed | Nonzero weights wiped to 0 |
|---|---|---|
| To four-byte float32 | 0 | 0 |
| To two-byte float16 | 41,583 | 221 |

All 41,583 weights that changed in float16 lie in the cramped bottom tail below 0.000061, and 221 nonzero weights underflowed straight to 0, including the model's smallest weight (less than a billionth). None changed in float32 because every bfloat16 value is already an exact float32 value.

Yet on our 21 inference prompts, those 221 zeroed weights did not alter a single reply: float16 still matched float32 on 21 out of 21. So running a finished model does not explain why bfloat16 won.

**Check.** float16's smallest value above zero is about 0.00000006. What happens to 0.00000001 stored in float16? It underflows to 0.

### In code: checking activations and stored weights in float16

```python
# tiny.py
import struct
def f16(x):                    # store as float16, read it back
    return struct.unpack("<e", struct.pack("<e", x))[0]
x = 1.0
while f16(x) != 0:             # halve until float16 holds 0
    last, x = f16(x), x / 2
print("smallest float16 above 0:", last)
print("0.00000001 as float16:   ", f16(0.00000001))
```

```text
$ python3 tiny.py
smallest float16 above 0: 5.960464477539063e-08
0.00000001 as float16:    0.0
```

```python
# run16.py
import torch
from transformers import AutoModelForCausalLM
from load import tok, REPO, REV
torch.set_grad_enabled(False)  # we only read

m16 = AutoModelForCausalLM.from_pretrained(
    REPO, revision=REV, dtype=torch.float16).eval()  # float16
big = []                       # largest number after each block
for block in m16.model.layers:
    block.register_forward_hook(
        lambda m, inp, out: big.append(float(out.abs().max())))
P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
logits = m16(ids).logits[0, -1]
p = torch.softmax(logits.float(), -1)
print("largest number after any block:", max(big))
print("float16 holds up to:           ",
      torch.finfo(torch.float16).max)
print("any inf or NaN in the scores:",
      bool((~logits.isfinite()).any()))
top = tok.decode([int(p.argmax())])
print(f"top word: {top!r} {float(p.max()):.1%}")
```

```text
$ python3 run16.py
largest number after any block: 25.328125
float16 holds up to:            65504.0
any inf or NaN in the scores: False
top word: ' Paris' 95.4%
```

```python
# tiny16.py
import torch
from load import model

w = torch.cat([p.flatten() for p in model.parameters()])
w16 = w.half()                 # every weight stored as float16
changed = int((w16.float() != w.float()).sum())
zeroed = int(((w16 == 0) & (w != 0)).sum())
to32 = int((w.float().bfloat16() != w).sum())
print(f"weights:              {len(w):,}")
print(f"change in float16:    {changed:,}")
print(f"become 0 in float16:  {zeroed:,}")
print(f"change in float32:    {to32:,}")
s = w.abs().min()
print(f"smallest weight {s.item():.3g},"
      f" as float16: {s.half().item()}")
```

```text
$ python3 tiny16.py
weights:              229,693,184
change in float16:    41,583
become 0 in float16:  221
change in float32:    0
smallest weight 2.67e-10, as float16: 0.0
```

## Why modern models ship in bfloat16

Answering prompts is only half of a model's lifecycle. Before a model can reply to anything, it must be trained, nudging all 230 million weights step by step using **gradients**: small adjustment numbers computed during training that tell each weight which way to move.

Finished weights tend to sit in a calm middle band (mostly between 0.001 and 100 on LFM2.5-230M). Training gradients are far harsher. Many useful gradients are much smaller than the weights themselves, dropping well below float16's floor of 0.00000006. When a gradient underflows to zero, that weight receives no update and stops learning.

Engineers training in float16 work around underflow with **loss scaling**: multiplying tiny training updates up so they survive float16's floor, then dividing them back down before updating weights. Yet multiplying values up creates the opposite danger against float16's 65,504 ceiling.

Look at two concrete numbers side by side: a tiny update of 0.00000001 and a larger value of 100.

| Scenario | float16 | bfloat16 |
|---|---|---|
| Raw tiny update (0.00000001) | 0.0 (underflow) | 0.00000001 (intact) |
| Scaled × 1,000: tiny update | 0.00001 (rescued) | scaling not needed |
| Scaled × 1,000: large value (100) | infinity (overflow past 65,504) | 100 unscaled (intact) |

Training in float16 turns into a balancing act: pick too small a scale and tiny gradients vanish to zero; pick too large a scale and large values explode into infinity, forcing the trainer to throw away the step and adjust the scale dynamically.

That exact training friction is why Google designed bfloat16 for its Cloud TPUs (Tensor Processing Units, Google's custom AI chips). In Google's 2019 design report, engineers Wang and Kanwar explain that bfloat16 keeps the dynamic range of four-byte float32 so training drops straight in without the loss-scaling workarounds float16 typically requires. A 2019 training study by Kalamkar and colleagues similarly reported matching four-byte float32 training results in bfloat16 without changing training settings.

LiquidAI does not publish its internal reason for choosing bfloat16 in LFM2.5-230M's config. Across modern AI, however, the practical rule is simple: teams train large models in bfloat16 so training stays stable without loss scaling, and then ship the finished weights in the exact format they trained in. float16 remains useful for inference-only deployments where numbers stay safely inside its narrow window; bfloat16 won the default spot because training needs reach more than an extra digit of precision.

**Check.** Why does scaling training updates up by 1,000 fix one float16 problem while creating another? Scaling lifts tiny gradients above float16's floor (~0.00000006) so they stop underflowing to zero, yet multiplying larger values by 1,000 can push them past float16's 65,504 ceiling into infinity.

### In code: reproducing the float16 loss-scaling cliff

`grad_cliff.py` uses Python's standard `struct` module (matching PyTorch's float16 and bfloat16 rounding rules) to test a tiny update and a larger value under × 1,000 scaling:

```python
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
```

```text
$ python3 grad_cliff.py
tiny update:       float16 0.0        bfloat16 0.00000001
scaled x1,000:     float16 0.00001    big x1,000 -> inf
unscaled bfloat16: tiny 0.00000001   big 100
```

## In code: unpacking the 16 bits of bfloat16 and float16

Everything above works without inspecting bits. This optional programmer section opens one stored weight in memory and shows directly why bfloat16 matches float32's reach while float16 has finer steps.

`bits16.py` grabs the first learned weight in Paris's row of the embedding table (`model.model.embed_tokens.weight[5242, 0]`), views its raw two bytes as an unsigned 16-bit integer to print the binary pattern, and converts the same weight to 32-bit float32 right beside it:

```python
# bits16.py
import torch
from load import model

v = model.model.embed_tokens.weight[5242, 0]  # Paris's first
b16 = f"{v.view(torch.uint16).item():016b}"   # its 16 bits
b32 = f"{v.float().view(torch.uint32).item():032b}"  # float32
print("value:   ", v.item())
print("bfloat16:", b16)
print("float32: ", b32[:16], b32[16:])
```

```text
$ python3 bits16.py
value:    -0.031494140625
bfloat16: 1011110100000001
float32:  1011110100000001 0000000000000000
```

The float32 value is those exact 16 bits followed by 16 zeros. bfloat16 is the top half of a float32: casting up appends 16 zeros; casting down rounds off the bottom 16 fraction bits. Only values at the very top of float32's range (above `3.39 × 10^38`) round up into infinity.

`bits.py` slices `1011110100000001` into its three floating-point fields and reconstructs `-0.031494140625` in plain Python:

```python
# bits.py
b = "1011110100000001"         # one bfloat16 number's 16 bits
sign, exponent, fraction = b[0], b[1:9], b[9:]
power = int(exponent, 2) - 127         # where the point goes
digits = 1 + int(fraction, 2) / 128    # 1, then 7 bits after
value = (-1 if sign == "1" else 1) * digits * 2.0 ** power
print("sign", sign, " exponent", exponent,
      " fraction", fraction)
word = "minus" if sign == "1" else "plus"
print(word, digits, "times 2 to the", power)
print("=", value)
```

```text
$ python3 bits.py
sign 1  exponent 01111010  fraction 0000001
minus 1.0078125 times 2 to the -5
= -0.031494140625
```

Every floating-point number packs three fields. The **sign** is the first bit of a floating-point number: 0 for plus, 1 for minus. Here `1` means minus. The **exponent** holds the bits that say where the point goes: which power of two the digits are multiplied by. Here `01111010` equals 122; subtracting 127 leaves `-5`, halving the number five times (`1/32`), because subtracting 127 lets eight bits represent negative powers as well as positive ones. The **fraction** holds the bits for the significant digits after the leading 1, which is not stored because every nonzero binary number starts with 1. Here `0000001` counts 128ths, giving `1 + 1/128 = 1.0078125`, and multiplying `-1.0078125 × (1/32)` reproduces `-0.031494140625`.

`split.py` derives both formats' step near 1 and ceiling straight from their bit splits (`1+5+10` for float16 against `1+8+7` for bfloat16):

```python
# split.py
print(f"{'':9}{'bits':8}{'step near 1':13}largest")
for name, e, f in [("float16", 5, 10), ("bfloat16", 8, 7)]:
    step = f"1/{2 ** f}"       # the gap just above 1
    top = 2 ** (e - 1) - 1     # the biggest power of 2 it uses
    largest = (2 - 2.0 ** -f) * 2.0 ** top
    print(f"{name:9}{f'1+{e}+{f}':8}{step:13}{largest:.6g}")
```

```text
$ python3 split.py
         bits    step near 1  largest
float16  1+5+10  1/1024       65504
bfloat16 1+8+7   1/128        3.38953e+38
```

Moving three bits from the fraction to the exponent changes everything: float16's 10 fraction bits buy steps eight times finer (`1/1,024` vs. `1/128`), while bfloat16's 8 exponent bits buy thirty-four extra orders of magnitude of reach (`3.39 × 10^38` vs. `65,504`).

**Check.** What value do the bfloat16 bits `0 10000000 0000000` hold? `2.0`. Sign `0` is positive, exponent `10000000` is 128 (128 - 127 = 1, so `2^1 = 2`), and fraction `0000000` gives `1 + 0 = 1.0`.

## Put it together

Why do modern AI models use bfloat16 when same-size float16 matched four-byte float32 on all 21 of our test prompts? Because both formats split the exact same 16 bits in opposite directions. float16 spends its budget on digits (~4 significant digits, steps eight times finer), leaving a narrow range that tops out at 65,504 (silently turning larger values into infinity) and bottoms out near 0.00000006 (turning 221 of LFM2.5-230M's weights into zero). Finished inference often fits inside that window, yet training gradients regularly fall below float16's floor, forcing loss scaling that risks blowing past 65,504. bfloat16 keeps about three significant digits and inherits four-byte float32's massive 39-digit reach directly, letting teams train without loss scaling and ship models in the format they trained in.

If two bytes already trade digits against reach, what happens when you shrink all the way down to one byte or half a byte per weight? See **Size vs. Accuracy** to trace the file down to 230 MB and see why grouped quantization takes over below two bytes.

## Further reading

- Shibo Wang and Pankaj Kanwar, "BFloat16: The secret to high performance on Cloud TPUs", Google Cloud blog, 2019.
- Kalamkar et al., "A Study of BFLOAT16 for Deep Learning Training", arXiv:1905.12322, 2019.
- IEEE 754-2019, *IEEE Standard for Floating-Point Arithmetic* (binary16 and binary32).
- Python documentation: `struct` library (`e` format for IEEE 754 binary16).

## Revision history

| Revision | Date | Change | Reason |
|---|---|---|---|
| 1.0.0 | 2026-11-29 | Spun out standalone Voice 0.5.0 Topic `T-bfloat16-vs-float16` from B1C04 3.0.2 (M07, M08, M10); moved all PyTorch/`struct` listings to **In code** sections; resolved the training rationale with `grad_cliff.py` and Google/Kalamkar attribution; removed raw scientific notation and bit-split leaks from main path. | Phase 2b Model A+ topic split (#10, #11, #16). |
| 1.0.1 | 2026-11-29 | Expanded "Cloud TPUs" on first use, removed reader persona in opening, and aligned "nearly matching float32's reach" wording. | Cold review #35 (M2, M4, L1). |
