# Size vs. Accuracy

> **Topic:** Size vs. Accuracy  
> **Web page:** https://hackersintheloop.org/learn/topics/size-vs-accuracy/  
> **Quick study notes:** [notes.md](notes.md)  
> **Runnable code & quickstart:** [README.md](README.md)  
> **Printable PDF:** [size-vs-accuracy.pdf](size-vs-accuracy.pdf)  
> **Watch full lesson:** https://www.youtube.com/watch?v=pC35mk8Wuqo  
> **Watch In Code companion:** https://www.youtube.com/watch?v=lAnC7XlGjYE  
> **Discord community:** https://discord.gg/3Qs2uejUf9

LiquidAI's LFM2.5-230M holds about 230 million learned numbers, called **parameters**: the model's learned numbers, also called weights. Training sets them. Running the model only reads them. Stored at two bytes each, those numbers fill about 459 megabytes (MB) on disk. Stored at four bytes each, the exact same numbers would take about 919 MB. At one byte each, they would take about 230 MB, a quarter of the four-byte size.

Why not always download the smallest version? Fewer bytes can hold fewer different values. Every number stored in the model has to snap to the nearest value its bytes allow. Shrinking the file increases rounding, and that trade is **size versus accuracy**.

Consider one real score. A **token** is a small piece of text, often a word or part of one, that the model reads and writes one at a time. After reading "The capital of France is", the model gives every possible next token a raw number, called **scores**: the raw numbers the output layer gives every possible next token, also called logits. Worked out precisely, the score for ` Paris` comes to 21.0286. Two bytes cannot hold 21.0286. The nearest value they hold is 21, so 21 is the score the model keeps.

Does rounding that small ever change what the model writes? We ran 21 prompts twice on a laptop CPU, once with four bytes per number and once with two. Fifteen replies came out identical, word for word. In the other six, a single word changed and steered the rest of the reply down a different path. In one of those six, rounding forced three different words into an exact tie.

A **number format** is the rule that says which value each pattern of bits stands for. Code calls it the dtype. LFM2.5-230M ships in a two-byte number format called bfloat16. This guide walks through both sides of the trade without requiring any programming background: how bytes set each number's choices, why even spacing fails, how floating point covers tiny and large numbers, why running totals stay in four bytes, how rounding creates ties, and what actually breaks when you drop naively to one byte. Complete Python and PyTorch scripts sit in optional **In code** subsections at the end of each section.

## What you will be able to do

1. Explain why halving bytes halves a model's file size while collapsing each number's available values far faster (about 4.3 billion at four bytes, at most 65,536 at two bytes, 256 at one byte).
2. Explain why evenly spaced values fail on model weights spanning from less than a billionth to 73, and how floating point solves that spread by keeping about three significant digits in bfloat16.
3. Explain why running totals stay in four-byte float32 and round once at the end, using the 256 + 1 stall and Paris's 19.875 two-byte score.
4. Diagnose how two-byte rounding changes replies: 6 of 474 comparable picks and 6 of 21 replies, including the three-way tie at 21.375 on "Name three colors."
5. Count the model file to the exact byte (459,401,112) and explain why naive one-byte rounding fails across one global scale while grouped quantization preserves accuracy.
6. (In code) Parse a `model.safetensors` binary header with stdlib `struct` and `json`, verify four-byte `float32` accumulation against bfloat16 product rounding, diagnose `argmax` tie-breaking on bfloat16 logits, and implement global versus per-64 grouped symmetric one-byte quantization in plain Python.

## Fewer bytes, fewer values, and why even spacing fails

Cutting a model from two bytes per number down to one byte cuts the file in half. It does not cut each number's choices in half. Removing one byte divides the available patterns by 256.

A **bit** is the smallest thing a computer stores: a 0 or a 1. A **byte** is eight bits. Two bytes are sixteen bits. Each extra bit doubles how many patterns exist: one bit makes 2 patterns (0 and 1), two bits make 4 (00, 01, 10, 11), eight bits make 256, and sixteen bits make 65,536.

| Bytes per number | Bits | Different values, at most |
|---|---|---|
| 1 | 8 | 256 |
| 2 (this model) | 16 | 65,536 |
| 4 | 32 | about 4.3 billion |

Each pattern can stand for one value, and floating-point formats reserve a handful of patterns for special markers such as infinity. Two bytes therefore hold at most 65,536 distinct values. Every one of LFM2.5-230M's 229,693,184 weights uses bfloat16 at two bytes each, picking from that pool of at most 65,536 values.

Sixty-five thousand values still sounds generous until you decide where to place them on the number line. The obvious approach spaces them evenly, a fixed distance apart, like prices counted in cents. A **step** is the gap between a value a format can hold and the next one up. The **range** is how far a format reaches: its largest value, and its smallest above zero. With 65,536 evenly spaced values centered on zero, you get 32,768 steps on the negative side and 32,767 on the positive side.

| Fixed step | Reach on each side | What happens to 12.34 and 92.5 | What happens to 0.000123 |
|---|---|---|---|
| 0.01 (one cent) | about 327.7 | both stored cleanly | wiped to 0 |
| 0.0001 (hundredth of a cent) | about 3.28 | too big to store | kept as 0.0001 |

Even spacing locks you into a rigid trade: shrink the step to preserve small numbers and the range collapses; widen the range to fit big numbers and small numbers vanish to zero.

Real model numbers break every fixed step. Measuring all 229,693,184 stored weights in LFM2.5-230M shows a smallest magnitude of 0.000000000267 (less than a billionth), a typical (median) weight of 0.016, and a largest weight of 3.89. None of the weights is zero, and 96.3 percent lie between 0.001 and 0.1. Meanwhile, the working numbers passing through the model are also kept in two bytes, and on "The capital of France is" the numbers arriving at the final stage reach 73.0.

Testing two fixed steps on the real weights shows the bind directly:

- A step of 0.0001 keeps most tiny weights (0.2 percent become 0), yet stops at 3.277, short of both the largest weight (3.89) and the 73.0 reaching the output layer.
- A step of 0.003 reaches 98.3, clearing 73.0, yet turns 5.4 percent of all learned weights into 0, more than one weight in twenty.

Because almost all weights huddle close to zero while working numbers climb past 70, an evenly spaced grid puts almost all of its 65,536 marks in empty space far above the weights. Two bytes can work only if their values cluster tightly where the model's numbers live.

**Check.** With a fixed step of 0.001, how far do 65,536 evenly spaced values reach on each side of zero? About 32.8, because 32,767 steps of 0.001 equal 32.767.

### In code: counting bit patterns and testing fixed steps

The listings below verify the bit-doubling counts, inspect every weight table's format in LFM2.5-230M, test two fixed steps on four sample numbers, and measure the real weight spread on the France prompt. First, `load.py` loads the pinned model once for all PyTorch scripts in this guide:

```python
# load.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

REPO = "LiquidAI/LFM2.5-230M"
REV = "40cb2ad3b3044d5a41eee083a6103c8b523afa45"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(
    REPO, revision=REV, dtype=torch.bfloat16).eval()
```

```python
# patterns.py
patterns = [""]                # no bits yet: one empty pattern
for n in range(1, 17):         # add one bit at a time
    patterns = [p + b for p in patterns for b in "01"]
    if n == 2:
        print("2 bits:", patterns)
    if n in (2, 8, 16):
        print(f"{n:>2} bits: {len(patterns):>6,} patterns")
print("first:", patterns[0], " last:", patterns[-1])
```

```text
$ python3 patterns.py
2 bits: ['00', '01', '10', '11']
 2 bits:      4 patterns
 8 bits:    256 patterns
16 bits: 65,536 patterns
first: 0000000000000000  last: 1111111111111111
```

```python
# twobytes.py
from load import model

formats = {p.dtype for p in model.parameters()}
count = sum(p.numel() for p in model.parameters())
size = model.lm_head.weight.element_size()  # bytes per number
print("number format of every table:", formats)
print(f"numbers: {count:,}   bytes per number: {size}")
print(f"bytes in all: {count * size:,}")
```

```text
$ python3 twobytes.py
number format of every table: {torch.bfloat16}
numbers: 229,693,184   bytes per number: 2
bytes in all: 459,386,368
```

```python
# cents.py
def store(x, step):            # nearest whole number of steps
    n = round(x / step)
    if not -32768 <= n <= 32767:
        return "too big"       # 16 bits: 65,536 whole numbers
    return f"{n * step:.4g}"
for step in [0.01, 0.0001]:
    lo, hi = -32768 * step, 32767 * step
    print(f"step {step}: from {lo:.6g} to {hi:.6g}")
for x in [12.34, 0.0315, 0.000123, 92.5]:
    print(f"{x:>8}:  step 0.01 -> {store(x, 0.01):<7}"
          f"  step 0.0001 -> {store(x, 0.0001)}")
```

```text
$ python3 cents.py
step 0.01: from -327.68 to 327.67
step 0.0001: from -3.2768 to 3.2767
   12.34:  step 0.01 -> 12.34    step 0.0001 -> too big
  0.0315:  step 0.01 -> 0.03     step 0.0001 -> 0.0315
0.000123:  step 0.01 -> 0        step 0.0001 -> 0.0001
    92.5:  step 0.01 -> 92.5     step 0.0001 -> too big
```

```python
# spread.py
import torch
from load import tok, model
torch.set_grad_enabled(False)  # we only read

w = torch.cat([p.flatten() for p in model.parameters()])
a = w.double().abs()
print(f"weights: smallest {a.min():.12f}")
print(f"         typical  {a.median():.3f},"
      f"  largest {a.max():.2f}")
seen = {}                      # what the output layer receives
model.lm_head.register_forward_hook(
    lambda m, inp, out: seen.update(h=inp[0]))
P = "The capital of France is"
model(tok(P, return_tensors="pt").input_ids)
print("largest number the output layer receives:",
      float(seen["h"].abs().max()))
for step in (0.0001, 0.003):   # one fixed step for all
    zeros = int(((w.double() / step).round() == 0).sum())
    print(f"step {step}: reaches {32767 * step:.4g},"
          f" {zeros / len(w):.1%} of weights become 0")
```

```text
$ python3 spread.py
weights: smallest 0.000000000267
         typical  0.016,  largest 3.89
largest number the output layer receives: 73.0
step 0.0001: reaches 3.277, 0.2% of weights become 0
step 0.003: reaches 98.3, 5.4% of weights become 0
```

## Floating point: three digits everywhere

Instead of locking one step across every scale, the model stores numbers with a moving decimal point. Keep the first few digits of every number and record where the decimal point sits.

The **significant digits** of a number are the digits from its first nonzero digit on. Kept to three significant digits, 21.0286 is 21.0. Take four real numbers pulled from LFM2.5-230M, from its smallest weight up to its total count of learned numbers, and keep three significant digits of each:

| Number from LFM2.5-230M | Three digits kept | Off by |
|---|---|---|
| 0.000000000267391 (smallest weight) | 0.000000000267 | 0.15% |
| 0.031494140625 (Paris's first embedding number) | 0.0315 | 0.02% |
| 21.0286 (Paris's precise score) | 21.0 | 0.14% |
| 229,693,184 (parameter count) | 230,000,000 | 0.13% |

Across nearly eighteen orders of magnitude, every number stays within a fifth of a percent. **Floating point** is storing a number as a few significant digits plus where the decimal point goes. Tiny and huge numbers keep the same number of digits. The digit budget stays constant while the point moves.

The trade is that the step grows with the number. With three decimal digits, adjacent values sit 0.01 apart near 1 (1, 1.01, 1.02), 0.1 apart near 21 (21, 21.1, 21.2), and 10 apart near 1,000 (1000, 1010, 1020). Larger numbers have wider gaps, yet each gap stays roughly the same small percentage of the number itself.

The model's format uses the same idea in binary. **bfloat16** is a two-byte floating-point format. It keeps about three significant digits. Like our three-digit decimal example, its step stretches as numbers grow:

| Region | bfloat16 step |
|---|---|
| Near 1 | 0.0078125 (1/128) |
| Near 21 | 0.125 (1/8) |
| Near 1,000 | 4 |

Between 20 and 22, bfloat16 holds 17 evenly spaced values separated by an eighth: 20, 20.125, 20.25, 20.375, 20.5, 20.625, 20.75, 20.875, 21, 21.125, 21.25, 21.375, 21.5, 21.625, 21.75, 21.875, and 22.

**Rounding** is replacing a number with the nearest value its format can hold. After reading "The capital of France is", Paris's precise score is 21.0286, sitting between 21 and 21.125. Rounding snaps it to the nearer neighbor, 21.0, which is the exact score the model outputs. It is off by 0.0286 (about 0.14 percent), well inside the worst possible gap of half a step (a sixteenth here). That is what two bytes buy in bfloat16: about three significant digits across tiny and huge numbers alike.

**Check.** What does 21.07 become in bfloat16? 21.125. It sits 0.055 away from 21.125 and 0.07 away from 21, so rounding picks 21.125.

### In code: significant digits, bfloat16 steps, and Paris's score

```python
# sig3.py
numbers = [0.000000000267391, 0.031494140625,
           21.0286, 229693184.0]
for x in numbers:
    kept = f"{x:.2e}"          # 3 significant digits, a power
    off = abs(float(kept) - x) / x
    print(f"{x:>16} -> {kept}   off by {off:.2%}")
```

```text
$ python3 sig3.py
     2.67391e-10 -> 2.67e-10   off by 0.15%
  0.031494140625 -> 3.15e-02   off by 0.02%
         21.0286 -> 2.10e+01   off by 0.14%
     229693184.0 -> 2.30e+08   off by 0.13%
```

```python
# steps3.py
def step3(x):                  # gap to the next 3-digit value
    power = int(f"{x:.2e}".split("e")[1])
    return 10.0 ** (power - 2)
for x in [1.0, 21.0, 1000.0]:
    s = step3(x)
    print(f"near {x:g}: {x:g}, {x + s:g}, {x + 2 * s:g}, ..."
          f"  step {s:g}")
```

```text
$ python3 steps3.py
near 1: 1, 1.01, 1.02, ...  step 0.01
near 21: 21, 21.1, 21.2, ...  step 0.1
near 1000: 1000, 1010, 1020, ...  step 10
```

```python
# ruler.py
import torch

def held(lo, hi):              # every bfloat16 value, lo to hi
    tries = torch.linspace(lo, hi, 100001, dtype=torch.float64)
    return tries.bfloat16().unique().tolist()

r = held(20, 22)
print(len(r), "bfloat16 values from 20 to 22:")
for i in range(0, len(r), 6):
    print("  ", "  ".join(f"{v:g}" for v in r[i:i + 6]))
for x in (1, 21, 1000):
    v = held(x, x * 1.05)
    print(f"step near {x}: {v[1] - v[0]:g}")
```

```text
$ python3 ruler.py
17 bfloat16 values from 20 to 22:
   20  20.125  20.25  20.375  20.5  20.625
   20.75  20.875  21  21.125  21.25  21.375
   21.5  21.625  21.75  21.875  22
step near 1: 0.0078125
step near 21: 0.125
step near 1000: 4
```

```python
# paris.py
import torch
from load import tok, model
torch.set_grad_enabled(False)  # we only read

P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
seen = {}                      # what the output layer receives
model.lm_head.register_forward_hook(
    lambda m, inp, out: seen.update(h=inp[0]))
score = model(ids).logits[0, -1, 5242]   # the model's score
h, row = seen["h"][0, -1], model.lm_head.weight[5242]
precise = (h.float() * row.float()).sum()   # 4-byte numbers
print("Paris, summed precisely:", round(float(precise), 4))
print("rounded to bfloat16:    ", float(precise.bfloat16()))
print("the model's score:      ", float(score))
```

```text
$ python3 paris.py
Paris, summed precisely: 21.0286
rounded to bfloat16:     21.0
the model's score:       21.0
```

## Why sums stay in four bytes

Storing numbers in two bytes does not mean adding them up in two bytes. On the laptop CPU we tested, the model stores each weight in two bytes, adds long lists of products in four bytes, and rounds to two bytes once at the end.

Paris's score comes from a **dot product**: multiply two equal-length lists pair by pair, then add up the products. The one number you get scores how well the two lists match. Here the two lists are each 1,024 numbers long, so the output layer adds 1,024 products into a running total.

Why cannot that running total live in two bytes? Try counting by ones using bfloat16's rounding rule after every addition: start at 0 and add 1 a thousand times. The total climbs cleanly to 256, and stops dead. Near 256, bfloat16's values sit two apart: 256, 258, 260. Adding 1 lands at 257, halfway between 256 (128 steps of two) and 258 (129 steps of two). On an exact half-step tie, bfloat16 picks the even count of steps, 128, which returns you to 256. Any addition smaller than half the gap disappears outright, so every subsequent 1 is lost.

Running the same experiment on Paris's real 1,024 products shows the damage immediately. Rounding the running total to two bytes after every product drops Paris's score from 21.0 to 19.875, scrambles the runners-up (putting Bordeaux ahead of Re and Strasbourg), and matches the real model on only 5,216 of its 65,536 scores, roughly one in thirteen.

Instead, on this laptop the runtime keeps its running totals in **float32**: a four-byte floating-point format. It keeps about seven significant digits. Comparing three ways of computing all 65,536 scores on the France prompt confirms what happens inside:

| How the 1,024 products are summed | Scores matching the real model |
|---|---|
| Running total rounded to 2 bytes after every product | 5,216 of 65,536 (about 1 in 13) |
| Each product rounded to 2 bytes first, then summed in 4 bytes | 42,844 of 65,536 (about 2 in 3) |
| Summed in 4-byte float32, rounded to 2 bytes once at the end | 65,532 of 65,536 |

The four scores that differ out of 65,536 sit right next to exact midpoints between two bfloat16 values, where the order of the four-byte additions tips the rounding by a single step. PyTorch's installed CPU headers state the same policy directly: for two-byte inputs, internal math runs in four-byte float32. The model puts extra bytes where rounding errors would pile up: two bytes to store each number, four bytes to accumulate the sum, and one rounding at the end.

**Check.** In bfloat16, what is 512 + 1? 512. Near 512 the values sit four apart (512, 516, 520), so 513 is closer to 512 than to 516.

### In code: stalling a two-byte total and checking four-byte sums

```python
# total.py
def bf16(x):                   # keep 8 significant bits
    if x == 0:
        return 0.0
    power = 0
    while abs(x) >= 2.0 ** (power + 1):
        power += 1
    while abs(x) < 2.0 ** power:
        power -= 1
    step = 2.0 ** (power - 7)  # 1 bit before the point, 7 after
    return round(x / step) * step     # nearest, ties to even
print("256 + 1 =", bf16(256 + 1))
total = 0.0
for i in range(1000):
    total = bf16(total + 1)    # a running total in two bytes
print("1 added 1,000 times:", total)
```

```text
$ python3 total.py
256 + 1 = 256.0
1 added 1,000 times: 256.0
```

```python
# twobyte.py
import torch
from load import tok, model
torch.set_grad_enabled(False)  # we only read

P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
seen = {}                      # what the output layer receives
model.lm_head.register_forward_hook(
    lambda m, inp, out: seen.update(h=inp[0]))
scores = model(ids).logits[0, -1].float()
h, E = seen["h"][0, -1].float(), model.lm_head.weight.float()
total = torch.zeros(65536)     # one running total per row
for i in range(1024):          # add one product at a time
    total = (total + E[:, i] * h[i]).bfloat16().float()
print("Paris, 2-byte running total:", float(total[5242]))
print("Paris, the model's score:   ", float(scores[5242]))
for name, s in (("2-byte total", total), ("the model", scores)):
    top = s.topk(5).indices.tolist()
    words = [tok.decode([i]).strip() for i in top]
    print(f"{name:13}", ", ".join(words))
n = int((total == scores).sum())
print(f"scores that match: {n:,} of 65,536")
```

```text
$ python3 twobyte.py
Paris, 2-byte running total: 19.875
Paris, the model's score:    21.0
2-byte total  Paris, Bordeaux, Re, Strasbourg, Av
the model     Paris, Re, Strasbourg, Bordeaux, Lyon
scores that match: 5,216 of 65,536
```

```python
# once.py
import torch
from load import tok, model
torch.set_grad_enabled(False)  # we only read

P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
seen = {}                      # what the output layer receives
model.lm_head.register_forward_hook(
    lambda m, inp, out: seen.update(h=inp[0]))
scores = model(ids).logits[0, -1]   # 65,536 bfloat16 scores
h, E = seen["h"][0, -1], model.lm_head.weight
once = (E.float() @ h.float()).bfloat16()  # round once, at end
each = (E * h).float().sum(1).bfloat16()   # each product first
for name, s in (("round once, at the end:  ", once),
                ("round each product first:", each)):
    n = int((s == scores).sum())
    print(name, f"{n:,} of 65,536 scores match")
```

```text
$ python3 once.py
round once, at the end:   65,532 of 65,536 scores match
round each product first: 42,844 of 65,536 scores match
```

## When rounding changes a reply

Even with one single rounding at the end, almost every score nudges by up to half a step. When the top word sits far ahead of second place, nothing changes. After "The capital of France is", bfloat16 gives Paris a 95.2 percent chance and float32 gives Paris 95.4 percent, with the same runners-up (`Re`, `Strasbourg`) in the same order.

To see how often two-byte rounding actually flips a pick, we ran 21 prompts (16 chat questions and 5 plain sentences) in both four-byte float32 and two-byte bfloat16, generating up to 40 tokens greedily (picking the highest-scoring token each step, with no repetition penalty). We compared picks one for one up to each reply's first difference, because after two replies diverge they are no longer continuing the same text.

| Two bytes against four (21 prompts, up to 40 tokens) | Count |
|---|---|
| Picks compared one for one | 474 |
| Picks that came out different | 6 |
| Replies that changed | 6 of 21 |

A single pick rarely flips: 6 out of 474 is roughly one pick in eighty. Yet a reply is a chain of picks, and every new word depends on the words already written. Flip one token early, and the rest of the reply follows it down a different branch. Six flipped picks became 6 changed replies out of 21.

Here is the split on "Name three colors.":

- Four bytes (float32): "Here are three commonly recognized colors: 1. Red - Often associated with energy, passion, and warmth, it is a bold and vibrant choice."
- Two bytes (bfloat16): "Here are three well-known colors: 1. Red - A vibrant and bold choice, often associated with energy, passion, and celebration."

Both answers read cleanly. The wording branched right after "Here are three". Looking at the precise scores for the next token explains why:

| Candidate token | Precise 4-byte sum | Stored in bfloat16 | Place in vocabulary (ID) |
|---|---|---|---|
| `' commonly'` | 21.4238 | 21.375 | 7,968 |
| `' well'` | 21.3616 | 21.375 | 1,714 |
| `' classic'` | 21.3298 | 21.375 | 16,230 |

Summed in four bytes, `' commonly'` leads clearly. Because all three precise scores sit within a tenth of each other, and bfloat16's values near 21 sit an eighth apart (21.25, 21.375, 21.5), every one of the three rounds onto 21.375. Three distinct words now hold the exact same score.

When multiple tokens tie for the highest score, the picking code returns the first one it encounters in the **vocabulary**: every token the model can score: 65,536 of them for this model. `' well'` sits at ID 1,714, ahead of `' commonly'` at 7,968 and `' classic'` at 16,230, so `' well'` wins.

We verified that this single final rounding caused the split by running one targeted test: we kept the entire model in two-byte bfloat16 and skipped only that last rounding so the final output scores stayed in float32. The full 40-token colors reply came back token for token identical to the four-byte model's. Four of the 6 changed replies in our 21-prompt suite split on exact rounding ties like this. When candidate scores sit closer together than one step, two bytes can no longer tell them apart.

**Check.** Can bfloat16 tell 21.33 from 21.42? No. Both lie closer to 21.375 than to 21.25 or 21.5, so both round to 21.375. It can tell 21.30 from 21.40, which become 21.25 and 21.375.

### In code: comparing replies and reproducing the three-way tie

```python
# tie3.py
scores = {"B": 1.002, "A": 1.004, "C": 1.001}   # A leads
kept = {k: float(f"{v:.2e}") for k, v in scores.items()}
print("kept 3 digits:", kept)
print("best before:", max(scores, key=scores.get),
      "  best after:", max(kept, key=kept.get))
```

```text
$ python3 tie3.py
kept 3 digits: {'B': 1.0, 'A': 1.0, 'C': 1.0}
best before: A   best after: B
```

```python
# answers.py
import torch
from transformers import AutoModelForCausalLM
from load import tok, model, REPO, REV
torch.set_grad_enabled(False)  # we only read

m32 = AutoModelForCausalLM.from_pretrained(
    REPO, revision=REV, dtype=torch.float32).eval()  # 4 bytes
P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
for name, m in (("bfloat16", model), ("float32", m32)):
    p = torch.softmax(m(ids).logits[0, -1].float(), -1)
    v, i = p.topk(3)
    top = [f"{tok.decode([int(t)]).strip()} {float(q):.1%}"
           for q, t in zip(v, i)]
    print(f"{name:9}", "  ".join(top))
asks = {"capital": "What is the capital of France?",
        "colors": "Name three colors.",
        "slogan": "Write a one-line slogan for a coffee shop."}
for name, q in asks.items():
    msgs = [{"role": "user", "content": q}]
    x = tok.apply_chat_template(msgs,
        add_generation_prompt=True, return_tensors="pt",
        tokenize=True)["input_ids"]
    a, b = (m.generate(x, max_new_tokens=40, do_sample=False,
            repetition_penalty=1.0)[0] for m in (model, m32))
    print(f"{name:8} same reply in both: {torch.equal(a, b)}")
```

```text
$ python3 answers.py
bfloat16  Paris 95.2%  Re 0.6%  Strasbourg 0.5%
float32   Paris 95.4%  Re 0.5%  Strasbourg 0.4%
capital  same reply in both: True
colors   same reply in both: False
slogan   same reply in both: True
```

```python
# tie.py
import torch
from load import tok, model
torch.set_grad_enabled(False)  # we only read

msgs = [{"role": "user", "content": "Name three colors."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              tokenize=True)["input_ids"]
ids += tok("Here are three", add_special_tokens=False).input_ids
seen = {}                      # what the output layer receives
model.lm_head.register_forward_hook(
    lambda m, inp, out: seen.update(h=inp[0]))
scores = model(torch.tensor([ids])).logits[0, -1]
h, E = seen["h"][0, -1].float(), model.lm_head.weight.float()
print("reply so far: 'Here are three'")
print(f"{'':13}{'precise sum':>12}{'bfloat16':>10}{'ID':>7}")
for w in (" commonly", " well", " classic"):
    i = tok(w, add_special_tokens=False).input_ids[0]
    print(f"{w!r:13}{float(E[i] @ h):>12.4f}"
          f"{float(scores[i]):>10}{i:>7}")
pick = int(scores.argmax())
print("the model picks:", repr(tok.decode([pick])))
```

```text
$ python3 tie.py
reply so far: 'Here are three'
              precise sum  bfloat16     ID
' commonly'       21.4238    21.375   7968
' well'           21.3616    21.375   1714
' classic'        21.3298    21.375  16230
the model picks: ' well'
```

## The file to the byte, and what one byte breaks

Now check the size side of the question, and test what actually breaks if you shrink from two bytes down to one.

LFM2.5-230M's weights live in one file on disk, `model.safetensors`. At the very start sit 8 bytes giving the length of a short text header, followed by that 14,736-byte header listing all 132 weight tables, their formats (`BF16`), and their sizes. Immediately after the header sit the 229,693,184 weights at two bytes each (`459,386,368` bytes). Adding `8 + 14,736 + 459,386,368` gives `459,401,112` bytes, matching the file on disk to the single byte.

Calculating the raw weight storage at other widths shows the contrast at the center of this topic:

| Bytes per number | Weight file size | Values each number can hold, at most |
|---|---|---|
| 4 (float32, calculated) | about 919 MB | about 4.3 billion |
| 2 (bfloat16, on disk) | about 459 MB | 65,536 |
| 1 (calculated) | about 230 MB | 256 |
| half a byte (calculated) | about 115 MB | 16 |

The 919 MB, 230 MB, and 115 MB figures are calculated raw weight totals, not files stored on disk. Each halving of the bytes cuts the file in half, while the choices per number fall off a cliff.

At two bytes, LFM2.5-230M changed 6 of 21 replies, and both colors answers still made sense. Why not pack every weight into one byte right now and take the 230 MB file?

Test naive one-byte storage (256 evenly spaced signed values from -128 to +127) against LFM2.5-230M's recorded weight distribution:

- Covering the stored weights alone (up to the largest weight, 3.890625) forces a step of 0.0306. Any weight smaller than half a step (0.0153) rounds to zero. Because the model's median weight is 0.0155, nearly half of all 229.7 million weights vanish to zero, and the median itself nearly doubles to 0.0306. Even the 99th-percentile weight (0.0693) sits only two steps out, crowding 99 percent of all weights into just 5 of the 256 values (-2, -1, 0, +1, +2).
- Stretching one global 256-value grid to cover the 73.0 arriving at the output layer forces a step of 0.5748 and wipes out everything below 0.2874. Because 99.91 percent of the model's weights lie below 0.1, over 99.9 percent of all weights collapse to zero.

Testing a deterministic 1,024-pair dot product modeled on LFM2.5-230M's weight spread (1,023 weights from 0.001 to 0.030 plus one weight at 3.890625, summing to Paris's exact score of 21.0286) confirms the effect. One global one-byte grid turns 512 of the 1,024 weights into zero and pushes the score to 20.7594, an error of 0.269, more than nine times larger than bfloat16's 0.0286 error and more than twice bfloat16's entire 0.125 step near 21.

We can also watch precision loss break the real model directly. In a recorded run on LFM2.5-230M, we stripped the seven detail bits that store each weight's digits in place:

| Detail bits kept per weight | Chance for ` Paris` | Greedy reply to "What is the capital of France?" |
|---|---|---|
| 7 detail bits (full bfloat16) | 95.2% | The capital of France is Paris. |
| 2 detail bits | 79.2% | The capital of France is **Paris**. |
| 1 detail bit | 22.1% | The capital of France is Paris. |
| 0 detail bits | gone (` capital` leads at 10.6%) | capitalists and non-compliance of the capital of |

This run trims detail bits inside bfloat16 rather than building a one-byte file on disk, yet it shows the accuracy floor clearly: starve the weights of choices, and a confident factual answer collapses into broken text.

How, then, do real one-byte and half-byte models stay useful? Return to our 1,024-pair one-byte experiment. One giant 3.89 weight ruined the step for all 1,023 small weights only because they shared one global ruler. Splitting the 1,024 weights into groups of 64 and giving each group its own one-byte scale drops the zeroed weights from 512 down to 32 (all inside the single group holding 3.89) and brings the score back to 21.0617, within 0.033 of exact. **Quantization** is packing weights into fewer bytes by giving small groups of numbers their own scale, instead of one ruler for the whole model. That extra per-group scale is why practical small models keep their accuracy while naive one-byte rounding breaks.

**Check.** A model with 1 billion parameters is stored in two-byte bfloat16. Roughly how big is its weight file? About 2 billion bytes, or 2 GB, plus a small header of names, formats, and sizes.

### In code: reconciling the file and running the one-byte proof

`size.py` reads the `model.safetensors` header directly and reconciles the stored bytes to disk:

```python
# size.py
import json, os, struct
from huggingface_hub import hf_hub_download

path = hf_hub_download("LiquidAI/LFM2.5-230M",
    "model.safetensors",
    revision="40cb2ad3b3044d5a41eee083a6103c8b523afa45")
with open(path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]  # header length
    head = json.loads(f.read(n))       # names, formats, shapes
head.pop("__metadata__")
count = 0
for t in head.values():                # numbers in each table
    k = 1
    for size in t["shape"]:
        k *= size
    count += k
print("tables:", len(head), "  formats:",
      {t["dtype"] for t in head.values()})
print(f"numbers: {count:,} x 2 bytes = {count * 2:,}")
total = 8 + n + count * 2
print(f"8 + {n:,} header bytes + numbers = {total:,}")
print(f"the file on disk:{os.path.getsize(path):>32,}")
for label, b in [("4 bytes (float32)", 4), ("2 bytes", 2),
                 ("1 byte", 1), ("half a byte", 0.5)]:
    print(f"  {label:18} {count * b / 1e6:4.0f} MB")
```

```text
$ python3 size.py
tables: 132   formats: {'BF16'}
numbers: 229,693,184 x 2 bytes = 459,386,368
8 + 14,736 header bytes + numbers = 459,401,112
the file on disk:                     459,401,112
  4 bytes (float32)   919 MB
  2 bytes             459 MB
  1 byte              230 MB
  half a byte         115 MB
```

`onebyte.py` runs in plain Python with no dependencies to show naive global one-byte rounding against per-64 grouped scaling on LFM2.5-230M's verified weight landmarks:

```python
# onebyte.py
def q8(xs, peak):              # 1 byte: 256 even values
    s = peak / 127             # signed steps: -128 to +127
    return [max(-128, min(127, round(x / s))) * s for x in xs]

# Verified LFM2.5-230M landmarks: max weight 3.89, output 73.0
for name, peak in (("weights (3.89)", 3.890625),
                   ("output  (73.0)", 73.0)):
    s = peak / 127
    n = 2 * round(0.0693 / s) + 1  # 99th pct weight = 0.0693
    u = "value" if n == 1 else "values"
    print(f"{name}: step {s:.4f}, zero < {s / 2:.4f},"
          f" 99% in {n} {u}")

# 1,024-pair score at Paris scale (median 0.016 + max 3.89)
w = [((-1) ** i) * (0.001 + ((i * 17) % 30) * 0.001)
     for i in range(1023)] + [3.890625]
r = [((-1) ** i) * (0.5 + ((i * 13) % 7) * 0.3)
     for i in range(1023)] + [0.0]
k = 21.0286 / sum(a * b for a, b in zip(w, r))
x = [b * k for b in r]
wg = q8(w, max(abs(v) for v in w))
wgrp = [v for i in range(0, 1024, 64)
        for v in q8(w[i:i + 64], max(map(abs, w[i:i + 64])))]
dot = lambda vs: sum(a * b for a, b in zip(vs, x))
print(f"exact score:      {dot(w):.4f}")
print(f"global 1-byte:    {dot(wg):.4f}"
      f"  ({wg.count(0)} of 1,024 -> 0)")
print(f"grouped (per 64): {dot(wgrp):.4f}"
      f"  ({wgrp.count(0)} of 1,024 -> 0)")
```

```text
$ python3 onebyte.py
weights (3.89): step 0.0306, zero < 0.0153, 99% in 5 values
output  (73.0): step 0.5748, zero < 0.2874, 99% in 1 value
exact score:      21.0286
global 1-byte:    20.7594  (512 of 1,024 -> 0)
grouped (per 64): 21.0617  (32 of 1,024 -> 0)
```

To test global naive one-byte weight rounding directly against cached `LFM2.5-230M` weights on a machine with PyTorch installed, run `probes/naive_one_byte_lfm.py` (pinned to commit `40cb2ad3b3044d5a41eee083a6103c8b523afa45`; not run here).

## Put it together

Why not always pick the smallest version of a model? Because halving the bytes per number halves the file, while the count of values each number can hold collapses from about 4.3 billion at four bytes, to at most 65,536 at two bytes, to 256 at one byte. Model numbers span from less than a billionth to 73, so evenly spaced grids either miss the large values or wipe out small weights. Two-byte bfloat16 uses floating point to keep about three significant digits everywhere, spacing values an eighth apart near 21 (rounding Paris's 21.0286 to 21) while running totals stay in four-byte float32 so small products do not vanish. On 21 prompts, two-byte rounding flipped 6 of 474 comparable picks and 6 of 21 replies, mostly when close scores tied on the same rung and vocabulary order picked the winner. Dropping naively to one global 256-value grid wipes out nearly half the weights and crowds 99 percent into five values; practical one-byte and half-byte models preserve accuracy by using quantization with separate scales for small groups.

Two bytes gave up accuracy on six of our 21 prompts, yet another two-byte format, float16, keeps eight times finer steps at the exact same 459 MB file size. Why, then, do modern models ship in bfloat16 instead? That is the exact trade-off explored in **bfloat16 vs. float16**.

## Further reading

- IEEE 754-2019, *IEEE Standard for Floating-Point Arithmetic*.
- Shibo Wang and Pankaj Kanwar, "BFloat16: The secret to high performance on Cloud TPUs", Google Cloud blog, 2019.
- PyTorch documentation, Notes: "Numerical accuracy".
- Python documentation, Tutorial chapter 15: "Floating-Point Arithmetic: Issues and Limitations".

## Revision history

| Revision | Date | Change | Reason |
|---|---|---|---|
| 1.0.0 | 2026-11-29 | Authored standalone Voice 0.5.0 Topic `T-size-vs-accuracy` split from B1C04 3.0.2; moved all PyTorch and binary-header scripts into optional **In code** subsections; paid off the 230 MB / one-byte hook with `onebyte.py` and `fewerbits.py`; spun `float16` out to `T-bfloat16-vs-float16`. | Phase 2b standalone Topic architecture (#10, #11, #16). |
| 1.0.1 | 2026-11-29 | Replaced undefined "fraction bits" on main path with "detail bits"; reworded "(not run here)". | Cold review #35 (M4, L1). |
| 1.0.2 | 2026-12-01 | Added Outcome 6 (`In code`) mirroring `lessons.md` M6 and bumped `research_revision` to `1.0.1`. | Cold review of M6 (L2). |
