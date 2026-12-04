# How an AI Writes a Reply

> **Topic:** How an AI Writes a Reply  
> **Web page:** https://hackersintheloop.org/learn/topics/how-an-ai-writes-a-reply/  
> **Quick study notes:** [notes.md](notes.md)  
> **Runnable code & quickstart:** [README.md](README.md)  
> **Printable PDF:** [how-an-ai-writes-a-reply.pdf](how-an-ai-writes-a-reply.pdf)  
> **Watch full lesson:** https://www.youtube.com/watch?v=plLLBq09NQY  
> **Watch In Code companion:** https://www.youtube.com/watch?v=X3k9aeX1J5Y  
> **Discord community:** https://discord.gg/3Qs2uejUf9

You type a question into an AI chat, hit Enter, and a reply streams onto the screen. Ask the exact same question a second time, and the reply changes. What actually happens between hitting Enter and seeing those words, and why does the same AI give a different answer the second time?

A real language model does not pull a stored answer out of a vault. We ran a small open model, LiquidAI's LFM2.5-230M, on a laptop CPU and inspected what came back from one single call. Given the incomplete sentence `The capital of France is`, the model did not return the word `Paris`. After turning its output into percentages, `Paris` received 95.22 percent of the chance, while the other 4.78 percent spread across 65,535 other possible next pieces. Given an open prompt, `I stayed up all night, so today I feel`, the top pick was `like` at 34.90 percent, and the word most people expect, `tired`, landed eleventh at 1.63 percent.

Even more surprising: calling that exact same model twice on the same laptop with the same input returned the exact same 65,536 raw numbers every time. Yet when we asked it for a one-line coffee-shop slogan under two picking rules, it wrote `"Where Coffee Meets Community"` on one run and `"Brewed Beats for Comfort"` on the other.

Four steps connect the moment you hit Enter to the reply on your screen:

1. **Cut text into numbered pieces.** A helper program splits your text into pieces and swaps each piece for a whole number.
2. **Score every option and convert to chances.** One call to the model gives a raw score to every piece it knows, and a separate step turns those score gaps into percentages that add up to 100 percent.
3. **Repeat one piece at a time until stop.** An outer program picks one piece, adds it to the end of your prompt, and calls the model again until a stop marker arrives.
4. **Choose how to pick.** Taking the top piece repeats the same reply; drawing at random by the chances creates variety, and temperature tunes how sharp or spread out those chances are.

Every main section below works with plain words, small examples you can inspect whole, and real results from LFM2.5-230M. No programming or math beyond basic arithmetic is required. Programmers who want runnable Python and PyTorch code can read the optional **In code** subsections at the end of each section; the main text does not depend on them.

## What you will be able to do

1. Explain what enters an AI model: text cut into reusable pieces called tokens (with leading spaces attached), swapped for whole-number IDs, and prefixed with a hidden start token.
2. Separate raw model scores from probabilities, explain how softmax turns score gaps into positive shares adding up to 100 percent, and state why chances beat a single hard answer.
3. Trace how an outer loop builds a full sentence one token per call, and explain why the outer program halts generation rather than the model itself.
4. Explain why the same fixed model produces different replies under greedy picking, weighted sampling, and temperature scaling, and why temperature leaves the token ranking intact.

## Why AI does not read words

The model cannot read English letters or whole words directly. Before the model computes anything, a helper program cuts your text into small chunks and trades each chunk for a whole number. A **token** is a small piece of text, often a word or part of one, that the model reads and writes one at a time. A **token ID** is the whole number that stands for one token. The model only ever sees these numbers, never the text. The **tokenizer** is the program that splits text into tokens and turns them into token IDs, and back again.

Start with a small tokenizer built around a nine-piece lookup table. Its simple rule walks across a sentence from left to right, grabs the longest piece in its list that matches, and replaces each piece with its ID number. It also places a special `<start>` piece at the very front, even though nobody typed it.

| Input text | Pieces chosen | Token IDs sent |
|---|---|---|
| `The capital of France is` | `<start>`, `The`, `·capital`, `·of`, `·France`, `·is` | `1, 2, 4, 5, 6, 7` |
| `·Parisian` | `<start>`, `·Paris`, `ian` | `1, 8, 9` |

Three details stand out in that small table. First, the dot `·` marks a space, and each space stays glued onto the front of its piece (`·capital` is one token, not a space token followed by a word). Second, the tokenizer matched `·capital` whole instead of stopping at `·cap`, because its rule picked the longer piece. Third, `·Parisian` was not stored whole in the nine-piece list, so it split into two reusable pieces: `·Paris` and `ian`.

Why chop text into reusable word pieces instead of listing every whole English word, or going the other direction and using single letters? Listing every whole word swells the lookup table into millions of entries and still fails the moment someone types a typo, a new brand name, or a coined compound. Single letters keep the lookup table small, around a hundred symbols, yet one short sentence becomes dozens of tiny steps that are slow to process and harder to track. Fixed word pieces sit in the sweet spot: common words stay intact as one piece, rare or new words assemble cleanly from familiar parts, and the model can represent any text using one fixed menu.

Now look at the real tokenizer for LFM2.5-230M on the exact same two inputs. The real tokenizer uses its own learned splitting rules rather than longest-piece-first, over a fixed menu called its **vocabulary**: every token the model can score, 65,536 of them for this model.

| Input text | Real LFM2.5-230M pieces | Real token IDs |
|---|---|---|
| `The capital of France is` | `<\|startoftext\|>`, `The`, `·capital`, `·of`, `·France`, `·is` | `1, 1098, 5706, 803, 4481, 856` |
| `·Parisian` | `<\|startoftext\|>`, `·Paris`, `ian` | `1, 5242, 1184` |

The real tokenizer turned five typed words into six whole numbers. The first piece, `<|startoftext|>` with ID `1`, is a **start token**: a hidden token, ID 1, placed before your text to mark the start of a sequence. Nobody typed it, yet it goes in front of your prompt. `·Parisian` again split into `·Paris` (`5242`) plus `ian` (`1184`).

A common assumption is that one token equals one word. Real runs break that assumption right away. `·Parisian` takes two tokens. Later in this guide, when the model writes a coffee slogan, the single word `·Meets` splits into two tokens as well (`·Me` and `ets`), and `"Brewed` splits into three (`"B`, `rew`, and `ed`). Those whole-number IDs are the entire input the model receives.

**Check.** If a tokenizer's list holds both `·cap` and `·capital` and follows a longest-piece-first rule, how does it cut `·capital`? It picks `·capital` as one piece, because `·capital` is longer than `·cap` and still matches the text.

### In code: tokenizing text in Python and on LFM2.5-230M

In plain Python, our nine-piece example tokenizer is a dictionary paired with a `while` loop that slices off the longest matching prefix:

```python
# tokens.py
VOCAB = {"<start>": 1, "The": 2, " cap": 3, " capital": 4,
         " of": 5, " France": 6, " is": 7, " Paris": 8,
         "ian": 9}


def tokenize(text):
    pieces = ["<start>"]               # added, never typed
    while text:
        piece = max((p for p in VOCAB if text.startswith(p)),
                    key=len)           # longest piece that fits
        pieces.append(piece)
        text = text[len(piece):]
    return pieces, [VOCAB[p] for p in pieces]


for text in ("The capital of France is", " Parisian"):
    pieces, ids = tokenize(text)
    print(pieces)
    print(ids)
```

```text
$ python3 tokens.py
['<start>', 'The', ' capital', ' of', ' France', ' is']
[1, 2, 4, 5, 6, 7]
['<start>', ' Paris', 'ian']
[1, 8, 9]
```

Every real-model listing in the **In code** sections of this guide imports one shared loader, `load.py`, which loads the pinned revision of `LiquidAI/LFM2.5-230M` and its tokenizer through PyTorch and Hugging Face Transformers (`pip install torch transformers`):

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

Running the real tokenizer on the same two strings prints the 65,536-token vocabulary size and the real IDs recorded on our laptop:

```python
# ids.py
from load import tok, model

for text in ("The capital of France is", " Parisian"):
    ids = tok(text).input_ids
    print(" ".join(repr(tok.decode([i])) for i in ids))
    print(ids)
print("vocabulary:", model.config.vocab_size, "tokens")
```

```text
$ python3 ids.py
'<|startoftext|>' 'The' ' capital' ' of' ' France' ' is'
[1, 1098, 5706, 803, 4481, 856]
'<|startoftext|>' ' Paris' 'ian'
[1, 5242, 1184]
vocabulary: 65536 tokens
```

## From raw scores to chances

Six whole numbers enter the model, and neither English text nor percentages come back out. A **model** is a fixed calculation: token IDs go in, and one raw score for every possible next token comes out.

When we sent the six France IDs (`[1, 1098, 5706, 803, 4481, 856]`) into LFM2.5-230M on a laptop CPU, one call returned 65,536 raw numbers, one for every piece in its vocabulary. We then ran the exact same six IDs through the model a second time on the same laptop and compared all 65,536 outputs. Every single number came back identical.

| Token piece | Raw score (call 1) | Raw score (call 2, same laptop) |
|---|---:|---:|
| `·Paris` | `21.00` | `21.00` |
| `·Re` | `15.88` | `15.88` |
| `·Strasbourg` | `15.69` | `15.69` |
| `·Bordeaux` | `15.31` | `15.31` |
| `·Lyon` | `15.12` | `15.12` |
| Lowest of all 65,536 | `-14.06` | `-14.06` |

Seeing `21.00` next to `·Paris` invites an easy mistake: assuming `21` means a `21%` chance. Look at the bottom row of the table. The lowest token scored `-14.06`. A percentage cannot go below zero, and these numbers do not add up to 100. They are **scores**: the raw numbers the model gives every possible next token, also called logits. Higher means the model favors that token more, with no fixed floor or ceiling.

Turning raw scores into readable chances takes a separate step outside the model. **Softmax** is the step outside the model that turns raw scores into probabilities that are all positive and add up to one. A **probability** is how likely a token is rated as the next one, from 0 to 1, shown here as a percent.

See softmax work whole on three made-up scores inspired by a sleepless night: `·tired` at `2.0`, `·great` at `1.0`, and `·hungry` at `-1.0`. Softmax performs two moves:

1. Convert every raw score into a positive number by raising a fixed constant (about `2.72`) to the power of the score. Going up by one point multiplies that number by about `2.72`; going down by one point divides by about `2.72`, so even negative scores shrink without reaching zero.
2. Add all the positive numbers together, then divide each one by the total so every piece gets its share of 100 percent.

| Word | Raw score | Gap over next word | After softmax | After adding +10 to every score |
|---|---:|---|---:|---:|
| `·tired` | `2.0` | `+1` over `·great` | `70.5%` | `70.5%` |
| `·great` | `1.0` | `+2` over `·hungry` | `25.9%` | `25.9%` |
| `·hungry` | `-1.0` | negative becomes positive | `3.5%` | `3.5%` |

Look at three properties in that table. First, `·hungry` had a negative score (`-1.0`), yet it still got a small positive share (`3.5%`). Second, `·tired` led `·great` by one point and received `2.72` times its share (`70.5%` vs. `25.9%`). Third, adding `+10` to every score (turning `2, 1, -1` into `12, 11, 9`) did not change a single percentage. Only the **gaps** between scores decide the shares.

Now pass LFM2.5-230M's real 65,536 raw scores for `The capital of France is` through the exact same softmax step. `·Paris` scored `21.00`, roughly five points ahead of second place (`·Re` at `15.88`). Multiplying by about `2.72` five times magnifies a five-point lead by more than a hundredfold, handing `·Paris` almost the entire pie:

| Token piece | Raw score | After softmax |
|---|---:|---:|
| `·Paris` | `21.00` | `95.22%` |
| `·Re` | `15.88` | `0.57%` |
| `·Strasbourg` | `15.69` | `0.47%` |
| `·Bordeaux` | `15.31` | `0.32%` |
| `·Lyon` | `15.12` | `0.27%` |
| Remaining 65,531 tokens combined | down to `-14.06` | `3.15%` |

All 65,536 probabilities add up to `1.0000` (100 percent).

Wait: if `·Paris` already had the highest raw score, why bother turning scores into chances at all instead of having the model output one single word? Three real reasons show up right away when we compare the France prompt against an open-ended prompt on the same model:

- **Many continuations can fit.** On `I stayed up all night, so today I feel`, the top token `·like` gets `34.90%`, followed by `·a` (`5.35%`), `·so` (`4.44%`), `·really` (`3.25%`), and `·better` (`2.23%`). The word `·tired` sits at rank 11 (`1.63%`). The top five hold half the probability (`50.16%`), while the remaining 65,531 tokens split the other `49.84%`. A single answer would throw away every other reasonable continuation.
- **Chances show certainty on one shared scale.** Raw scores depend on each prompt's spread, whereas percentages sit on one `0` to `100` scale. Seeing `95.22%` on `·Paris` next to `34.90%` on `·like` tells you at a glance that the first prompt has one overwhelming favorite while the second is wide open.
- **Outer rules can choose from chances.** An outer program can either take the top percentage or draw randomly using the percentages as draw shares. Raw scores cannot serve as draw shares until softmax makes them positive and sums them to 100 percent.

A related mistake is thinking that anything below 100 percent means the model is uncertain or wrong. Because softmax gives every single one of 65,536 tokens a tiny positive share, even a dominant favorite like `·Paris` at `95.22%` still leaves `4.78%` spread across the other 65,535 tokens.

**Check.** In the three-word example (`2.0, 1.0, -1.0`), what happens to the softmax probabilities if you subtract `5` from all three scores? Nothing changes. Subtracting the same constant from every score leaves every gap intact, so the probabilities stay `70.5%`, `25.9%`, and `3.5%`.

### In code: softmax, raw scores, and probability mass

Here is the three-word softmax script executed in plain Python, including a check that adding `+10.0` leaves every probability identical. Notice line 6 subtracts `max(scores)` before calling `math.exp`; because shifting every score keeps all gaps identical, the math is unchanged and large scores cannot overflow `math.exp`:

```python
# softmax.py
import math


def softmax(scores):
    top = max(scores)                  # shifting keeps all gaps
    powers = [math.exp(s - top) for s in scores]
    total = sum(powers)
    return [p / total for p in powers]


words = [" tired", " great", " hungry"]
scores = [2.0, 1.0, -1.0]
probs = softmax(scores)
for w, s, p in zip(words, scores, probs):
    print(f"{w!r:9} score {s:5.1f} -> {p:6.1%}")
print("sum:", f"{sum(probs):.0%}")
shifted = softmax([s + 10.0 for s in scores])
print("same after +10:", [round(p, 4) for p in probs]
      == [round(p, 4) for p in shifted])
```

```text
$ python3 softmax.py
' tired'  score   2.0 ->  70.5%
' great'  score   1.0 ->  25.9%
' hungry' score  -1.0 ->   3.5%
sum: 100%
same after +10: True
```

On the real model, `scores.py` runs `LFM2.5-230M` twice on the same six France IDs and verifies that all 65,536 raw scores match bit for bit on this laptop, and `probs.py` applies `torch.softmax` outside the model:

```python
# scores.py
import torch
from load import tok, model

ids = tok("The capital of France is").input_ids
with torch.no_grad():
    scores = model(torch.tensor([ids])).logits[0, -1]
    again = model(torch.tensor([ids])).logits[0, -1]
print(len(ids), "IDs in ->", len(scores), "scores out")
top = torch.topk(scores.float(), 5)
for s, i in zip(top.values, top.indices):
    piece = tok.decode([int(i)])
    print(f"  {piece!r:14} score {float(s):6.2f}")
print("lowest score:", f"{float(scores.min()):.2f}")
print("same IDs again, same scores:",
      torch.equal(scores, again))
```

```text
$ python3 scores.py
6 IDs in -> 65536 scores out
  ' Paris'       score  21.00
  ' Re'          score  15.88
  ' Strasbourg'  score  15.69
  ' Bordeaux'    score  15.31
  ' Lyon'        score  15.12
lowest score: -14.06
same IDs again, same scores: True
```

```python
# probs.py
import torch
from load import tok, model

ids = tok("The capital of France is").input_ids
with torch.no_grad():
    scores = model(torch.tensor([ids])).logits[0, -1].float()
probs = torch.softmax(scores, -1)    # e ** score, then shares
top = torch.topk(probs, 5)
for p, i in zip(top.values, top.indices):
    print(f"  {tok.decode([int(i)])!r:14} score"
          f" {float(scores[i]):6.2f}  ->  {float(p):6.2%}")
print("all 65,536 added up:", f"{float(probs.sum()):.4f}")
```

```text
$ python3 probs.py
  ' Paris'       score  21.00  ->  95.22%
  ' Re'          score  15.88  ->   0.57%
  ' Strasbourg'  score  15.69  ->   0.47%
  ' Bordeaux'    score  15.31  ->   0.32%
  ' Lyon'        score  15.12  ->   0.27%
all 65,536 added up: 1.0000
```

Finally, `mass.py` inspects both the France prompt and the open-ended sleepless-night prompt, printing the top tokens alongside the total probability left in the long tail of 65,531 remaining tokens:

```python
# mass.py
import sys, torch
from load import tok, model

ids = tok(sys.argv[1]).input_ids
k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
with torch.no_grad():
    s = model(torch.tensor([ids])).logits[0, -1]
p = torch.softmax(s.float(), -1)
top = torch.topk(p, k)
for r, (q, i) in enumerate(zip(*top), 1):
    piece = tok.decode([int(i)])
    print(f"{r:>2} {piece!r:12} {float(q):.4f}")
v = top.values
print(f"top 1 {float(v[0]):.4f}"
      f"  ranks 2-5 {float(v[1:5].sum()):.4f}"
      f"  rest {1 - float(v[:5].sum()):.4f}"
      f"  ({len(p) - 5:,} tokens)")
```

```text
$ python3 mass.py "I stayed up all night, so today I feel" 12
 1 ' like'      0.3490
 2 ' a'         0.0535
 3 ' so'        0.0444
 4 ' really'    0.0325
 5 ' better'    0.0223
 6 ' very'      0.0210
 7 ' more'      0.0197
 8 ' pretty'    0.0197
 9 ' good'      0.0185
10 ' great'     0.0174
11 ' tired'     0.0163
12 ' even'      0.0153
top 1 0.3490  ranks 2-5 0.1527  rest 0.4984  (65,531 tokens)
```

## One piece at a time, and who hits stop

One call to the model produces chances for a single next token, nothing more. So how does a full sentence stream across your chat window? An outer program calls the exact same model repeatedly. A **loop** means: call the model, pick one token, add it to the end of the input, and call again, until a stop token appears.

Every token you watch appear on screen represents another complete round trip:

1. Send the current list of token IDs to the model.
2. Convert the 65,536 raw scores into chances with softmax.
3. Pick one next token ID (in the run below, using **greedy**: a picking rule that always takes the most probable next token).
4. Append that picked ID to the end of the prompt list and check whether it is the stop marker. If not, feed the longer list back into step 1.

Here is every single call when we asked LFM2.5-230M, `"What is the capital of France? Answer in one sentence."`, starting from 21 prompt IDs and taking the highest-chance piece at each step:

| Call | Chosen token | Chance | Runner-up | Runner-up chance |
|---:|---|---:|---|---:|
| 1 | `The` | `98.4%` | `Paris` | `1.4%` |
| 2 | `·capital` | `100.0%` | `·Capital` | `0.0%` |
| 3 | `·of` | `100.0%` | `·city` | `0.0%` |
| 4 | `·France` | `100.0%` | `·French` | `0.0%` |
| 5 | `·is` | `100.0%` | `<\|im_end\|>` | `0.0%` |
| 6 | `·Paris` | `97.3%` | `·France` | `1.8%` |
| 7 | `.` | `99.8%` | `<\|im_end\|>` | `0.2%` |
| 8 | `<\|im_end\|>` (ID 7) | `100.0%` | `·` (space) | `0.0%` |

*(Values printed as `100.0%` and `0.0%` are rounded to one decimal place from three-decimal outputs.)*

Eight calls built the sentence `The capital of France is Paris.` followed by `<|im_end|>`, which has token ID `7`.

That eighth step exposes a subtle misconception. It is tempting to say, "After the period, the model decided it was finished and stopped." The model cannot start or stop a loop. On call 8, the model did the exact same thing it did on calls 1 through 7: it scored all 65,536 pieces in its vocabulary, and `<|im_end|>` (`ID 7`) came out on top. A **stop token** is the token that marks the end of a reply. Here it is ID 7, the end-of-turn marker. The outer program watches for it.

The outer program checks each newly picked ID against its stop list. The instant `ID 7` shows up, the outer program stops calling the model and displays the finished text. If the outer program forgot to check for `ID 7`, or watched for the wrong ID number, the loop would feed `ID 7` right back into the model and keep generating new tokens until a maximum length cap halted it. The model predicts the stop token; the outer program hits the brakes.

**Check.** After the model outputs a period on call 7, what actually ends the reply? On call 8, the model rates `<|im_end|>` (ID 7) highest, and the outer program recognizes ID 7 as the stop token and halts the loop. The model itself stops nothing.

### In code: the generation loop in plain Python and PyTorch

Here is the real eight-call loop we ran on `LFM2.5-230M`. It formats the question as a chat user turn, runs up to 40 steps, converts scores to probabilities via `torch.softmax`, appends the top token ID (`i[0]`), and exits on `if ids[-1] == 7: break`. For clarity, this loop sends the full `ids` list on each call:

```python
# loop.py
import sys, torch
from load import tok, model

msgs = [{"role": "user", "content": sys.argv[1]}]
ids = tok.apply_chat_template(
    msgs, add_generation_prompt=True,
    tokenize=True)["input_ids"]
print(len(ids), "prompt IDs")
for step in range(40):
    with torch.no_grad():
        scores = model(torch.tensor([ids])).logits[0, -1]
    probs = torch.softmax(scores.float(), -1)
    p, i = torch.topk(probs, 2)
    ids.append(int(i[0]))              # greedy: take the top
    a, b = tok.decode([int(i[0])]), tok.decode([int(i[1])])
    print(f"{step} {a!r:12} {float(p[0]):.3f}"
          f"  runner-up {b!r:12} {float(p[1]):.3f}")
    if ids[-1] == 7:                   # <|im_end|>: stop
        break
```

```text
$ python3 loop.py "What is the capital of France? Answer in one sentence."
21 prompt IDs
0 'The'        0.984  runner-up 'Paris'      0.014
1 ' capital'   1.000  runner-up ' Capital'   0.000
2 ' of'        1.000  runner-up ' city'      0.000
3 ' France'    1.000  runner-up ' French'    0.000
4 ' is'        1.000  runner-up '<|im_end|>' 0.000
5 ' Paris'     0.973  runner-up ' France'    0.018
6 '.'          0.998  runner-up '<|im_end|>' 0.002
7 '<|im_end|>' 1.000  runner-up ' '          0.000
```

You can also run the complete loop mechanics on any machine without downloading model weights. `reply_loop.py` below uses an eight-token vocabulary and a fixed example score table indexed by the last token ID alone (a real model computes over every ID in `out`, rather than `out[-1]` alone):

```python
# reply_loop.py
import math
import random

VOCAB = ["<start>", " Coffee", " Brew", " meets", " warms",
         " people.", " mornings.", "<end>"]
STOP_ID = 7
SCORES = {                   # example scores by last token ID
    0: [0.0, 2.0, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0],
    1: [0.0, 0.0, 0.0, 2.4, 1.4, 0.0, 0.0, 0.0],
    2: [0.0, 0.0, 0.0, 1.2, 2.2, 0.0, 0.0, 0.0],
    3: [0.0, 0.0, 0.0, 0.0, 0.0, 2.5, 1.1, 0.0],
    4: [0.0, 0.0, 0.0, 0.0, 0.0, 1.1, 2.5, 0.0],
    5: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0],
    6: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0],
}


def softmax(scores, temperature=1.0):
    scaled = [s / temperature for s in scores]
    top = max(scaled)                  # prevents exp overflow
    powers = [math.exp(s - top) for s in scaled]
    total = sum(powers)
    return [p / total for p in powers]


def generate(ids, temperature=1.0, greedy=False):
    out = list(ids)
    for _ in range(10):
        probs = softmax(SCORES[out[-1]], temperature)
        if greedy:
            nxt = max(range(len(probs)), key=probs.__getitem__)
        else:
            nxt = random.choices(range(len(probs)), probs)[0]
        out.append(nxt)
        if nxt == STOP_ID:             # outer code stops
            break
    return out


for label, kw in (("greedy", dict(greedy=True)),
                  ("temp 1", dict(temperature=1.0)),
                  ("temp 0.1", dict(temperature=0.1))):
    random.seed(1)
    seq = generate([0], **kw)
    reply = "".join(VOCAB[i] for i in seq[1:-1]).strip()
    print(f"{label:8} {seq} -> {reply!r}")
```

```text
$ python3 reply_loop.py
greedy   [0, 1, 3, 5, 7] -> 'Coffee meets people.'
temp 1   [0, 1, 4, 6, 7] -> 'Coffee warms mornings.'
temp 0.1 [0, 1, 3, 5, 7] -> 'Coffee meets people.'
```

## Why the same model gives different replies

If calling LFM2.5-230M twice with the same prompt returns the exact same 65,536 raw scores, why does an AI give you a different answer the second time you ask?

The randomness does not live inside the model. It lives in the **picking rule** that the outer program applies after softmax.

### Greedy picking versus a weighted random draw

Picture three words with chances of `50%` (`·tired`), `30%` (`·great`), and `20%` (`·hungry`). Under **greedy** picking, the outer program takes the largest share every single time: six picks produce `tired, tired, tired, tired, tired, tired`. Under **sampling**, a picking rule that draws the next token at random, weighted by its probability, the outer program spins a weighted wheel sized to those shares.

When we spun that `50 / 30 / 20` wheel 1,000 times in Python on our machine, the first six spins opened `hungry, great, tired, tired, great, tired`. Over all 1,000 spins, `·tired` came up `508` times, `·great` `302` times, and `·hungry` `190` times: right around one time in five.

Both rules earn their keep. Greedy repeats the same top choice every time, which suits a single-fact question. Sampling introduces variety, which suits brainstorming or writing a slogan.

Now watch both rules on LFM2.5-230M when we ask, `"Write a one-line slogan for a coffee shop."` (with other generation settings held fixed so only the picking rule differs). For the random draw, the outer program also applies **top-k**: a sampling rule that keeps only the k most probable tokens and draws from those (here, the top 50 tokens):

| Picking rule | Output on LFM2.5-230M | Tokens generated | Ended on stop ID 7? |
|---|---|---:|---|
| Greedy (top token every step) | `"Where Coffee Meets Community"` | 8 | Yes |
| Sampling (from top 50, one draw) | `"Brewed Beats for Comfort"` | 10 | Yes |

The two slogans diverged on the very first token. Before anything was written, the model's raw probabilities for step 1 gave a plain quote mark `"` `62.06%`, `"S` `25.87%`, and `"B` `2.12%` (`2.15%` among the top 50). Greedy took `"`, then `Where`, then `·Coffee`. The random draw landed on the thin `2%` slice for `"B`. Once `"B` joined the prompt, every subsequent call predicted continuations of `"B`, leading to `rew`, `ed`, `·Be`, `ats`, and `"Brewed Beats for Comfort"`. Across the whole 10-token reply, 5 of the 10 draws were not the top token.

A tempting assumption is that sampling makes the model "get creative" or change its mind inside. It does not. The model's raw scores on step 1 were identical in both runs. Because each chosen token gets appended to the prompt for the next call, a single unlikely draw early on steers the entire rest of the sentence down a new path.

### Temperature: stretching or flattening the gaps

What if you want variety, yet drawing a `2%` token on step 1 feels too wild? That is what temperature controls. **Temperature** is a number every score is divided by before softmax. Below 1, the top token gets even more of the probability. Above 1, the chances spread out.

Return to our tiny three-word example with raw scores `2.0` (`·tired`), `1.0` (`·great`), and `-1.0` (`·hungry`), and divide all three scores by three different temperatures before running softmax:

| Temperature | Scaled scores (`score / temp`) | `·tired` | `·great` | `·hungry` |
|---|---|---:|---:|---:|
| `0.1` (low) | `20.0, 10.0, -10.0` | `100.0%` | `0.0%` | `0.0%` |
| `1.0` (unchanged) | `2.0, 1.0, -1.0` | `70.5%` | `25.9%` | `3.5%` |
| `2.0` (high) | `1.0, 0.5, -0.5` | `54.7%` | `33.1%` | `12.2%` |

*(At temperature `0.1`, `·tired` calculates to `99.995%` and `·great` to `0.0045%`, which print as `100.0%` and `0.0%` at one decimal place.)*

Dividing by `0.1` is the same as multiplying every score by `10`. The one-point gap between `·tired` and `·great` stretches into a ten-point gap, and softmax turns a stretched gap into an overwhelming favorite. Dividing by `2.0` cuts every gap in half, letting `·great` climb to `33.1%` and `·hungry` rise from `3.5%` to `12.2%`.

Now apply that exact division to the real coffee-shop slogan's first step across all 65,536 scores of LFM2.5-230M:

| Temperature | `"` | `"S` | `"B` |
|---|---:|---:|---:|
| `1.0` | `62.06%` | `25.87%` | `2.12%` |
| `0.1` | `99.98%` | `0.02%` | `0.00%` |

Dividing the real scores by `0.1` pushed the leading quote mark from `62.06%` to `99.98%`, squeezing `"B` down to `0.00%` at two decimals.

Two persistent misconceptions vanish once you see that table:

- **Temperature does not make the model smarter or change its ranking.** Dividing positive and negative numbers by a positive temperature preserves their exact order. `·tired` stayed first at `0.1`, `1.0`, and `2.0`; `"` stayed ahead of `"S` and `"B` on the real model.
- **Temperature `0.1` does not mean "10 percent random."** On the real slogan's first step, `0.1` drove a `62.06%` leader up to `99.98%`, pushing random sampling very close to greedy picking.

**Check.** Suppose a model gives `·cat` a score of `3.0` and `·dog` a score of `2.0`. Can setting temperature to `2.0` make `·dog` more probable than `·cat`? No. Dividing both scores by `2.0` gives `1.5` and `1.0`, so `·cat` stays ahead; the higher temperature only shrinks the gap so `·dog` gets a larger share than before.

### In code: picking, temperature, and the low-temperature overflow trap

The two small plain-Python scripts below produced the exact spinner counts (`pick.py`) and temperature table (`temp.py`) above. A **seed** is a starting number that fixes a program's random draws, so a sampled run repeats on the same software:

```python
# pick.py
import random

probs = {" tired": 0.5, " great": 0.3, " hungry": 0.2}


def greedy(probs):
    return max(probs, key=probs.get)   # always the top choice


def sample(probs):                     # weighted random draw
    return random.choices(list(probs), list(probs.values()))[0]


print("greedy: ", *[greedy(probs).strip() for _ in range(6)])
random.seed(0)
draws = [sample(probs) for _ in range(1000)]
print("sampled:", *[w.strip() for w in draws[:6]])
for w in probs:
    print(f"  {w!r:9} drawn {draws.count(w):4} of 1000")
```

```text
$ python3 pick.py
greedy:  tired tired tired tired tired tired
sampled: hungry great tired tired great tired
  ' tired'  drawn  508 of 1000
  ' great'  drawn  302 of 1000
  ' hungry' drawn  190 of 1000
```

```python
# temp.py
import math


def softmax(scores, temperature=1.0):
    scaled = [s / temperature for s in scores]
    top = max(scaled)                  # shifting keeps all gaps
    powers = [math.exp(s - top) for s in scaled]
    total = sum(powers)
    return [p / total for p in powers]


words = [" tired", " great", " hungry"]
scores = [2.0, 1.0, -1.0]
for t in (0.1, 1.0, 2.0):
    ps = softmax(scores, t)
    row = "  ".join(f"{w.strip()} {p:6.1%}"
                    for w, p in zip(words, ps))
    print(f"temp {t}: {row}")
```

```text
$ python3 temp.py
temp 0.1: tired 100.0%  great   0.0%  hungry   0.0%
temp 1.0: tired  70.5%  great  25.9%  hungry   3.5%
temp 2.0: tired  54.7%  great  33.1%  hungry  12.2%
```

Subtracting `top = max(scaled)` inside `softmax()` prevents a real low-temperature crash. Dividing real scores like `21.0` by a small temperature makes `s / temperature` huge. `overflow_check.py` tests naive `math.exp(s / t)` against the max-shifted version on LFM2.5-230M's real extreme scores (`21.0`, `15.88`, `-14.06`):

```python
# overflow_check.py
import math

scores = [21.0, 15.88, -14.06]     # top 2 and min from LFM2.5
for t in (1.0, 0.1, 0.02):
    try:
        raw = [math.exp(s / t) for s in scores]
        status = f"ok (max exp {max(raw):.2e})"
    except OverflowError as err:
        status = f"OverflowError ({err})"
    scaled = [s / t for s in scores]
    top = max(scaled)
    safe = [math.exp(s - top) for s in scaled]
    print(f"temp {t:4} naive:  {status}")
    print(f"temp {t:4} stable: ok (max exp {max(safe):.1f})")
```

```text
$ python3 overflow_check.py
temp  1.0 naive:  ok (max exp 1.32e+09)
temp  1.0 stable: ok (max exp 1.0)
temp  0.1 naive:  ok (max exp 1.59e+91)
temp  0.1 stable: ok (max exp 1.0)
temp 0.02 naive:  OverflowError (math range error)
temp 0.02 stable: ok (max exp 1.0)
```

At `temperature = 0.02`, `21.0 / 0.02 = 1050`, which exceeds Python's 64-bit float range and raises `OverflowError`. Subtracting `max(scaled)` caps the largest exponent at `0` (`exp(0) = 1.0`) while keeping every score gap and every probability exact.

On the real model, `sample2.py` compares greedy against `temperature = 1.0, top_k = 50` (with seed `0` and the model's default repetition penalty explicitly turned off so only the picking rule changes), and `firststep.py` computes the exact first-step probabilities across all 65,536 scores at temperatures `1.0` and `0.1`:

```python
# sample2.py
import sys, textwrap, torch
from load import tok, model

Q = "Write a one-line slogan for a coffee shop."
msgs = [{"role": "user", "content": Q}]
ids = tok.apply_chat_template(
    msgs, add_generation_prompt=True,
    return_tensors="pt", tokenize=True)["input_ids"]
off = dict(repetition_penalty=1.0)   # override the file
rules = {
    "greedy": dict(do_sample=False, **off),
    "shipped": dict(do_sample=True, temperature=0.1,
                    top_k=50, repetition_penalty=1.05),
    "hot": dict(do_sample=True, temperature=1.0,
                top_k=50, **off)}
if len(sys.argv) > 2:
    torch.manual_seed(int(sys.argv[2]))
out = model.generate(ids, max_new_tokens=40,
                     **rules[sys.argv[1]])
new = out[0, ids.shape[1]:]
print(len(new), "tokens, last ID", int(new[-1]))
text = tok.decode(new, skip_special_tokens=True)
print(textwrap.fill(text, 56))
```

```text
$ python3 sample2.py greedy
8 tokens, last ID 7
"Where Coffee Meets Community"
$ python3 sample2.py hot 0
10 tokens, last ID 7
"Brewed Beats for Comfort"
```

```python
# firststep.py
import torch
from load import tok, model

Q = "Write a one-line slogan for a coffee shop."
msgs = [{"role": "user", "content": Q}]
ids = tok.apply_chat_template(
    msgs, add_generation_prompt=True,
    tokenize=True)["input_ids"]
with torch.no_grad():
    s = model(torch.tensor([ids])).logits[0, -1].float()
for t in (1.0, 0.1):
    p = torch.softmax(s / t, -1)
    top = torch.topk(p, 3)
    row = "  ".join(f"{tok.decode([int(i)])!r} {float(q):.2%}"
                    for q, i in zip(top.values, top.indices))
    print(f"temperature {t}: {row}")
```

```text
$ python3 firststep.py
temperature 1.0: '"' 62.06%  '"S' 25.87%  '"B' 2.12%
temperature 0.1: '"' 99.98%  '"S' 0.02%  '"B' 0.00%
```

*(Note that `pick.py`'s seeded draws and `sample2.py`'s seeded slogans reproduce identically on the same software stack; another Python or PyTorch version may draw different sequences for the same seed.)*

## Put it together

Between hitting Enter and reading an AI's reply, four steps run in sequence. A tokenizer cuts your text into reusable tokens, attaches leading spaces, adds a hidden start token, and passes only whole-number IDs to the model. One call to the model performs a fixed calculation that outputs one raw score for every token in its 65,536-piece vocabulary, repeating the exact same scores for the same input on the same laptop. Softmax, running outside the model, turns the gaps between those raw scores into positive probabilities adding up to 100 percent. An outer loop picks one token, appends it to the prompt, and calls the model again until the model predicts stop token ID 7 and the outer program halts. Different replies on a second ask come from that outer picking rule: greedy picking repeats the top token, sampling spins a weighted wheel by the chances, and temperature divides scores before softmax to sharpen or flatten the gaps without changing which token ranks first.

What remains open is everything around and inside that fixed calculation: how missing hidden tokens, chat wrappers, or unread settings files can suddenly break a reply; how the model turns token IDs into meaning; and what sits inside the calculation itself.

## Further reading

- [LiquidAI LFM2.5-230M model card](https://huggingface.co/LiquidAI/LFM2.5-230M): primary repository for the pinned open model used throughout the real runs.
- [PyTorch `torch.softmax` documentation](https://pytorch.org/docs/stable/generated/torch.softmax.html): standard numerical implementation of softmax over raw scores.
- [Hugging Face Transformers: Generation strategies](https://huggingface.co/docs/transformers/generation_strategies): reference for greedy decoding, sampling, top-k filtering, and temperature scaling.

## Revision history

| Revision | Date | Change | Reason |
|---|---|---|---|
| 1.0.0 | 2026-11-29 | Authored standalone Topic 1 Read companion under Model A+ and Teaching Voice 0.5.0, keeping the main path free of coding prerequisites and placing all Python and PyTorch listings in `In code` subsections. | Phase 2b Neon rework. |
