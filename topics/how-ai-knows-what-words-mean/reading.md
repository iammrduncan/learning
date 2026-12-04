# How AI Knows What Words Mean

> **Topic:** How AI Knows What Words Mean  
> **Web page:** https://hackersintheloop.org/learn/topics/how-ai-knows-what-words-mean/  
> **Quick study notes:** [notes.md](notes.md)  
> **Runnable code & quickstart:** [README.md](README.md)  
> **Printable PDF:** [how-ai-knows-what-words-mean.pdf](how-ai-knows-what-words-mean.pdf)  
> **Watch full lesson:** https://www.youtube.com/watch?v=6vwvsVmgwtc  
> **Watch In Code companion:** https://www.youtube.com/watch?v=3ss_6cK7FIo  
> **Discord community:** https://discord.gg/3Qs2uejUf9

An AI model never sees English letters. Every word enters as a whole number. So how does it know that `doctor` means `physician`, or that `Paris` goes with `France`?

Check two real results from LiquidAI's LFM2.5-230M, a small open model we ran on a laptop CPU. First, compare word pairs using the model's own learned numbers on a closeness scale up to `1`: `doctor` and `physician` score `0.58`, even though they share zero letters in the same spot, while `doctor` and `doctrine` score `0.13`. Similarly, `big` and `large` score `0.55`, against `big` and `bag` at `0.14`. Second, send in the incomplete sentence `The capital of France is`, and the model places `Paris` on top with a raw score of `21.0` (which turns into `95.2%` once converted into chances).

No hand-coded dictionary, thesaurus, or geography rule lives inside that model. Instead, four connected steps turn plain numbers into meaning and next-word predictions:

1. **Swap each word ID for a list of 1,024 numbers.** Before any math runs, each token ID looks up one row of a big learned table.
2. **Place related meanings close together, and adjust by context.** Training groups words with related meanings nearby regardless of spelling, and 14 repeated stages update each word's list using the words around it.
3. **Score how well two lists match using one operation.** Multiplying two equal-length lists pair by pair and adding up the products produces a single match score. Paris's real score of `21.0` is one single run of that operation.
4. **Repeat that exact operation across every learned grid.** Stacking rows into grids lets one repeated multiply-and-add rank all 65,536 next words at the end and build fresh lists inside all 83 weight matrices of the model, costing about 230 million multiply-adds per word.

Every main section below uses plain words, small examples you can inspect whole, and real numbers from LFM2.5-230M. No programming and no math beyond basic arithmetic are required. Programmers who want runnable Python and PyTorch code, including matrix orientation rules and a silent square-matrix bug, can read the optional **In code** subsections at the end of each section. The main text never depends on them.

## What you will be able to do

1. Explain how a token ID becomes a list of 1,024 unnamed numbers through a zero-math row lookup into one learned table.
2. Explain why learned number lists beat exact text matching and spelling, and show how 14 blocks separate a word like `bank` by surrounding context.
3. Compute a dot product on small lists, explain what positive, negative, and zero scores mean, and verify that Paris's score of `21.0` is one 1,024-pair dot product.
4. Explain how stacking rows into a weight matrix scores all 65,536 next tokens at once and turns one list into a new list (narrower, wider, or the same length) across all 83 weight matrices.
5. Count per-token weight-matrix arithmetic from matrix sizes: one multiply-add per weight, totaling 229,638,144 per token with 29 percent in the output layer alone.

## A word is a list of 1,024 numbers

Before the model computes anything, a helper program cuts your text into small reusable pieces and hands each piece a whole number. A **token** is a small piece of text, often a word or part of one, that the model reads and writes one at a time. A **token ID** is the whole number that stands for one token. The model only ever sees these numbers, never the text.

The model's very first step does zero arithmetic on those IDs. It treats each token ID strictly as a row address into a big table of learned numbers.

Start with a small four-row table holding three numbers in each row. Suppose we send in three token IDs: `2`, `3`, and `2` again.

| Token ID sent | Row fetched from table | Arithmetic performed |
|---|---|---|
| `2` | `[0.5, 0.4, -0.1]` | None (lookup only) |
| `3` | `[-0.3, 0.2, 0.2]` | None (lookup only) |
| `2` | `[0.5, 0.4, -0.1]` | None (exact same row) |

Three IDs went in, three lists of three numbers came out, and not a single multiplication or addition occurred. Whenever the same token ID appears again, lookup returns the exact same starting row.

A common assumption is that the ID number itself carries size or importance, as if token ID `5242` were worth more than token ID `10` or got multiplied inside the model. It does not. A token ID works like a locker number: locker `5242` is not bigger or more important than locker `10`. The number only tells the model which shelf to open.

Now scale that lookup table to LFM2.5-230M. Its **vocabulary** is every token the model can score: 65,536 of them for this model. The starting table therefore holds 65,536 rows, and every row holds 1,024 numbers. A **vector** is a fixed-length list of numbers. Inside this model, every token is represented by a vector of 1,024 numbers. An **embedding** is the starting list of 1,024 numbers the model looks up for a token ID from one big learned table, with no arithmetic yet.

When we sent `The capital of France is` (six tokens, including a hidden start token) into the real model on our laptop, stage one handed back six lists of 1,024 numbers, and every single entry matched the stored table rows bit for bit:

| Token piece | Token ID | First three numbers of its 1,024-number row |
|---|---:|---|
| `<\|startoftext\|>` | `1` | `0.0076, 0.0085, -0.001` |
| `The` | `1098` | `0.0527, 0.0184, -0.0344` |
| `·capital` | `5706` | `-0.033, 0.0505, 0.0184` |
| `·of` | `803` | `0.0386, 0.0197, -0.0295` |
| `·France` | `4481` | `-0.0356, 0.0069, -0.033` |
| `·is` | `856` | `0.0469, -0.0093, -0.0233` |

*(Here a centered dot `·` marks a space attached to the front of the piece.)*

Look up `·Paris` directly in that same table. Its token ID is `5242`, so the model opens row `5242` and reads 1,024 small positive and negative numbers:

- First five numbers: `-0.0315, 0.042, -0.028, -0.0197, -0.0162`
- Last number (slot 1,024): `-0.0183`

To the model, those 1,024 numbers are the entire starting representation of `·Paris`.

Seeing 1,024 numbers triggers an immediate question: which slot means "city", and which slot means "Europe"? None of them carry human labels. When we inspected the model's stored weights file, it named whole tables, their number format, and their row and column counts, never a single slot inside a row. That does not mean the numbers are random either. All of those stored numbers are **parameters**: the model's learned numbers, also called weights. Training sets them. Running the model only reads them. Training adjusted all 65,536 rows together until the model's next-word predictions improved, leaving every word with learned coordinates that the rest of the machine can multiply and add.

**Check.** If `·Paris` has token ID `5242` and `·of` has token ID `803`, how many multiplications does the embedding step perform on `5242`? Zero. The embedding step uses `5242` only as a row address to pull row `5242` straight out of the table.

### In code: looking up rows in Python and on LFM2.5-230M

In plain Python, our small four-row lookup is indexing a list of lists with zero arithmetic:

```python
# row_lookup.py
TABLE = [
    [0.0, 0.0, 0.0],       # row 0
    [0.1, -0.2, 0.3],      # row 1
    [0.5, 0.4, -0.1],      # row 2
    [-0.3, 0.2, 0.2],      # row 3
]

ids = [2, 3, 2]
picked = [TABLE[i] for i in ids]     # row lookup, zero math
for token_id, row in zip(ids, picked):
    print(f"ID {token_id} -> {row}")
print("same ID gives same row:", picked[0] == picked[2])
print(f"{len(ids)} IDs in -> {len(picked)} lists of"
      f" {len(picked[0])} numbers out")
```

```text
$ python3 -B row_lookup.py
ID 2 -> [0.5, 0.4, -0.1]
ID 3 -> [-0.3, 0.2, 0.2]
ID 2 -> [0.5, 0.4, -0.1]
same ID gives same row: True
3 IDs in -> 3 lists of 3 numbers out
```

Every real-model listing in the **In code** sections of this guide imports one shared loader, `load.py`, which loads the pinned revision of `LiquidAI/LFM2.5-230M` and its tokenizer via PyTorch and Hugging Face Transformers (`pip install torch transformers`):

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

Running `embed.py` confirms that the embedding layer's output equals `table[ids]` bit for bit, and `vector.py` prints Paris's token ID and slice of its 1,024 numbers:

```python
# embed.py
import torch
from load import tok, model

table = model.model.embed_tokens.weight
print("table:", table.shape[0], "rows of", table.shape[1])
ids = tok("The capital of France is").input_ids
with torch.no_grad():
    out = model.model.embed_tokens(torch.tensor([ids]))[0]
for pos, i in enumerate(ids):
    first = [round(float(v), 4) for v in out[pos, :3]]
    print(f"{tok.decode([i])!r:17} id {i:>5} -> {first} ...")
print("each list is its row of the table:",
      torch.equal(out, table[ids]))
```

```text
$ python3 embed.py
table: 65536 rows of 1024
'<|startoftext|>' id     1 -> [0.0076, 0.0085, -0.001] ...
'The'             id  1098 -> [0.0527, 0.0184, -0.0344] ...
' capital'        id  5706 -> [-0.033, 0.0505, 0.0184] ...
' of'             id   803 -> [0.0386, 0.0197, -0.0295] ...
' France'         id  4481 -> [-0.0356, 0.0069, -0.033] ...
' is'             id   856 -> [0.0469, -0.0093, -0.0233] ...
each list is its row of the table: True
```

```python
# vector.py
from load import tok, model

paris = tok(" Paris", add_special_tokens=False).input_ids[0]
v = model.model.embed_tokens.weight[paris].tolist()
print("' Paris' is token ID", paris)
print("its list holds", len(v), "numbers")
print("first five:", [round(n, 4) for n in v[:5]])
print("last one:  ", round(v[-1], 4))
```

```text
$ python3 vector.py
' Paris' is token ID 5242
its list holds 1024 numbers
first five: [-0.0315, 0.042, -0.028, -0.0197, -0.0162]
last one:   -0.0183
```

## Why lists of numbers beat plain text

Holding 1,024 numbers for every token looks elaborate at first glance. Why turn words into long numeric lists instead of comparing words directly as text?

Test what text comparison actually sees on three short notes and four word pairs:

| Exact text test | Input | Result | Why it fails meaning |
|---|---|---|---|
| Keyword `"doctor"` inside note | `"see a physician today"` | Miss | Same meaning, different spelling |
| Keyword `"doctor"` inside note | `"the doctor is in"` | Hit | Exact spelling match |
| Keyword `"doctor"` inside note | `"he doctored the photos"` | Hit | Same letters, unrelated meaning |
| Matching letters in same spot | `big` vs. `bag` | `2` letters | Spelling looks close; meanings differ |
| Matching letters in same spot | `big` vs. `large` | `0` letters | Same meaning, zero shared spots |
| Matching letters in same spot | `doctor` vs. `doctrine` | `4` letters | Shared prefix, unrelated meaning |
| Matching letters in same spot | `doctor` vs. `physician` | `0` letters | Same meaning, zero shared spots |

Plain text can only compare spelling. A typed word equals its exact letters and knows nothing about synonyms, translations, or related concepts.

Now compare those exact same pairs inside LFM2.5-230M's 65,536-row embedding table using **closeness**: a number measuring how alike two lists of numbers are, from 1 (pointing the same way) through 0 (unrelated) to -1 (opposite). (We unpack the arithmetic behind closeness in the next section.)

| Word pair | Matching letters in same spot | LFM2.5-230M vector closeness |
|---|---:|---:|
| `·doctor` vs. `·physician` | `0` | `0.58` |
| `·doctor` vs. `·doctrine` | `4` | `0.13` |
| `·big` vs. `·large` | `0` | `0.55` |
| `·big` vs. `·bag` | `2` | `0.14` |
| `·Mike` vs. `·Michael` | `2` | `0.43` |
| `·Mike` vs. `·Robert` | `0` | `0.22` |

The learned number lists reverse spelling. `·big` sits nearly four times closer to `·large` (`0.55`) than to `·bag` (`0.14`). `·doctor` sits more than four times closer to `·physician` (`0.58`) than to `·doctrine` (`0.13`). Even `·Mike` sits nearer `·Michael` (`0.43`) than `·Robert` (`0.22`). Keep that nickname finding scoped honestly: across seven nickname pairs checked on this model, six landed nearer their full name than another name, while `Dick`/`Richard` did not, and `·Liz`'s nearest rows were spelling neighbors such as `·Lic` and `·license`. Learned lists follow meaning mostly rather than spelling, though spelling still leaks in occasionally.

Inspecting the closest rows across all 65,536 entries of the embedding table makes the pattern even clearer:

| Target token | Same-word tokens (other capitalization or spacing) | Nearest 5 other rows in the 65,536-row table |
|---|---|---|
| `·Paris` | `'Paris'`, `' paris'` | `' París'`, `' London'`, `' Parigi'`, `' Berlin'`, `' France'` |
| `·doctor` | `' Doctor'` | `' doctors'`, `' physician'`, `' Doctors'`, `' dentist'`, `'医師'` (Japanese for doctor) |
| `·king` | `' King'`, `'King'` | `' kings'`, `' queen'`, `' rey'` (Spanish), `' emperor'`, `' Queen'` |

Notice two details in that table. First, the model stores separate rows for `' Paris'`, `'Paris'`, and `' paris'`, and training placed those separate tokens right next to each other. Second, close means related, not identical. `·London` and `·Berlin` are not `·Paris`, and `·queen` is not `·king`. Training grouped them nearby because they fill similar roles across sentences, alongside translations in Spanish, Italian, and Japanese.

One big puzzle remains: what about a single word with two distinct meanings, such as `bank`? Earlier we verified that token lookup returns the exact same 1,024-number row every time a token ID appears. When we fed four sentences ending in `·bank` (token ID `7493`) into LFM2.5-230M, the looked-up embedding row for `·bank` was bit-identical in all four sentences.

After lookup, however, every token's list travels through 14 repeated stages. A **block** is one repeated stage inside the model that updates every token's list using the surrounding words. This model stacks 14 of them. Those surrounding words are the **context**: the other words surrounding a word in the same prompt.

We caught the list sitting at the word `·bank` after all 14 blocks on four test sentences and measured their pairwise closeness:

| Sentence | `money` | `account` | `fished` | `boat` |
|---|---:|---:|---:|---:|
| `I put my money in the bank` (`money`) | `1.00` | `0.77` | `0.47` | `0.48` |
| `He opened an account at the bank` (`account`) | `0.77` | `1.00` | `0.52` | `0.53` |
| `We fished from the river bank` (`fished`) | `0.47` | `0.52` | `1.00` | `0.81` |
| `The boat drifted toward the bank` (`boat`) | `0.48` | `0.53` | `0.81` | `1.00` |

On these four sentences, the single starting list for `·bank` split into two clear groups. The two financial sentences (`money` and `account`) sat together at `0.77`. The two river sentences (`fished` and `boat`) sat together at `0.81`. Across financial versus river sentences, closeness dropped to `0.47` through `0.53`. Four plain letters (`b-a-n-k`) cannot represent both senses at once; a list of 1,024 numbers updated by context separates them cleanly.

**Check.** If you run `"I put my money in the bank"` and `"We fished from the river bank"` through LFM2.5-230M, is the list for `·bank` different right after embedding lookup, or only after the 14 blocks? Right after embedding lookup, both pull the exact same row (ID `7493`). The separation happens only after the 14 blocks rework each list using the surrounding words.

### In code: comparing spelling against learned vectors

In plain Python, `text_vs_meaning.py` reproduces the keyword search misses and letter-position overlaps:

```python
# text_vs_meaning.py
notes = [
    "see a physician today",
    "the doctor is in",
    "he doctored the photos",
]
for line in notes:
    print(f"{str('doctor' in line):5}  {line}")


def matching_spots(a, b):
    return sum(x == y for x, y in zip(a, b))


for a, b in (("big", "bag"), ("big", "large"),
             ("doctor", "doctrine"), ("doctor", "physician")):
    hits = matching_spots(a, b)
    print(f"{a} vs {b}: {hits} matching letters")
```

```text
$ python3 -B text_vs_meaning.py
False  see a physician today
True   the doctor is in
True   he doctored the photos
big vs bag: 2 matching letters
big vs large: 0 matching letters
doctor vs doctrine: 4 matching letters
doctor vs physician: 0 matching letters
```

On the real model, `pairs.py` and `near.py` normalize every row of `embed_tokens.weight` to equal overall strength (`E / E.norm(dim=1, keepdim=True)`) before taking dot products, and `context.py` hooks both `embed_tokens` and `lm_head` to compare `·bank` before and after the 14 blocks:

```python
# pairs.py
import torch
from load import tok, model
torch.set_grad_enabled(False)

E = model.model.embed_tokens.weight.float()
E = E / E.norm(dim=1, keepdim=True)    # even out the sizes
def row(word):
    return E[tok(word, add_special_tokens=False).input_ids[0]]
for a, b in [(" big", " large"), (" big", " bag"),
             (" doctor", " physician"),
             (" doctor", " doctrine"),
             (" Mike", " Michael"), (" Mike", " Robert")]:
    print(f"{a!r:9} vs {b!r:12} closeness"
          f" {float(row(a) @ row(b)):.2f}")
```

```text
$ python3 pairs.py
' big'    vs ' large'     closeness 0.55
' big'    vs ' bag'       closeness 0.14
' doctor' vs ' physician' closeness 0.58
' doctor' vs ' doctrine'  closeness 0.13
' Mike'   vs ' Michael'   closeness 0.43
' Mike'   vs ' Robert'    closeness 0.22
```

```python
# near.py
import torch
from load import tok, model
torch.set_grad_enabled(False)

E = model.model.embed_tokens.weight.float()
E = E / E.norm(dim=1, keepdim=True)    # even out the sizes
for word in [" Paris", " doctor", " king"]:
    i = tok(word, add_special_tokens=False).input_ids[0]
    close = (E @ E[i]).topk(12).indices.tolist()[1:]
    names = [tok.decode([j]) for j in close]
    same = [n for n in names if n.strip().lower()
            == word.strip().lower()]
    other = [n for n in names if n not in same][:5]
    print(f"{word!r}  same word: {' '.join(map(repr, same))}")
    print(f"   nearest: {' '.join(map(repr, other))}")
```

```text
$ python3 near.py
' Paris'  same word: 'Paris' ' paris'
   nearest: ' París' ' London' ' Parigi' ' Berlin' ' France'
' doctor'  same word: ' Doctor'
   nearest: ' doctors' ' physician' ' Doctors' ' dentist' '医師'
' king'  same word: ' King' 'King'
   nearest: ' kings' ' queen' ' rey' ' emperor' ' Queen'
```

```python
# context.py
import torch
from load import tok, model
torch.set_grad_enabled(False)

S = {"money":   "I put my money in the bank",
     "account": "He opened an account at the bank",
     "fished":  "We fished from the river bank",
     "boat":    "The boat drifted toward the bank"}
seen = {}                      # listen in: first and last step
model.model.embed_tokens.register_forward_hook(
    lambda m, inp, out: seen.update(row=out[0, -1]))
model.lm_head.register_forward_hook(
    lambda m, inp, out: seen.update(h=inp[0][0, -1]))
rows, H = [], []
for s in S.values():
    model(tok(s, return_tensors="pt").input_ids)
    rows.append(seen["row"])   # ' bank' looked up
    h = seen["h"].float()      # ' bank' after the blocks
    H.append(h / h.norm())     # even out the sizes
print("looked-up ' bank' list same in all four:",
      all(torch.equal(r, rows[0]) for r in rows))
print(" " * 9 + "".join(f"{k:>9}" for k in S))
for k, a in zip(S, H):
    print(f"{k:>9}" + "".join(f"{float(a @ b):9.2f}"
                              for b in H))
```

```text
$ python3 context.py
looked-up ' bank' list same in all four: True
             money  account   fished     boat
    money     1.00     0.77     0.47     0.48
  account     0.77     1.00     0.52     0.53
   fished     0.47     0.52     1.00     0.81
     boat     0.48     0.53     0.81     1.00
```

## Multiply pairs, add them up: the dot product

Lists of numbers let related words sit near one another. Now look at the exact piece of arithmetic that compares two equal-length lists and powers every weight matrix in the model.

A **dot product** works in two steps: multiply two equal-length lists pair by pair, then add up all the products. The single number you get scores how well the two lists match.

Notice what comes out: two lists go in, and one single number comes out. If you stopped after multiplying matching slots, you would still hold a list. Adding all those pair products together collapses the whole comparison into one match score.

See what that score means on four tiny three-number examples compared against one fixed target list, `[2, -1, 0]`:

| Case | Candidate list | Pair votes (target × candidate) | Dot product (sum) | Meaning |
|---|---|---|---:|---|
| `match` | `[3, -2, 0]` | `[+6, +2, 0]` | `+8` | Active signs match; strong agreement |
| `clash` | `[-3, 2, 0]` | `[-6, -2, 0]` | `-8` | Active signs oppose; strong clash |
| `abstain` | `[0, 0, 5]` | `[0, 0, 0]` | `0` | Nonzero only where target is zero; no vote |
| `cancel` | `[1, 2, 0]` | `[+2, -2, 0]` | `0` | Up-vote and down-vote balance to zero |

Think of every matching pair as a vote:

- **Same signs vote up.** Positive times positive is positive (`2 × 3 = +6`), and negative times negative is also positive (`-1 × -2 = +2`).
- **Opposite signs vote down.** Positive times negative pulls the total down (`2 × -3 = -6`).
- **Bigger numbers cast louder votes.** A `6` moves the total three times as far as a `2`.
- **A zero on either side abstains.** Even a large `5` in slot 3 contributes `0` when the target holds `0` in slot 3.

Two tempting misconceptions dissolve right on that small table:

- **"A match score counts how many numbers are equal."** Look at `match` (`[3, -2, 0]`) against `[2, -1, 0]`. The only equal pair is the two zeros in slot 3, which cast no vote at all. Slots 1 and 2 are unequal (`2` vs. `3`, `-1` vs. `-2`), yet the score hits `+8`. Signs and sizes in the same slots decide the score, not equality.
- **"A score of zero means something failed."** Zero means the up-votes and down-votes balanced out: no overall agreement and no overall disagreement. That happens both when no pair overlaps (`abstain`) and when positive and negative votes cancel (`cancel`: `+2` plus `-2` equals `0`). Across 1,024 pairs in a real model, cancelling out is the usual way two unrelated lists land near zero.

Now carry that exact voting recipe straight onto LFM2.5-230M on the prompt `The capital of France is`. The **output layer** is the final stage of the model, which matches a token's finished list against every row of the vocabulary table to produce 65,536 raw scores. Those outputs are **scores**: the raw numbers the model gives every possible next token, also called logits.

We listened in right before the output layer and caught the last token's 1,024-number list. Wait: the last typed word in `The capital of France is` is `·is`. Why would matching the list for `·is` against `·Paris` produce a giant positive score? Because after 14 blocks, that last slot no longer holds the raw lookup row for `·is`. The blocks reworked it using `The`, `·capital`, `·of`, and `·France` so that it lines up with the token that should follow.

Multiply that finished 1,024-number list pair by pair against Paris's row of the output table (token ID `5242`), and sum all 1,024 pair votes:

| Slot | Last token's finished list | Paris's output row (ID 5242) | Pair vote (product) |
|---|---:|---:|---:|
| Slot 1 | `-0.5469` | `-0.0315` | `+0.0172` |
| Slot 2 | `4.5938` | `0.0420` | `+0.1929` |
| Slot 3 | `-0.8633` | `-0.0280` | `+0.0241` |
| Slots 4 to 1,024 | 1,021 more numbers | 1,021 more numbers | 1,021 more votes |
| **Sum of all 1,024 votes** | **Our dot product** | **Model's Paris score** | **`21.0` (exact match)** |

Look closely at the third column. Paris's output row opens with `-0.0315`, `0.0420`, and `-0.0280`: the exact same starting numbers we pulled from the embedding lookup table earlier. This model shares one single 65,536-row table for both input lookup and final scoring. Adding all 1,024 pair votes lands on `21.0`, matching LFM2.5-230M's raw score for `·Paris` identically.

One last distinction connects this section back to the previous one. Earlier we compared `·doctor` and `·physician` using **closeness**. Closeness is this exact same dot product after first scaling both lists to the same overall strength, so a list cannot win by holding larger numbers alone. When choosing the next token, however, the model ranks candidates by the **raw dot product**, not closeness. On `The capital of France is`, ranking by closeness instead of raw dot product would actually change the runner-up order, moving `·Bordeaux` from fourth place up to second ahead of `·Re`.

**Check.** Against the target `[2, -1, 0]`, which candidate scores higher under a dot product: `[1, -1, 9]` or `[4, 0, 0]`? `[4, 0, 0]` wins with `8` (`2 × 4 = 8`) against `3` (`2 × 1 + (-1 × -1) + 0 × 9 = 3`). The `9` sits in slot 3 where the target holds `0`, so it abstains.

### In code: the dot product in Python and on Paris's score

In plain Python, `vote_dot.py` runs the exact four vote cases against `[2, -1, 0]`:

```python
# vote_dot.py
def dot(a, b):
    total = 0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


target = [2, -1, 0]
candidates = {
    "match":   [3, -2, 0],     # same signs in active slots
    "clash":   [-3, 2, 0],     # opposite signs
    "abstain": [0, 0, 5],      # nonzero only where target is 0
    "cancel":  [1, 2, 0],      # +2 and -2 balance to 0
}
for label, vec in candidates.items():
    votes = [target[i] * vec[i] for i in range(len(target))]
    print(f"{label:7} {str(vec):11} votes {str(votes):11}"
          f" -> {dot(target, vec)}")
```

```text
$ python3 -B vote_dot.py
match   [3, -2, 0]  votes [6, 2, 0]   -> 8
clash   [-3, 2, 0]  votes [-6, -2, 0] -> -8
abstain [0, 0, 5]   votes [0, 0, 0]   -> 0
cancel  [1, 2, 0]   votes [2, -2, 0]  -> 0
```

On the real model, `dot.py` catches the input `h` entering `lm_head`, pulls row `5242` (`' Paris'`), and runs `(h * row).sum()`:

```python
# dot.py
import torch
from load import tok, model
torch.set_grad_enabled(False)  # we only read

P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
seen = {}                      # what the output layer receives
model.lm_head.register_forward_hook(
    lambda m, inp, out: seen.update(h=inp[0]))
with torch.no_grad():
    logits = model(ids).logits
h = seen["h"][0, -1]           # last position: 1,024 numbers
paris = tok(" Paris", add_special_tokens=False).input_ids[0]
row = model.lm_head.weight[paris]   # Paris's row: 1,024 numbers
print("h", tuple(h.shape), " row", tuple(row.shape),
      " id", paris)
for a, b in zip(h[:3].tolist(), row[:3].tolist()):
    print(f"  {a:8.4f} x {b:8.4f} = {a * b:7.4f}")
print("  ... 1,021 more pairs")
score = (h * row).sum()        # multiply pairs, add them up
print("our dot product:    ", float(score))
print("model's Paris score:", float(logits[0, -1, paris]))
```

```text
$ python3 dot.py
h (1024,)  row (1024,)  id 5242
   -0.5469 x  -0.0315 =  0.0172
    4.5938 x   0.0420 =  0.1929
   -0.8633 x  -0.0280 =  0.0241
  ... 1,021 more pairs
our dot product:     21.0
model's Paris score: 21.0
```

## One list against 65,536 rows, and all 83 weight matrices

One dot product scored `·Paris`. To pick the next word, the model scores every piece in its 65,536-token vocabulary. It does that by stacking rows on top of one another into a single grid.

A **matrix** is a rectangular grid of numbers arranged into rows and columns. A **row** is one horizontal line of numbers across a grid. In a weight matrix, each row matches the input length and produces one output number. A **weight matrix** is a grid of learned numbers inside the model. Every row matches the input list to produce one number of the output. Finally, **matrix multiplication** means running one list against every row of a grid, taking one dot product per row, to produce a list of answers.

### Job 1: ranking candidates to pick the next word

Stack our three candidate lists (`clash`, `abstain`, and `match`) as three rows of a small grid, and score `[2, -1, 0]` against every row:

- Row 0 (`[-3, 2, 0]`): `-8`
- Row 1 (`[0, 0, 5]`): `0`
- Row 2 (`[3, -2, 0]`): `+8` (highest score, winner)

Now run that exact row-by-row dot product on LFM2.5-230M's output table: 65,536 rows of 1,024 numbers each. Every single one of the 65,536 outputs matches the real model's raw scores bit for bit:

| Rank | Token piece | Vocabulary row | Raw dot product score |
|---:|---|---:|---:|
| 1 | `·Paris` | `5242` | `21.00` |
| 2 | `·Re` | `1416` | `15.88` |
| 3 | `·Strasbourg` | `51596` | `15.69` |
| 4 | `·Bordeaux` | `40642` | `15.31` |
| 5 | `·Lyon` | `26969` | `15.12` |

No special geography module or rule list waits at the end of the model. `·Paris` wins because its row earned the highest dot product out of 65,536 rows.

### Job 2: building a brand-new list (a projection)

Inside the 14 blocks, that exact same grid operation performs a second job. Instead of picking one winning row, the model keeps every row's answer in order as a brand-new list. A **projection** means using a weight matrix to turn one list of numbers into a new list, which can be longer, shorter, or the same length.

Test this on a small input list, `[4, 1, 3]`, sent through two different grids whose rows ask readable questions:

| Grid | Rows | Output list | Length change |
|---|---|---|---|
| Narrowing grid (2 rows) | Row 0 `[1, 1, 1]` ("total?"), Row 1 `[1, 0, -1]` ("first minus last?") | `[8, 1]` | `3` numbers in -> `2` out |
| Widening grid (4 rows) | `[1, 1, 1]`, `[1, 0, -1]`, `[0, 2, 0]`, `[-1, 1, 1]` | `[8, 1, 2, 0]` | `3` numbers in -> `4` out |

Notice two things. First, every row has to match the input's length (`3` numbers here) because each row multiplies pair by pair against the whole input. Second, everyday speech makes "projection" sound like shrinking a 3D object down into a 2D shadow, yet inside an AI model a projection can narrow, widen, or keep the same length. The number of rows in the matrix decides the new list's length.

Now check a real widening weight matrix inside block 0 of LFM2.5-230M. It holds 2,560 rows, each 1,024 numbers long, turning every token's 1,024 numbers into 2,560 numbers. We caught the input and output on `The capital of France is` and computed every single row dot product by hand for the last token:

| Output slot | Row dot product | Real layer output |
|---|---:|---:|
| Slot 0 | `0.3555` | `0.3555` (exact match) |
| Slot 1 | `-0.3008` | `-0.3008` (exact match) |
| Slot 2,559 | `0.0962` | `0.0962` (exact match) |
| All 2,560 slots | Checked individually | `2,560` of `2,560` bit-identical |

Keep one boundary straight when moving from our small grid to block 0: our tiny rows asked readable questions on purpose ("what is the total?"). Training set all 2,560 rows of the real matrix automatically, and nobody can read a plain English question off any one of them.

### All 83 weight matrices run the exact same operation

A model's internal blueprint gives its weight matrices plenty of different names, so it is natural to assume each stage invents its own kind of math. We checked every weight matrix in LFM2.5-230M during one run of `The capital of France is`. All **83 of 83** weight matrices computed this exact row-by-row dot product, with nothing added afterward, changing only the input and output lengths:

| Role (illustrated by block 2 and the output layer) | Input length | Output length |
|---|---:|---:|
| Two square block projections | `1,024` | `1,024` |
| Two narrowing block projections | `1,024` | `512` |
| Two widening block projections | `1,024` | `2,560` |
| One return projection | `2,560` | `1,024` |
| Output layer (vocabulary table) | `1,024` | `65,536` |

Smaller steps still sit between those weight matrices, such as rescaling each list and letting tokens exchange information across context. On a short prompt like ours, however, these 83 weight matrices perform almost all of the model's arithmetic.

**Check.** One weight matrix inside block 2 holds `512` rows, each `1,024` numbers long. How many numbers go in for one token, and how many come out? `1,024` numbers go in (matching each row's length), and `512` numbers come out (one dot product per row).

### In code: matrices, batching, why PyTorch writes `x @ W.T`, and the silent square-matrix bug

First, here is our small plain-Python ranking and projection script (`grid_projection.py`), followed by the three real-model proofs (`rank.py`, `rows.py`, and `project.py`):

```python
# grid_projection.py
def dot(a, b):
    total = 0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


def apply_grid(grid, vec):
    return [dot(row, vec) for row in grid]


target = [2, -1, 0]
candidates = [[-3, 2, 0], [0, 0, 5], [3, -2, 0]]
scores = apply_grid(candidates, target)
print("rank scores:", scores,
      "winner: row", scores.index(max(scores)))

narrow = [[1, 1, 1], [1, 0, -1]]         # 3 in -> 2 out
widen = [[1, 1, 1], [1, 0, -1],
         [0, 2, 0], [-1, 1, 1]]          # 3 in -> 4 out
sample = [4, 1, 3]
print("narrow (3 -> 2):", apply_grid(narrow, sample))
print("widen  (3 -> 4):", apply_grid(widen, sample))
```

```text
$ python3 -B grid_projection.py
rank scores: [-8, 0, 8] winner: row 2
narrow (3 -> 2): [8, 1]
widen  (3 -> 4): [8, 1, 2, 0]
```

```python
# rank.py
import torch
from load import tok, model
torch.set_grad_enabled(False)  # we only read

P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
seen = {}
model.lm_head.register_forward_hook(
    lambda m, inp, out: seen.update(h=inp[0]))
with torch.no_grad():
    logits = model(ids).logits
h = seen["h"][0, -1]           # (1024,)
E = model.lm_head.weight       # (65536, 1024): a row per token
scores = h @ E.T               # 65,536 dot products at once
print("h", tuple(h.shape), "@ E.T", tuple(E.T.shape),
      "->", tuple(scores.shape))
print("equals the model's scores:",
      torch.equal(scores, logits[0, -1]))
emb = model.model.embed_tokens.weight
print("same table as the embeddings:",
      E.data_ptr() == emb.data_ptr())
for s, i in zip(*torch.topk(scores.float(), 5)):
    t = tok.decode([int(i)])
    print(f"  {t!r:14} row {int(i):>5}  score {float(s):5.2f}")
```

```text
$ python3 rank.py
h (1024,) @ E.T (1024, 65536) -> (65536,)
equals the model's scores: True
same table as the embeddings: True
  ' Paris'       row  5242  score 21.00
  ' Re'          row  1416  score 15.88
  ' Strasbourg'  row 51596  score 15.69
  ' Bordeaux'    row 40642  score 15.31
  ' Lyon'        row 26969  score 15.12
```

```python
# rows.py
import torch
from load import tok, model

P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
w1 = model.model.layers[0].feed_forward.w1
seen = {}
w1.register_forward_hook(
    lambda m, inp, out: seen.update(x=inp[0], y=out))
with torch.no_grad():
    model(ids)
x, y, W = seen["x"], seen["y"], w1.weight
print("x", tuple(x.shape), " W", tuple(W.shape),
      " y", tuple(y.shape))
with torch.no_grad():
    print("x @ W.T equals the layer's output:",
          torch.equal(x @ W.T, y))
    v = x[0, -1]               # the last token's 1,024 numbers
    for j in (0, 1, 2559):
        d = W[j] @ v           # row j of W, dotted with v
        print(f"  output {j:>4}: row {j:>4} . v ="
              f" {float(d):7.4f}   layer gave"
              f" {float(y[0, -1, j]):7.4f}")
```

```text
$ python3 rows.py
x (1, 6, 1024)  W (2560, 1024)  y (1, 6, 2560)
x @ W.T equals the layer's output: True
  output    0: row    0 . v =  0.3555   layer gave  0.3555
  output    1: row    1 . v = -0.3008   layer gave -0.3008
  output 2559: row 2559 . v =  0.0962   layer gave  0.0962
```

```python
# project.py
import torch
from load import tok, model

P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
names = {m: n.removeprefix("model.")
         for n, m in model.named_modules()
         if isinstance(m, torch.nn.Linear)}
seen = []                      # (matrix, input, output)
for m in names:
    m.register_forward_hook(
        lambda m, inp, out: seen.append((m, inp[0], out)))
with torch.no_grad():
    model(ids)
    same = sum(torch.equal(x @ m.weight.T, y)
               for m, x, y in seen)
print(same, "of", len(seen),
      "weight matrices: output == x @ W.T")
print("biases added:", sum(m.bias is not None for m in names))
for m, x, y in seen:
    n, a, b = names[m], x.shape[-1], y.shape[-1]
    if n.startswith("layers.2.") or n == "lm_head":
        print(f"  {n:28} {a:>5} in -> {b:>5} out")
```

```text
$ python3 project.py
83 of 83 weight matrices: output == x @ W.T
biases added: 0
  layers.2.self_attn.q_proj     1024 in ->  1024 out
  layers.2.self_attn.k_proj     1024 in ->   512 out
  layers.2.self_attn.v_proj     1024 in ->   512 out
  layers.2.self_attn.out_proj   1024 in ->  1024 out
  layers.2.feed_forward.w1      1024 in ->  2560 out
  layers.2.feed_forward.w3      1024 in ->  2560 out
  layers.2.feed_forward.w2      2560 in ->  1024 out
  lm_head                       1024 in -> 65536 out
```

Every PyTorch snippet above writes `x @ W.T` instead of `x @ W`. Understanding why pulls together four practical programming rules: **batching**, **shape checks**, **the transpose side rule**, and **the silent square-matrix trap**. Three terms carry those rules:

- A **batch** is several independent prompts stacked into one array so a single model call processes them together.
- A **column** is one vertical line of numbers running down a grid at the same slot in every row.
- A **transpose** is the exact same grid read on its side so rows become columns and columns become rows, with no number changed. PyTorch writes it `.T`.

Run `matmul_shapes.py` in plain Python to inspect all four mechanics whole before touching PyTorch:

```python
# matmul_shapes.py
def dot(a, b):
    total = 0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


def transpose(grid):
    cols = range(len(grid[0]))
    return [[row[c] for row in grid] for c in cols]


def list_first(vec, grid):         # vec meets each column
    rows = range(len(grid))
    cols = range(len(grid[0]))
    return [sum(vec[r] * grid[r][c] for r in rows)
            for c in cols]


# Batching: two lists through the same rows never mix
W = [[1, 1, 1], [1, 0, -1]]
xs = [[4, 1, 3], [0, 2, 5]]
batch = [[dot(row, x) for row in W] for x in xs]
alone = [dot(row, xs[1]) for row in W]
print("batch:", batch,
      " list 1 alone == batch[1]:", alone == batch[1])

# Length check: indexed loop crashes; zip drops silently
a, b = [2, 0, 1], [3, 5]
try:
    dot(a, b)
except IndexError as err:
    print("indexed loop:", type(err).__name__, "-", err)
print("zip pairs (2 of 3):", list(zip(a, b)))

# Side rule: grid-first (rows) vs list-first (columns)
G = [[1, 2, 3], [4, 5, 6]]         # 2 rows of 3
GT = transpose(G)                  # 3 rows of 2, same numbers
v = [1, 0, 1]
print("grid-first (rows):      ", [dot(row, v) for row in G])
print("list-first (columns):   ", list_first([1, 1], G))
print("list-first on G.T:      ", list_first(v, GT))

# Square-matrix trap: identical 2x2 size, different answers
S = [[1, 2], [0, 1]]
ST = transpose(S)
u = [3, 4]
s_out = [dot(row, u) for row in S]
st_out = [dot(row, u) for row in ST]
same_shape = (len(S), len(S[0])) == (len(ST), len(ST[0]))
print("square stored: ", S, "->", s_out)
print("square flipped:", ST, "->", st_out,
      "same shape:", same_shape)
```

```text
$ python3 -B matmul_shapes.py
batch: [[8, 1], [7, -5]]  list 1 alone == batch[1]: True
indexed loop: IndexError - list index out of range
zip pairs (2 of 3): [(2, 3), (0, 5)]
grid-first (rows):       [4, 10]
list-first (columns):    [5, 7, 9]
list-first on G.T:       [4, 10]
square stored:  [[1, 2], [0, 1]] -> [11, 4]
square flipped: [[1, 0], [2, 1]] -> [3, 10] same shape: True
```

Look at what each section establishes, paired with its real PyTorch run on LFM2.5-230M:

1. **Batching never mixes prompts inside a weight matrix.** Sending France and Spain together (`(2, 6, 1024)`) into block 0's `w1` gives the exact same 12 token answers whether computed in one batch, flattened to `(12, 1024)`, or run one token at a time on our laptop in `bfloat16` (note that `batch.py` prints "each row" meaning each stacked token list, not a weight row of `w1`):

```python
# batch.py
import torch
from load import tok, model

texts = ["The capital of France is",
         "The capital of Spain is"]
ids = tok(texts, return_tensors="pt").input_ids
w1 = model.model.layers[0].feed_forward.w1
seen = {}
w1.register_forward_hook(
    lambda m, inp, out: seen.update(x=inp[0]))
with torch.no_grad():
    model(ids)
x, W = seen["x"], w1.weight    # x: batch, position, width
with torch.no_grad():
    batch = x @ W.T            # every row at once
    rows = batch.reshape(12, 2560)
    alone = [x[b, t] @ W.T for b in range(2) for t in range(6)]
    flat = x.reshape(12, 1024) @ W.T   # the same 12 rows
print("x", tuple(x.shape), "@ W.T", tuple(W.T.shape),
      "->", tuple(batch.shape))
print("each row alone == its row in the batch:",
      all(torch.equal(a, r) for a, r in zip(alone, rows)))
print("flat", tuple(flat.shape), "== batch:",
      torch.equal(flat, rows))
```

```text
$ python3 batch.py
x (2, 6, 1024) @ W.T (1024, 2560) -> (2, 6, 2560)
each row alone == its row in the batch: True
flat (12, 2560) == batch: True
```

2. **Why `x @ w1` crashes with `(12x1024 and 2560x1024)` and why `x @ w1.T` fixes it.** Unlike Python's `zip()` (which silently drops unmatched trailing numbers), PyTorch checks inner lengths upfront. Notice the side rule from `matmul_shapes.py`: grid-first pairs a list with **rows** (`[4, 10]`), while list-first (`@`) pairs the left list with **columns** of the right grid (`[5, 7, 9]`). Because PyTorch `nn.Linear` stores one row per output (`w1` has shape `(2560, 1024)`), writing `x @ w1` pairs each 1,024-number token list against `w1`'s 2,560-tall columns and crashes (flattening `2 prompts × 6 tokens` into `12` rows). Transposing (`w1.T`, shape `(1024, 2560)`) turns the stored rows into columns without changing any weight, so `x @ w1.T` computes the exact row dot products:

```python
# match.py
import textwrap, torch
from load import model

ff = model.model.layers[0].feed_forward
w1 = ff.w1.weight              # (2560, 1024)
w2 = ff.w2.weight              # (1024, 2560)
x = torch.zeros(2, 6, 1024, dtype=torch.bfloat16)
tries = {"x @ w1.T":        lambda: x @ w1.T,
         "x @ w1.T @ w2.T": lambda: x @ w1.T @ w2.T,
         "x @ w1":          lambda: x @ w1,
         "x @ w1.T @ w1.T": lambda: x @ w1.T @ w1.T}
for label, f in tries.items():
    try:
        print(f"{label:16} -> {tuple(f().shape)}")
    except RuntimeError as e:
        print(f"{label:16} -> RuntimeError:")
        print(textwrap.fill(str(e), 58, initial_indent="    ",
                            subsequent_indent="    "))
```

```text
$ python3 match.py
x @ w1.T         -> (2, 6, 2560)
x @ w1.T @ w2.T  -> (2, 6, 1024)
x @ w1           -> RuntimeError:
    mat1 and mat2 shapes cannot be multiplied (12x1024 and
    2560x1024)
x @ w1.T @ w1.T  -> RuntimeError:
    mat1 and mat2 shapes cannot be multiplied (12x2560 and
    1024x2560)
```

3. **The silent square-matrix bug.** Shape checks compare sizes only. Twenty of LFM2.5-230M's 83 weight matrices are square `(1024, 1024)`. Flipping a square matrix on its side leaves its shape `(1024, 1024)`, passes every check silently, and computes dot products against columns instead of stored rows. Watch one single flipped matrix in block 0 destroy Paris:

```python
# flip.py
import torch
from load import tok, model

P = "The capital of France is"
ids = tok(P, return_tensors="pt").input_ids
def top3():
    with torch.no_grad():
        p = torch.softmax(model(ids).logits[0, -1].float(), -1)
    v, i = torch.topk(p, 3)
    return "  ".join(f"{tok.decode([int(t)])!r} {float(q):.1%}"
                     for q, t in zip(v, i))

W = model.model.layers[0].conv.out_proj.weight   # (1024, 1024)
print("as stored: ", top3())
with torch.no_grad():
    W.copy_(W.T.clone())       # read it the wrong way round
print("shape now: ", tuple(W.shape))
print("transposed:", top3())
```

```text
$ python3 flip.py
as stored:  ' Paris' 95.2%  ' Re' 0.6%  ' Strasbourg' 0.5%
shape now:  (1024, 1024)
transposed: ' and' 27.7%  ' is' 8.4%  ' in' 7.0%
```

Across all 20 square matrices tested one at a time in our research probes, 9 replaced `·Paris` as the top token and 11 kept `·Paris` first at reduced confidence (`18.8%` to `89.0%`); every single flip degraded the prediction with zero exception raised. Catching a silent transpose bug requires comparing numerical outputs against a trusted reference that does not share the suspect code (the original checkpoint for weight conversion, or PyTorch's built-in `nn.Linear` for a custom implementation), alongside unit tests on non-square matrices so any flipped axis crashes immediately.

## Counting the work: 230 million multiply-adds per word

Because every weight matrix runs the exact same row-by-row dot product, counting the arithmetic comes down to one simple unit. A **multiply-add** is one multiplication added into a running total. A dot product of 1,024 pairs takes 1,024 multiply-adds.

Count the multiply-adds on a tiny grid with 3 rows of 2 numbers (6 weights total) processing two tokens of 2 numbers each:

| Step | Input token | Output list | Multiply-adds so far |
|---|---|---|---:|
| Token 1 | `[5, 7]` | `[5, 7, 12]` | `6` (one per weight) |
| Token 2 | `[1, 2]` | `[1, 2, 3]` | `12` (`6` weights × `2` tokens) |

Every learned weight in a matrix participates in exactly one multiply-add for every token that passes through. Multiply a matrix's row count by its row length, and you have its per-token cost.

Add up `rows × row length` across all 83 weight matrices of LFM2.5-230M:

| Quantity (calculated from LFM2.5-230M matrix sizes) | Exact count |
|---|---:|
| Weight matrices | `83` |
| Multiply-adds per token (all 83 matrices) | `229,638,144` |
| Output layer alone (`65,536 × 1,024`) | `67,108,864` (`29%`) |
| Other 82 block matrices combined | `162,529,280` (`71%`) |
| Total model parameters (learned weights) | `229,693,184` |

Two numbers jump off that table. First, the per-token multiply-add count (`229,638,144`) nearly equals the total parameter count (`229,693,184`). Nearly every learned number in the model sits inside one of those 83 weight matrices and gets multiplied once per token (the `55,040` gap sits outside weight matrices in small rescaling lists and short filters). Meanwhile, the shared 65,536-row table is counted once in parameters, read with zero arithmetic during input lookup, and multiplied once per token at the output layer.

Second, a common guess is that the output layer must represent a tiny slice of work since it is only 1 matrix out of 83. Counting `65,536 × 1,024` overturns that intuition: **29 percent** (`67,108,864` multiply-adds) of all per-token weight-matrix work happens in that single final vocabulary matrix alone.

Keep two honest limits in mind for that `229,638,144` count. It is calculated from matrix sizes, not a speed or timing measurement on any chip. And it omits smaller steps plus context-length-dependent arithmetic (such as attention comparisons across earlier tokens), which stay small on short prompts and grow as prompts stretch into thousands of tokens.

**Check.** A weight matrix has `4` rows of `3` numbers (`12` weights total). How many multiply-adds does it take to process `5` tokens? `60` multiply-adds (`12` weights × `5` tokens, one multiply-add per weight per token).

### In code: counting multiply-adds in Python and on LFM2.5-230M

In plain Python, `count_ops.py` increments a counter inside the innermost multiply-add line:

```python
# count_ops.py
grid = [
    [1, 0],
    [0, 1],
    [1, 1],
]                                  # 3 rows of 2 -> 6 weights
tokens = [[5, 7], [1, 2]]          # 2 tokens, 2 numbers each
ops = 0
for vec in tokens:
    out = []
    for row in grid:
        total = 0
        for i in range(len(vec)):
            total += row[i] * vec[i]
            ops += 1               # one multiply-add
        out.append(total)
    print(f"token {vec} -> {out}  multiply-adds: {ops}")
weights = sum(len(row) for row in grid)
print(f"weights: {weights}  tokens: {len(tokens)}"
      f"  multiply-adds: {ops}")
```

```text
$ python3 -B count_ops.py
token [5, 7] -> [5, 7, 12]  multiply-adds: 6
token [1, 2] -> [1, 2, 3]  multiply-adds: 12
weights: 6  tokens: 2  multiply-adds: 12
```

On the real model, `work.py` sums `in_features * out_features` across all 83 `torch.nn.Linear` modules and compares the total against `model.parameters()`:

```python
# work.py
import torch
from load import model

mats = [m for m in model.modules()
        if isinstance(m, torch.nn.Linear)]
per_token = sum(m.in_features * m.out_features for m in mats)
head = model.lm_head.in_features * model.lm_head.out_features
params = sum(p.numel() for p in model.parameters())
print("weight matrices:         ", len(mats))
print(f"multiply-adds per token:  {per_token:,}")
print(f"  in the output layer:    {head:,}")
print(f"parameters:               {params:,}")
```

```text
$ python3 work.py
weight matrices:          83
multiply-adds per token:  229,638,144
  in the output layer:    67,108,864
parameters:               229,693,184
```

## Put it together

An AI model captures word meaning and predicts `Paris` after `France` without hand-coded dictionaries or grammar rules. Each token ID acts strictly as a row address into a 65,536-row table, returning a starting vector of 1,024 unnamed numbers chosen by training, with zero arithmetic performed yet. Unlike spelling, those learned lists cluster words by meaning (`doctor` near `physician` at `0.58`, `big` near `large` at `0.55`), and 14 blocks update each list using its surrounding context so a word like `bank` separates into financial versus river senses. Inside every weight matrix, one voting operation runs over and over: a dot product multiplies two equal-length lists pair by pair and adds up the votes. Paris's real score of `21.0` is one 1,024-pair dot product, the output layer runs that match across all 65,536 rows to pick Paris, and all 83 of 83 weight matrices run that exact same operation to build new lists, costing 229,638,144 multiply-adds per token with 29 percent in the output layer alone.

What remains open beyond this guide is what sits *between* those 83 weight matrices inside each of the 14 blocks (how tokens actually share context with one another), how training updates all 230 million weights from data, and how storing those numbers in two bytes versus four bytes affects model size and accuracy.

## Further reading

- [LiquidAI LFM2.5-230M model card](https://huggingface.co/LiquidAI/LFM2.5-230M): primary repository for the pinned open model used across all real runs.
- [PyTorch `torch.nn.Linear` documentation](https://pytorch.org/docs/stable/generated/torch.nn.Linear.html): official specification of stored weight shape `(out_features, in_features)` and `y = xA^T + b`.
- [PyTorch `torch.matmul` documentation](https://pytorch.org/docs/stable/generated/torch.matmul.html): broadcasting rules for batched `@` matrix multiplication.

## Revision history

| Revision | Date | Change | Reason |
|---|---|---|---|
| 1.0.0 | 2026-11-29 | Authored standalone Topic 3 Read companion under Model A+ and Teaching Voice 0.5.0, unifying embedding lookup and linear algebra from zero on a non-programmer main path and placing all Python and PyTorch listings (including `x @ W.T` and the silent square-matrix bug) strictly inside `In code` subsections. | Phase 2b Wave 2 Neon rework. |
