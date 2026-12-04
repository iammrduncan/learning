# How the KV Cache Works

> **Topic:** How the KV Cache Works  
> **Web page:** https://hackersintheloop.org/learn/topics/how-the-kv-cache-works/  
> **Quick study notes:** [notes.md](notes.md)  
> **Runnable code & quickstart:** [README.md](README.md)  
> **Printable PDF:** [how-the-kv-cache-works.pdf](how-the-kv-cache-works.pdf)  
> **Watch full lesson:** https://www.youtube.com/watch?v=O4H1uAj3kAM  
> **Watch In Code companion:** https://www.youtube.com/watch?v=EttVD2AXgPc  
> **Discord community:** https://discord.gg/3Qs2uejUf9

We asked a real open AI model on a laptop, LiquidAI's LFM2.5-230M, to complete `The capital of Spain is`, and it answered `' Paris'` with a 95.22 percent probability. Nothing was wrong with its learned weights. When we sent the full Spain prompt cleanly, the exact same model answered `' Madrid'` at 93.66 percent.

What went wrong was the model's saved conversation memory, called its **KV cache** (the key-value cache kept by attention blocks for every token seen so far, growing by one token at every step). That shortcut exists for a big practical reason. Writing a 64-piece reply from a 21-piece prompt by re-reading everything on every step pushed **3,360 tokens** through LFM2.5-230M. Saving earlier work in a **cache** (saved earlier work a model keeps between steps of one reply, so earlier tokens are not recomputed; it belongs to one conversation) pushed only **84 tokens** through the model, forty times fewer tokens, and produced the exact same 64-token reply.

| Real run on LFM2.5-230M | What happened | Why it matters |
|---|---|---|
| 64-token reply without cache | `3,360` tokens processed | Re-reads every earlier word on every step |
| 64-token reply with cache | `84` tokens processed (`40x` fewer), exact same 64 tokens | Earlier work stays valid and needs zero recomputation |
| Spain's final word `' is'` + France's cache | Answers `' Paris'` at `95.22%` | The cache replaces earlier words; mix-ups fool the model |

Why does an AI not have to re-read your entire chat for every word it types, why does long chat memory still keep growing, and what happens when its saved memory gets mixed up?

Every main section below answers those questions in plain language using small inspectable examples and real runs from LFM2.5-230M, with no coding prerequisites. Programmers who want runnable Python and PyTorch code can read the optional **In code** subsections at the end of each section.

## What you will be able to do

1. Explain why a causal language model can save earlier work and process one new token per step without changing a single word of the reply (`3,360` vs. `84` tokens processed on LFM2.5-230M).
2. Contrast growing attention memory (keys and values saved for every token so far) with a fixed conv window (last 3 positions only), and explain why long chats consume tens of millions of numbers.
3. Diagnose a stale-cache bug (Spain's final token plus France's cache returning `' Paris'` at 95.22 percent) and explain why a cache belongs strictly to one conversation.
4. Sort every number inside a running AI model into its lifetime: frozen weights (shared), temporary activations (one call), or cache (one conversation).

## Why earlier work never changes

An AI model writes one **token** at a time (a small piece of text, often a word or part of one, that the model reads and writes one at a time) inside a **loop**: call the model, pick one token, add it to the end of the input, and call again, until a stop token appears.

If the outer program sends the entire growing prompt back into the model on every pass, the repeated work piles up rapidly. See the cost on a small five-step number game starting from the three numbers `3, 1, 4`. At each step, the rule adds up all numbers seen so far and appends the last digit of that total as the next number.

| Approach on `[3, 1, 4]` for 5 steps | Numbers processed each step | Total additions | Output sequence |
|---|---|---:|---|
| Redo from scratch every step | `3`, then `4`, `5`, `6`, `7` | `25` | `[3, 1, 4, 8, 6, 2, 4, 8]` |
| Remember each total (a cache) | `3` once, then `1`, `1`, `1`, `1` | `7` | `[3, 1, 4, 8, 6, 2, 4, 8]` |

Keeping the running total cut the work from `25` additions down to `7` without altering a single number in the output. Any data a running system carries from one call to the next is its **state**: data a running model carries from one call to the next, such as its saved conversation memory.

Wait: adding numbers is easy, yet in a real language model, does adding word 22 at the end not change how the model understood words 1 through 21?

In a standard left-to-right language model like LFM2.5-230M, the answer is no. Every block inside the model obeys a strict one-way look-back rule (called a causal rule): each token can read information only from itself and earlier tokens, never from tokens that come after it. Because word 21 is never allowed to look forward at word 22, every calculation already completed for tokens 1 through 21 stays valid forever once computed.

We tested that rule directly on LFM2.5-230M over 64 greedy steps starting from the 21-token chat prompt `What is the capital of France? Answer in one sentence.`

| Strategy on LFM2.5-230M (64 steps) | Tokens sent per call | Total tokens sent | Same 64 output tokens? |
|---|---|---:|---|
| Redo everything (no cache) | `21, 22, 23, ... 84` | `3,360` | Baseline |
| Remember in cache | `21` on step 0, then `1` per step for 63 steps | `84` (`40x` fewer) | Yes (exact match) |

Forty times fewer tokens went through the model, and not one of the 64 generated tokens changed. Notice what that number measures honestly: `3,360` versus `84` is **40 times fewer tokens processed**, not automatically 40 times faster wall-clock time on every machine. On a short prompt on a laptop CPU, reading all 459 MB of model weights from memory on every step dominates total wall time (`24.3` seconds recomputing against `19.3` seconds cached on our laptop). As prompts grow into hundreds or thousands of tokens, avoiding redundant token work becomes indispensable.

**Check.** A prompt has 100 tokens, and a model generates 50 reply tokens with a cache turned on. How many tokens are sent into the model across all 50 calls? `149` tokens: `100` tokens on step 0, plus `1` new token on each of the remaining `49` steps (versus `6,225` tokens if you re-sent everything each step).

### In code: redoing versus remembering in Python and PyTorch

First, `redo.py` runs the small running-total example in plain Python with zero external libraries. Notice that this small example illustrates redo-vs-remember work counts, not the real model's internal arithmetic:

```python
# redo.py
prompt = [3, 1, 4]
def step(prev, t):                # one token's work:
    return prev + t               # its running total

def redo(n):                      # resend everything
    seq, work = list(prompt), 0
    for _ in range(n):
        total = 0
        for t in seq:
            total = step(total, t); work += 1
        seq.append(total % 10)
    return seq, work

def remember(n):                  # keep each result: a cache
    seq, cache, work, new = list(prompt), [0], 0, list(prompt)
    for _ in range(n):
        for t in new:
            cache.append(step(cache[-1], t)); work += 1
        new = [cache[-1] % 10]
        seq += new
    return seq, work

for name, f in (("redo", redo), ("remember", remember)):
    seq, work = f(5)
    print(f"{name:8} tokens {seq}  work {work}")
```

```text
$ python3 redo.py
redo     tokens [3, 1, 4, 8, 6, 2, 4, 8]  work 25
remember tokens [3, 1, 4, 8, 6, 2, 4, 8]  work 7
```

Now run the exact same comparison on LFM2.5-230M with `saved.py`. Passing `use_cache=True` returns `out.past_key_values`, which is fed back into the next call alongside a single-token tensor `nxt`:

```python
# saved.py
import torch
from load import tok, model

Q = "What is the capital of France? Answer in one sentence."
msgs = [{"role": "user", "content": Q}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt")["input_ids"]

def run(steps, keep):
    cache, new, sent, toks = None, ids, 0, []
    for _ in range(steps):
        with torch.no_grad():
            out = model(new, past_key_values=cache,
                        use_cache=keep)
        sent += new.shape[1]
        nxt = out.logits[0, -1].argmax().view(1, 1)
        toks.append(int(nxt))
        if keep:              # remember: cache + one token
            cache, new = out.past_key_values, nxt
        else:                 # redo: resend everything
            new = torch.cat([new, nxt], 1)
    return toks, sent

redo, remember = run(64, False), run(64, True)
print("64 steps, redo:     tokens sent", redo[1])
print("64 steps, remember: tokens sent", remember[1])
print("same 64 tokens:", redo[0] == remember[0])
```

```text
$ python3 saved.py
64 steps, redo:     tokens sent 3360
64 steps, remember: tokens sent 84
same 64 tokens: True
```

## Why attention memory grows (and conv stays at three)

In the tiny running-total game above, one single number was enough to summarize everything earlier. A real language model cannot collapse a whole conversation into one number, because later words need to reach back to specific details from earlier sentences.

What a block has to save in its cache depends strictly on how far back that block looks. Compare two small look-back rules running on `[3, 1, 4]`, sending one new token per step after step 0:

- **Rule A** looks back at *every* token seen so far (counting how many earlier numbers beat the newest one). Because any earlier token might matter, Rule A must keep every token in a growing list.
- **Rule B** looks back only at the *last three* tokens (taking the last digit of their sum). Because older tokens can never be read again, Rule B drops the oldest item and keeps a rolling window of three.

| Step | Tokens sent | Rule A kept (looks at all) | Rule B kept (looks at last 3) |
|---:|---:|---:|---:|
| 0 | `3` | `3` | `3` |
| 1 | `1` | `4` | `3` |
| 2 | `1` | `5` | `3` |
| 3 | `1` | `6` | `3` |
| 4 | `1` | `7` | `3` |

LFM2.5-230M is a hybrid model containing both look-back styles in one machine:

- **6 attention blocks:** **Attention** is a mixer that lets each token pull information from every earlier token, weighted by content. Just like Rule A, an attention block cannot throw away old tokens. For every token seen so far, it saves **keys and values**: the two summaries an attention block saves for every token so far, so each new token can look back at them. That growing store of keys and values is the **KV cache**.
- **8 conv blocks:** **Conv** is a mixer that blends each token with the two tokens just before it (short for convolution). Just like Rule B, a conv block never looks beyond its immediate neighborhood, so it keeps a fixed **conv state**: the fixed three-position window a conv block keeps between calls, holding the numbers it blends next.

Watch both caches live inside LFM2.5-230M as it answers `What is the capital of France? Answer in one sentence.` (21 prompt tokens, 8 reply tokens ending on `<|im_end|>`):

| Step | Tokens sent | Picked token | Attention block 2 keys saved | Conv block 0 window saved |
|---:|---:|---|---:|---:|
| 0 | `21` | `'The'` | `21` tokens | `3` positions |
| 1 | `1` | `' capital'` | `22` tokens | `3` positions |
| 2 | `1` | `' of'` | `23` tokens | `3` positions |
| 3 | `1` | `' France'` | `24` tokens | `3` positions |
| 4 | `1` | `' is'` | `25` tokens | `3` positions |
| 5 | `1` | `' Paris'` | `26` tokens | `3` positions |
| 6 | `1` | `'.'` | `27` tokens | `3` positions |
| 7 | `1` | `'<\|im_end\|>'` | `28` tokens | `3` positions |

Every single step adds one slot to attention's keys (and an equal slot to its values), climbing from 21 to 28, while conv's saved window stays locked at 3 positions the entire time.

Now look at what that split means for memory as a chat grows long. From LFM2.5-230M's stored dimensions, we calculated the exact raw stored number counts (excluding runtime allocator overhead):

- Each new token adds `6,144` numbers across the 6 attention blocks (`12,288` bytes per token in two-byte storage).
- All 8 conv blocks together hold `24,576` numbers total (`49,152` bytes in two-byte storage), no matter how long the chat runs.

| Conversation length | Attention KV cache (6 blocks) | Conv state (8 blocks) | Total cache numbers |
|---:|---:|---:|---:|
| `28` tokens (short reply) | `172,032` | `24,576` | `196,608` |
| `10,000` tokens (long chat) | `61,440,000` | `24,576` | `61,464,576` |

At 10,000 tokens, the conv state is still a tiny constant under 25,000 numbers, while attention's KV cache alone swells past **61.4 million numbers** (about 123 MB of raw two-byte values), more than a quarter as many numbers as the model's entire 229.7 million learned weights, for a single active chat. That steady linear growth in attention's KV cache is why long conversations and many simultaneous users fill up memory so rapidly.

**Check.** If a conversation doubles from 5,000 tokens to 10,000 tokens on LFM2.5-230M, what happens to the size of the attention KV cache and the conv state? The attention KV cache doubles (from 30,720,000 numbers to 61,440,000 numbers), while the conv state stays completely unchanged at 24,576 numbers.

### In code: inspecting growing attention keys and fixed conv states

First, `lookback.py` runs Rule A against Rule B in plain Python, and `cache_size.py` computes LFM2.5-230M's exact raw cache counts from its config dimensions:

```python
# lookback.py
everything = []                   # every token so far
window = []                       # only the last three
new = [3, 1, 4]                   # the prompt
for step in range(5):
    for t in new:
        everything.append(t)
        window = (window + [t])[-3:]
    # rule A reads every token: how many beat the newest?
    a = sum(1 for t in everything if t > everything[-1])
    # rule B reads the last three: their sum, last digit
    b = sum(window) % 10
    print(f"step {step} sent {len(new)} | A kept "
          f"{len(everything)} says {a} | B kept {len(window)}"
          f" says {b}")
    new = [b]
```

```text
$ python3 lookback.py
step 0 sent 3 | A kept 3 says 0 | B kept 3 says 8
step 1 sent 1 | A kept 4 says 0 | B kept 3 says 3
step 2 sent 1 | A kept 5 says 2 | B kept 3 says 5
step 3 sent 1 | A kept 6 says 1 | B kept 3 says 6
step 4 sent 1 | A kept 7 says 1 | B kept 3 says 4
```

```python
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
```

```text
$ python3 cache_size.py
attention per token: 6,144 numbers (12,288 bytes)
conv fixed total:    24,576 numbers (49,152 bytes)
at     28 tokens: attn    172,032  conv 24,576  total    196,608
at 10,000 tokens: attn 61,440,000  conv 24,576  total 61,464,576
```

Now inspect the real PyTorch `DynamicCache` returned by `LFM2.5-230M` in `cache.py`. Notice `cache.layers[2].keys` has shape `(1, 8, n, 64)` (1 prompt, 8 key-value groups, `n` tokens so far, 64 numbers per group) while `cache.layers[0].conv_states[0]` stays `(1, 1024, 3)` (1 prompt, width 1,024, last 3 positions):

```python
# cache.py
import torch
from load import tok, model

Q = "What is the capital of France? Answer in one sentence."
msgs = [{"role": "user", "content": Q}]
ids = tok.apply_chat_template(
    msgs, add_generation_prompt=True,
    return_tensors="pt", tokenize=True)["input_ids"]
cache, new = None, ids                   # first call: the prompt
for step in range(40):
    with torch.no_grad():
        out = model(new, past_key_values=cache, use_cache=True)
    cache = out.past_key_values          # kept for the next call
    nxt = int(out.logits[0, -1].argmax())
    keys = cache.layers[2].keys          # attention block 2
    conv = cache.layers[0].conv_states[0]  # conv block 0
    print(f"{step} in {new.shape[1]:>2} {tok.decode([nxt])!r:12}"
          f" keys {tuple(keys.shape)} conv {tuple(conv.shape)}")
    if nxt == 7:
        break
    new = torch.tensor([[nxt]])          # next call: one token
```

```text
$ python3 cache.py
0 in 21 'The'        keys (1, 8, 21, 64) conv (1, 1024, 3)
1 in  1 ' capital'   keys (1, 8, 22, 64) conv (1, 1024, 3)
2 in  1 ' of'        keys (1, 8, 23, 64) conv (1, 1024, 3)
3 in  1 ' France'    keys (1, 8, 24, 64) conv (1, 1024, 3)
4 in  1 ' is'        keys (1, 8, 25, 64) conv (1, 1024, 3)
5 in  1 ' Paris'     keys (1, 8, 26, 64) conv (1, 1024, 3)
6 in  1 '.'          keys (1, 8, 27, 64) conv (1, 1024, 3)
7 in  1 '<|im_end|>' keys (1, 8, 28, 64) conv (1, 1024, 3)
```

## Why every chat needs its own cache

Because a cached call sends only the single newest token, the model never re-reads the earlier prompt. The cache does not merely speed up earlier words; it **replaces** them. Whatever conversation built the cache is the only history the model can see.

Watch what happens when two prompts share the exact same length and differ by just one token:

- France prompt (6 tokens): `<|startoftext|>`, `The`, `·capital`, `·of`, `·France`, `·is`
- Spain prompt (6 tokens): `<|startoftext|>`, `The`, `·capital`, `·of`, `·Spain`, `·is`

Run the full Spain prompt cleanly on LFM2.5-230M, and the top predictions are `' Madrid'` (`93.66%`), `' Barcelona'` (`1.72%`), and `':'` (`0.92%`). Now build a cache from France's first five tokens (`<|startoftext|> The capital of France`), then hand the model Spain's final token (`' is'`) paired with France's cache:

| Run on LFM2.5-230M | Top 1 | Top 2 | Top 3 |
|---|---|---|---|
| Full Spain prompt | `' Madrid'` (`93.66%`) | `' Barcelona'` (`1.72%`) | `':'` (`0.92%`) |
| Full France prompt | `' Paris'` (`95.22%`) | `' Re'` (`0.57%`) | `' Strasbourg'` (`0.47%`) |
| Spain's `' is'` + France's 5-token cache | `' Paris'` (`95.22%`) | `' Re'` (`0.57%`) | `' Strasbourg'` (`0.47%`) |

Spain answered `' Paris'` with France's exact probabilities down to the fourth decimal place. No error fired, because both prompts were the same length and every tensor size matched cleanly. As far as the model could tell, it had been asked about France.

A plausible mistake is thinking two chats can share one cache slot whenever their lengths match. They cannot. A cache is part of the model's input, standing in for the exact earlier words. Every new conversation must start with an empty cache, and two users' caches must never cross unless they share an identical token-for-token prefix.

### Three lifetimes inside every running AI model

Putting the cache next to the rest of a running model gives a clean three-way rule that sorts every number inside an AI system:

| Kind of numbers | Who made it | How long it lives | Safe to share across chats? |
|---|---|---|---|
| **Parameters** (weights) | Training (`229.7M` stored numbers) | While the model is loaded (read-only) | Yes, safely shared by every user |
| **Activations** | One forward call (`1.5M` at 6 tokens; `85M` at 352 tokens) | One call, then dropped | No, temporary scratchpad per call |
| **Cache** (KV cache and conv state) | The reply loop, step by step | One conversation | Never across different prompts; start empty |

**Parameters** are the model's learned numbers, also called weights (training sets them; running the model only reads them). An **activation** is temporary scratchpad numbers the model computes during one call, such as a block's output (made fresh each call, then dropped). The **cache** is saved earlier work kept across the steps of one conversation.

Keep those three lifetimes separate, and you know immediately what can be shared across users (weights), what disappears when a call ends (activations), and what grows with chat length and must stay isolated per conversation (the cache).

**Check.** Two users open simultaneous chat sessions on the same server running one copy of LFM2.5-230M. Which numbers can both users safely share, and which must each user keep separately? Both users safely share the single read-only copy of the 229.7 million weights (parameters), while each user needs their own separate KV cache and conv state (and each call creates its own temporary activations).

### In code: reproducing the stale-cache bug in Python and PyTorch

First, `session.py` illustrates the ownership rule in plain Python without naming any real runtime: keying a cache dictionary by word count causes France's 5-word cache to answer Spain's 5-word prompt (`Paris Paris`), whereas keying by conversation ID returns `Paris Madrid`:

```python
# session.py
capitals = {"France": "Paris", "Spain": "Madrid"}

def model(words):                 # reads every word it is given
    for w in words:
        if w in capitals:
            return capitals[w]

caches = {}                       # kept between requests
def serve(key, words):
    earlier = caches.setdefault(key, words[:-1])
    return model(earlier + words[-1:])   # cache + last word

fr = "The capital of France is".split()
es = "The capital of Spain is".split()
print("keyed by length:      ",
      serve(len(fr), fr), serve(len(es), es))
caches.clear()
print("keyed by conversation:",
      serve("chat 1", fr), serve("chat 2", es))
```

```text
$ python3 session.py
keyed by length:       Paris Paris
keyed by conversation: Paris Madrid
```

Now reproduce the exact same bug on real `LFM2.5-230M` in `stale.py`. `fr[:, :-1]` builds a cache for France's first five tokens; passing `es[:, -1:]` (Spain's `' is'`) with `past_key_values=cache` returns `' Paris'` without raising any warning or error:

```python
# stale.py
import torch
from load import tok, model

def ids(text):
    return tok(text, return_tensors="pt").input_ids
def top(out):
    return tok.decode([int(out.logits[0, -1].argmax())])

fr = ids("The capital of France is")
es = ids("The capital of Spain is")
with torch.no_grad():
    print("Spain, whole prompt:  ", repr(top(model(es))))
    cache = model(fr[:, :-1], use_cache=True).past_key_values
    out = model(es[:, -1:], past_key_values=cache)
    print("Spain, France's cache:", repr(top(out)))
```

```text
$ python3 stale.py
Spain, whole prompt:   ' Madrid'
Spain, France's cache: ' Paris'
```

## Put it together

An AI does not re-read your entire chat for every word it writes because each token in a causal language model only looks backward. Adding a new word leaves all earlier calculations valid, so saving them in a cache lets LFM2.5-230M process `84` tokens instead of `3,360` across a 64-token reply (`40x` fewer tokens) while returning the exact same 64 tokens.

What each block saves mirrors how far back it looks: LFM2.5-230M's 6 attention blocks store keys and values for every token so far (`6,144` numbers per token, growing past `61.4 million` numbers at 10,000 tokens), while its 8 conv blocks keep a fixed 3-position window (`24,576` numbers regardless of length). Because the cache stands in for every earlier word in the chat, passing Spain's final word with France's cache answers `' Paris'` at 95.22 percent. Share the frozen weights, drop activations after every call, and give every conversation its own fresh cache.

## Further reading

- Hugging Face Transformers documentation: *Generation with cache* (`DynamicCache` and `past_key_values`).
- Hugging Face Transformers source (`transformers/models/lfm2/modeling_lfm2.py`, causal attention masking and `Lfm2ShortConv` conv-state windowing).
- `LiquidAI/LFM2.5-230M` repository `config.json` (`layer_types`, `num_key_value_heads`, `conv_L_cache`).

## Revision history

| Revision | Date | Change | Reason |
|---|---|---|---|
| 1.0.0 | 2026-11-29 | Authored standalone Voice 0.5.0 Topic `T-how-the-kv-cache-works` covering causal look-back (`3,360` vs. `84` tokens), growing attention KV cache vs. fixed 3-position conv state (`21 -> 28`, `61.4M` at 10,000 tokens), the Spain-to-Paris stale-cache bug, and the three lifetimes close, with all code isolated inside **In code** subsections. | Wave 2 Model A+ topic authoring (#16, #68). |
| 1.0.1 | 2026-11-29 | Replaced undefined `bfloat16` jargon in main-path memory bullets with `"in two-byte storage"` (M3). | Cold independent review #83. |
