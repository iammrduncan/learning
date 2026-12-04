# Inside an AI Model

> **Topic:** Inside an AI Model  
> **Web page:** https://hackersintheloop.org/learn/topics/inside-an-ai-model/  
> **Quick study notes:** [notes.md](notes.md)  
> **Runnable code & quickstart:** [README.md](README.md)  
> **Printable PDF:** [inside-an-ai-model.pdf](inside-an-ai-model.pdf)  
> **Watch full lesson:** https://www.youtube.com/watch?v=fZnxfQnZ7Fg  
> **Watch In Code companion:** https://www.youtube.com/watch?v=WSoI1D377yQ  
> **Discord community:** https://discord.gg/3Qs2uejUf9

Open up a modern AI model and you find hundreds of millions of stored numbers. What is that machine actually made of, where do its 230 million numbers live, and does chatting with it change them?

Two popular assumptions fail the moment you inspect a real model. First, because modern AI models are famous for attention, most people guess that attention accounts for the bulk of the model's numbers. We inspected a real open model on a laptop CPU, LiquidAI's LFM2.5-230M, which stores 229,693,184 learned numbers. Attention holds only 8.2 percent of them (18,874,368 numbers). Nearly half (47.9 percent, or 110,100,480 numbers) sit inside per-token feed-forward stages, and nearly a third (29.2 percent, or 67,108,864 numbers) sit inside one shared lookup table used at both ends of the model.

Second, because a chat assistant remembers what you told it three messages ago, most people assume that chatting updates those stored numbers. When we copied all 132 stored pieces of LFM2.5-230M, generated three full replies, and compared every single number against the copies, zero of its 229,693,184 numbers changed. Every piece came back bit-identical. What actually changes during a chat is a temporary scratchpad of working numbers computed fresh for each call (about 1.5 million numbers for a 6-token prompt, climbing to about 85 million for a 352-token prompt) and dropped as soon as the call finishes.

Four stops take us through the whole machine:

1. **Follow one prompt through 14 blocks.** Watch six numbered prompt pieces travel through every stage from entrance to exit.
2. **Open one block.** See how tokens first share context with earlier tokens and then rework their own numbers alone, adding each update back onto what came in.
3. **Count where all 229.7 million numbers live.** See why feed-forward parts hold nearly half, how one shared table serves both ends, and why summing saved labels double-counts 67 million numbers.
4. **Separate permanent weights from temporary activations.** See why stored weights stay frozen while you chat, and how a chat app still remembers your earlier messages.

Every main section below uses plain words, small examples seen whole, and real numbers from LFM2.5-230M. No programming or math beyond arithmetic is required. Programmers who want runnable Python and PyTorch code, tensor shapes, dotted weight paths, and three silent PyTorch bugs can read the optional **In code** subsections at the end of each section; the main text does not depend on them.

## What you will be able to do

1. Trace a prompt through the model's 14-block pipeline and explain why list width stays fixed until the output layer.
2. Explain the two jobs inside every block: context sharing in a mixer (local 3-token conv versus full-reach attention), per-token feed-forward widening and narrowing, and residual add-backs.
3. Account for where the 229,693,184 learned numbers sit, explain weight tying, and diagnose why summing saved labels inflates the count to 296,802,048.
4. Separate frozen stored weights from temporary activations that grow with prompt length, and explain why chatting changes zero weights even when the assistant refers back to earlier turns.

## Following one prompt through 14 blocks

Before text reaches the model, a tokenizer turns it into whole-number token IDs. For the prompt `The capital of France is`, LFM2.5-230M receives six token IDs (`1, 1098, 5706, 803, 4481, 856`), including a hidden start token at the front. What happens to those six numbers inside the model?

They enter a **pipeline**: a chain of stages where each stage hands its output directly to the next stage. At the entrance, each token ID fetches its **embedding**: the list of 1,024 numbers looked up for a token ID from a shared learned table. Six token IDs become six lists of 1,024 numbers.

Those six lists then travel through 14 repeated stages. Each repeated stage is a **block**: one repeated stage that reworks every token's list of numbers. This model stacks 14 of them, interleaving two kinds: eight local conv blocks (short for convolution, which blend each token with nearby tokens) and six attention blocks (which let each token draw from every earlier token). When we listened in on every stage of LFM2.5-230M during a real laptop run on `The capital of France is`, here is what left each stage:

| Stage | Kind | What leaves this stage |
|---|---|---|
| Entry lookup | Shared table | 6 lists of 1,024 numbers |
| Blocks 0 and 1 | 2 local conv (convolution) blocks | 6 lists of 1,024 numbers |
| Blocks 2, 4, 6, 8, 10, 12 | 6 attention blocks (interleaved) | 6 lists of 1,024 numbers |
| Blocks 3, 5, 7, 9, 11, 13 | 6 more local conv blocks (interleaved) | 6 lists of 1,024 numbers |
| Final norm | Rescaling | 6 lists of 1,024 numbers |
| Output layer | Vocabulary scoring | 6 sets of 65,536 raw scores |

Notice two things right away. First, LFM2.5-230M is a hybrid design: instead of making all 14 blocks identical, it interleaves 8 local conv blocks (positions 0, 1, 3, 5, 7, 9, 11, and 13) with 6 attention blocks (positions 2, 4, 6, 8, 10, and 12).

Second, six lists of 1,024 numbers enter block 0, and six lists of 1,024 numbers still leave block 13. A natural reaction is to wonder what 14 blocks accomplished if the size stayed fixed from start to finish. The *count* of numbers per token stays fixed at 1,024, while the *values* inside every list are rewritten at every block. Each block refines every token's list using context from the prompt and hands the updated lists down the chain.

After block 13 finishes, the lists pass through the **final norm**: a last rescaling of each token's list after the last block so all lists sit at a steady overall size before scoring. Across 14 rounds of updates, numbers in a list can drift large or small; the final norm shrinks or stretches each list back to a steady scale and multiplies each entry by a learned scaling factor.

Only at the very end does the width change. The **output layer** is the last stage, which turns each token's finished list into one raw score for every token in the vocabulary. For our six-token prompt, the output layer produces six separate sets of 65,536 raw scores, one set after every prompt token. When generating a reply, the software reads the sixth and last set (the scores after `is`), where `Paris` takes top place at 95.22 percent once converted into chances.

**Check.** In a 14-block pipeline running a 6-token prompt, which single stage changes each token's list length from 1,024 numbers to 65,536 numbers? The output layer at the exit. Every block and the final norm take 6 lists of 1,024 numbers in and pass 6 lists of 1,024 numbers out.

### In code: tracing the pipeline, batched tensor shapes, and silent wrong-axis slicing

Every real-model script in the **In code** sections imports one shared loader, `load.py`, pinned to commit `40cb2ad3b3044d5a41eee083a6103c8b523afa45` of `LiquidAI/LFM2.5-230M`:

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

To observe every stage of the pipeline on `LFM2.5-230M`, `inside.py` attaches forward hooks to the embedding table, all 14 blocks, `embedding_norm`, and `lm_head`:

```python
# inside.py
import torch
from load import tok, model

text = "The capital of France is"
ids = tok(text, return_tensors="pt").input_ids
m = model.model
def show(name):
    def hook(module, inputs, out):
        print(f"{name:25} {tuple(out.shape)}")
    return hook
m.embed_tokens.register_forward_hook(show("embeddings"))
for i, layer in enumerate(m.layers):
    kind = model.config.layer_types[i]
    hook = show(f"block {i:>2} ({kind})")
    layer.register_forward_hook(hook)
m.embedding_norm.register_forward_hook(show("final norm"))
model.lm_head.register_forward_hook(show("output layer"))
print("token IDs", tuple(ids.shape), ids[0].tolist())
with torch.no_grad():
    model(ids)
```

```text
$ python3 inside.py
token IDs (1, 6) [1, 1098, 5706, 803, 4481, 856]
embeddings                (1, 6, 1024)
block  0 (conv)           (1, 6, 1024)
block  1 (conv)           (1, 6, 1024)
block  2 (full_attention) (1, 6, 1024)
block  3 (conv)           (1, 6, 1024)
block  4 (full_attention) (1, 6, 1024)
block  5 (conv)           (1, 6, 1024)
block  6 (full_attention) (1, 6, 1024)
block  7 (conv)           (1, 6, 1024)
block  8 (full_attention) (1, 6, 1024)
block  9 (conv)           (1, 6, 1024)
block 10 (full_attention) (1, 6, 1024)
block 11 (conv)           (1, 6, 1024)
block 12 (full_attention) (1, 6, 1024)
block 13 (conv)           (1, 6, 1024)
final norm                (1, 6, 1024)
output layer              (1, 6, 65536)
```

In PyTorch, each printed array is a **tensor**: what libraries such as PyTorch call a nested array of numbers, like a list of lists of lists. Each level of nesting is an **axis**: one nesting level of a tensor. The first index picks along the first axis, the next along the second.

Reading the lengths from the outermost level in gives the **shape**: the sizes of a tensor listed from the outermost level in, where each size counts one thing.

When a program sends multiple prompts at once, those prompts stack into a **batch**: several independent prompts stacked into one tensor so a single call processes all of them. Each token slot inside a prompt is its **position**: where a token sits in a prompt, counting from 0 for the first token. See all three axes whole in plain Python with `nested_shapes.py`:

```python
# nested_shapes.py
batch = [
    [[1, 0, 2, 5], [3, 1, 0, 0], [2, 2, 1, 4]],  # prompt 0
    [[1, 0, 2, 5], [3, 1, 0, 0], [7, 0, 3, 1]],  # prompt 1
]

prompts = len(batch)
positions = len(batch[0])
width = len(batch[0][0])

print("batch (prompts):  ", prompts)
print("position (tokens):", positions)
print("width (per token):", width)
print("shape:            ", (prompts, positions, width))
print("prompt 1, pos 2:  ", batch[1][2])
```

```text
$ python3 -B nested_shapes.py
batch (prompts):   2
position (tokens): 3
width (per token): 4
shape:             (2, 3, 4)
prompt 1, pos 2:   [7, 0, 3, 1]
```

Now run two prompts together on `LFM2.5-230M` with `shapes.py` (`"The capital of France is"` and `"The capital of Spain is"`, both 6 tokens long). Because each prompt stays independent inside the batch, France's last-position logits match a single-prompt run with `0.0` maximum absolute difference:

```python
# shapes.py
import torch
from load import tok, model

texts = ["The capital of France is",
         "The capital of Spain is"]
ids = tok(texts, return_tensors="pt").input_ids
with torch.no_grad():
    out = model(ids, output_hidden_states=True)
emb = out.hidden_states[0]          # the embedding output
print("token IDs ", tuple(ids.shape))
print("embeddings", tuple(emb.shape))
print("logits    ", tuple(out.logits.shape))
for b, text in enumerate(texts):
    top = int(out.logits[b, -1].argmax())  # prompt b, last position
    print(f"{text!r:28} -> {tok.decode([top])!r}")
```

```text
$ python3 shapes.py
token IDs  (2, 6)
embeddings (2, 6, 1024)
logits     (2, 6, 65536)
'The capital of France is'   -> ' Paris'
'The capital of Spain is'    -> ' Madrid'
```

Because `logits` has shape `(2, 6, 65536)` (2 prompts, 6 positions, 65,536 vocabulary scores), dropping one colon creates **silent PyTorch bug #1**: wrong-axis slicing. `slice_trap.py` shows the slip in plain Python before `wrong.py` triggers it on the real model:

```python
# slice_trap.py
vocab = ["of", "is", "Paris", "Madrid"]
scores = [                                 # (2, 3, 4)
    [[5, 1, 0, 0], [0, 6, 1, 0], [0, 0, 9, 2]],  # France
    [[5, 1, 0, 0], [0, 6, 1, 0], [0, 0, 2, 9]],  # Spain
]


def top_word(row):
    return vocab[row.index(max(row))]


right = [p[-1] for p in scores]            # all prompts, last
wrong = scores[-1]                         # last prompt, all

print("Spain positions:", [top_word(r) for r in scores[1]])
print("right:", len(right), "rows ->",
      [top_word(r) for r in right])
print("wrong:", len(wrong), "rows ->",
      [top_word(r) for r in wrong])
```

```text
$ python3 -B slice_trap.py
Spain positions: ['of', 'is', 'Madrid']
right: 2 rows -> ['Paris', 'Madrid']
wrong: 3 rows -> ['of', 'is', 'Madrid']
```

```python
# wrong.py
import torch
from load import tok, model

texts = ["The capital of France is",
         "The capital of Spain is"]
ids = tok(texts, return_tensors="pt").input_ids
with torch.no_grad():
    logits = model(ids).logits          # (batch, position, vocabulary)
right = logits[:, -1]   # every prompt, last position
wrong = logits[-1]      # last prompt, every position
print("right", tuple(right.shape))
print([tok.decode([int(i)]) for i in right.argmax(-1)])
print("wrong", tuple(wrong.shape))
print([tok.decode([int(i)]) for i in wrong.argmax(-1)])
```

```text
$ python3 wrong.py
right (2, 65536)
[' Paris', ' Madrid']
wrong (6, 65536)
['<|startoftext|>', ' ', ' of', ' France', ' is', ' Madrid']
```

PyTorch raised zero error. Writing `logits[-1]` indexed axis 0 (the batch), returning all 6 positions of the Spain prompt instead of the last position of both prompts. Because the model's real top prediction after `The capital of` (position 3) is `' France'` at 19.37 percent, the bug prints `' France'` inside a Spain query. Checking `tuple(wrong.shape)` catches it immediately: you expected 2 rows (one per prompt) and got 6.

## Inside one block: share context, then think alone

Open any of the 14 blocks inside LFM2.5-230M and you find the same two-step rhythm: first tokens share context with earlier tokens, then each token reworks its own list alone.

Tokens must share context before working alone because every time the word `is` enters the model, it fetches the exact same starting row of 1,024 numbers from the entry table. Without a step that reads earlier tokens in the sentence, `is` would look identical after `The capital of France`, `The capital of Spain`, or `Today the weather`.

The first half of every block solves that problem. A **mixer** is the first part of a block, where tokens share context with earlier tokens. LFM2.5-230M uses two kinds of mixer across its 14 blocks:

- Eight blocks use **conv**: a local mixer that blends each token with the two tokens right before it (short for convolution).
- Six blocks use **attention**: a mixer that lets each token draw from every earlier token, weighted by what those tokens are.

See the difference on a five-word sentence (`The capital of France is`) when standing at each word from left to right:

| Position | Current word | Local conv sees (self + 2 prior) | Attention can reach (all earlier) |
|---:|---|---|---|
| 0 | `The` | `The` | `The` |
| 1 | `capital` | `The`, `capital` | `The`, `capital` |
| 2 | `of` | `The`, `capital`, `of` | `The`, `capital`, `of` |
| 3 | `France` | `capital`, `of`, `France` | `The`, `capital`, `of`, `France` |
| 4 | `is` | `of`, `France`, `is` | `The`, `capital`, `of`, `France`, `is` |

At the final word `is`, a single local conv block blends only `of`, `France`, and `is`; it cannot directly see `The` or `capital`. An attention block at that same position can reach all the way back to `The` and `capital`, assigning higher weight to whichever earlier tokens matter most for its job. Pairing 8 narrow local conv blocks with 6 full-reach attention blocks lets the model handle nearby word patterns locally while still reaching across the entire prompt whenever earlier words matter.

Notice that an attention block does not spread weight evenly across earlier tokens, and no single block does the whole sentence's work alone. On LFM2.5-230M, we inspected the first attention block (block 2) on `The capital of France is`, averaging across its 16 parallel attention tracks (called heads) from the last token (`is`):

| Earlier token | Block 2 share pulled by `' is'` |
|---|---:|
| `<\|startoftext\|>` | `50.3%` |
| `The` | `23.3%` |
| `·is` (self) | `10.2%` |
| `·of` | `9.9%` |
| `·capital` | `5.4%` |
| `·France` | `1.0%` |

*(Values are rounded to one decimal place from three-decimal averages across block 2's 16 parallel tracks, or heads, on this one prompt.)*

Seeing `France` get only `1.0%` in block 2 surprises most readers. Why did block 2 pull half its weight from the start token and almost nothing from `France`? Because blocks 0 and 1 were conv blocks that already blended nearby tokens (`of`, `France`, `is`) into `is`'s list before block 2 even ran, and five more attention blocks sit deeper in the stack (where `France`'s average share from `is` climbs to `9.0%` in block 6, `13.6%` in block 8, `12.1%` in block 10, and `13.0%` in block 12). Context accumulates gradually across all 14 blocks.

Right after the mixer finishes, the block applies a **residual connection**: adding a stage's new output back onto the incoming list, number by number, so earlier details survive. See that addition whole on three made-up numbers:

| Stage | Three-number list |
|---|---|
| Incoming list | `[1.0,  2.0, -1.0]` |
| Mixer update | `[0.2, -0.5,  0.4]` |
| After residual add-back | `[1.2,  1.5, -0.6]` |

Instead of throwing away what entered the block and starting over, adding the update back onto the incoming list lets each stage nudge and enrich earlier information without erasing it.

Next comes the second half of every block: **feed-forward**, the second part of a block, which reworks each token's list on its own by widening it and narrowing it back. Here tokens stop exchanging information. Every token's list of 1,024 numbers expands independently to 2,560 working numbers, gets processed with that block's learned weights, and narrows back down to 1,024 numbers. A second residual connection then adds that feed-forward update back onto the list that entered it. Both halves of every block also begin with the same rescaling step used in the final norm.

Put all four beats together and you have the complete blueprint of every block in the model:

1. Rescale, then run the **mixer** (conv in 8 blocks, attention in 6 blocks) so tokens share context.
2. Add the mixer's output back onto the incoming list (**residual connection**).
3. Rescale, then run the **feed-forward** stage (`1,024 -> 2,560 -> 1,024`) on each token alone.
4. Add the feed-forward output back onto its input (**residual connection**).

Because every block starts and ends at width 1,024, the model can stack 14 blocks cleanly in a row.

**Check.** In a single local conv block of LFM2.5-230M running `The capital of France is`, which tokens can `is` directly blend with? Only itself and the two tokens right before it (`of`, `France`, and `is`); reaching `The` and `capital` directly requires an attention block (or multiple stacked blocks).

### In code: mixer reach, residual adds, and reading dotted weight paths

The reach table and 3-number residual addition above come directly from `block_reach.py`:

```python
# block_reach.py
tokens = ["The", "capital", "of", "France", "is"]

print("pos token    conv (self + 2)         attention (all)")
for i, tok in enumerate(tokens):
    conv_seen = tokens[max(0, i - 2):i + 1]
    attn_seen = tokens[:i + 1]
    print(f"{i:>2}  {tok:<7}  {str(conv_seen):<24} {attn_seen}")

incoming = [1.0, 2.0, -1.0]
update = [0.2, -0.5, 0.4]
after = [round(a + b, 1) for a, b in zip(incoming, update)]
print("residual:", incoming, "+", update, "->", after)
```

```text
$ python3 -B block_reach.py
pos token    conv (self + 2)         attention (all)
 0  The      ['The']                  ['The']
 1  capital  ['The', 'capital']       ['The', 'capital']
 2  of       ['The', 'capital', 'of'] ['The', 'capital', 'of']
 3  France   ['capital', 'of', 'France'] ['The', 'capital', 'of', 'France']
 4  is       ['of', 'France', 'is']   ['The', 'capital', 'of', 'France', 'is']
residual: [1.0, 2.0, -1.0] + [0.2, -0.5, 0.4] -> [1.2, 1.5, -0.6]
```

On the real model, `names.py` inspects `model.named_parameters()`, printing the total number of stored parameter tensors (`132`) along with the full contents of block 0 (conv), block 2 (attention), the shared entry table, and the final norm:

```python
# names.py
from load import model

params = list(model.named_parameters())
print(len(params), "tensors")
for name, p in params:
    block = name.split(".")[2] if ".layers." in name else ""
    if block in ("", "0", "2"):          # one conv block, one attention block
        print(f"{name.removeprefix('model.'):38} {tuple(p.shape)}")
```

```text
$ python3 names.py
132 tensors
embed_tokens.weight                    (65536, 1024)
layers.0.conv.conv.weight              (1024, 1, 3)
layers.0.conv.in_proj.weight           (3072, 1024)
layers.0.conv.out_proj.weight          (1024, 1024)
layers.0.feed_forward.w1.weight        (2560, 1024)
layers.0.feed_forward.w3.weight        (2560, 1024)
layers.0.feed_forward.w2.weight        (1024, 2560)
layers.0.operator_norm.weight          (1024,)
layers.0.ffn_norm.weight               (1024,)
layers.2.self_attn.q_proj.weight       (1024, 1024)
layers.2.self_attn.k_proj.weight       (512, 1024)
layers.2.self_attn.v_proj.weight       (512, 1024)
layers.2.self_attn.out_proj.weight     (1024, 1024)
layers.2.self_attn.q_layernorm.weight  (64,)
layers.2.self_attn.k_layernorm.weight  (64,)
layers.2.feed_forward.w1.weight        (2560, 1024)
layers.2.feed_forward.w3.weight        (2560, 1024)
layers.2.feed_forward.w2.weight        (1024, 2560)
layers.2.operator_norm.weight          (1024,)
layers.2.ffn_norm.weight               (1024,)
embedding_norm.weight                  (1024,)
```

Every dotted name is a path from block down to weight tensor. Take `layers.2.self_attn.q_proj.weight`: `layers.2` identifies block 2, `self_attn` names its attention mixer, `q_proj` names its query projection grid, and `weight` names the stored tensor itself. Every conv block holds 8 tensors and every attention block holds 11; adding the entry table and `embedding_norm.weight` accounts for all `1 + 8 x 8 + 6 x 11 + 1 = 132` tensors.

Watch for two naming traps when reading these outputs:

1. **Layer** is a word with two meanings: in this model's code a layer is a full block, while engineers also use it for one learned grid inside a block. `num_hidden_layers: 14` counts blocks, not the 132 individual weight tensors.
2. **PyTorch `nn.Linear` stores shapes as `(rows out, row length in)`.** `layers.0.feed_forward.w1.weight` has shape `(2560, 1024)` because it takes a 1,024-number input and produces 2,560 output numbers; `w2.weight` has shape `(1024, 2560)` to narrow 2,560 back to 1,024. Reading linear weight shapes left to right as `(in, out)` flips every projection backward.

## Where the 230 million numbers live (and one reused table)

Every stage in that pipeline reads stored numbers called **parameters**: the model's learned numbers, also called weights. Training sets them. Running the model only reads them. **Weights** are another name for parameters: the model's learned numbers.

Where do all 229,693,184 learned numbers of LFM2.5-230M actually live? When we sorted all 132 stored pieces by which stage owns them and added up every single number, the result broke the classic "it's mostly attention" myth:

| Component | Stored numbers | Share of model | Stored pieces |
|---|---:|---:|---:|
| Feed-forward stages (all 14 blocks) | `110,100,480` | `47.9%` | `42` |
| Shared entry and exit table (`65,536 x 1,024`) | `67,108,864` | `29.2%` | `1` |
| Conv mixers (8 blocks) | `33,579,008` | `14.6%` | `24` |
| Attention mixers (6 blocks) | `18,874,368` | `8.2%` | `24` |
| Norms (28 block, 12 attention, 1 final) | `30,464` | `0.0%` | `41` |
| **Total unique learned numbers** | **`229,693,184`** | **`100.0%`** | **`132`** |

*(Norms total `0.013%`, which prints as `0.0%` at one decimal place.)*

Attention gets the headlines because the original Transformer architecture was named after it. Yet on this model, attention mixers hold only `8.2%` of the weights (`18,874,368` numbers). Why do feed-forward stages hold nearly half (`47.9%`, or `110,100,480` numbers)? Two straightforward reasons explain it: every single one of the 14 blocks carries a wide feed-forward stage (`1,024` widening to `2,560` across three large grids per block), whereas only 6 of the 14 blocks use attention. That proportion carries an immediate engineering consequence: if you try to shrink a model like LFM2.5-230M, trimming attention barely moves the total size. Over three-quarters of all stored weights live in the feed-forward stages and the vocabulary table.

Look closely at the second row of the table. One single lookup table (`65,536` rows of `1,024` numbers) holds `67,108,864` weights, nearly 30 percent of the whole model. Storing a second separate table of that size at the output layer would add another 67 million numbers. Instead, LFM2.5-230M uses **weight tying**: reusing the same learned table in two places, here as both the entry embedding table and the final output layer. At the entrance, each token ID looks up its row of 1,024 numbers; at the exit, the output layer uses those exact same 65,536 rows to score every possible next token, storing zero extra weights.

Reusing one table under two names creates an easy counting trap. Picture a tiny model made of a 6-number vocabulary table (`3` words of `2` numbers) and a single 4-number block: `10` stored numbers in total. Suppose a saved file inventory puts one label on the table at the entrance (`embed`) and a second label on that exact same table at the exit (`output`):

| Counting method | Mini-model (6-number table + 4-number block) | Real LFM2.5-230M |
|---|---:|---:|
| Sum every named entry | `16` (overcounts 6-number table twice) | `296,802,048` (133 labels) |
| Count unique storage once | `10` (real total) | `229,693,184` (132 stored pieces) |
| Phantom double-count | `+6` | `+67,108,864` |

Add up every named entry in LFM2.5-230M's saved inventory without checking whether two labels point to the same storage, and the total jumps from 229.7 million to 296.8 million, making a 230-million-parameter model look like a 300-million-parameter model. Count unique stored tables once, not the labels pointing to them.

Where did those 229,693,184 numbers come from? Liquid AI reports pre-training the LFM2.5 family on 19 trillion tokens of text and refining this 230-million-parameter instruct model from LFM2.5-350M with multi-stage reinforcement learning. Once training finished, all 229,693,184 numbers were saved into one file on disk (about 460 megabytes).

**Check.** If a small model has 67 million weights in a tied embedding/output table and 163 million weights in its blocks and norms, what will a naive label-by-label sum report? About 297 million (`67 + 163 + 67`), because the tied 67-million-number table is counted once at the entrance and a second time at the exit.

### In code: parameter shares and silent PyTorch bug #2 (`state_dict` aliasing)

First, `alias_count.py` reproduces the double-count trap in 17 lines of plain Python, verifying object identity with `is` and deduplicating by `id()`:

```python
# alias_count.py
shared_table = [[1, 0], [0, 2], [3, 1]]  # 3x2 = 6 numbers
block_grid = [[2, 1], [0, 3]]            # 2x2 = 4 numbers

saved = {
    "embed": shared_table,               # entry lookup table
    "block_0": block_grid,
    "output": shared_table,              # same table, 2nd label
}

by_label = sum(len(r) for g in saved.values() for r in g)
distinct = {id(g): g for g in saved.values()}
real_total = sum(len(r) for g in distinct.values() for r in g)

print("counted by label:", by_label)
print("embed is output: ", saved["embed"] is saved["output"])
print("real total:      ", real_total)
```

```text
$ python3 -B alias_count.py
counted by label: 16
embed is output:  True
real total:       10
```

On `LFM2.5-230M`, `params.py` iterates `model.named_parameters()` (which deduplicates tied parameters automatically) and verifies via `data_ptr()` that `lm_head.weight` and `model.embed_tokens.weight` point to the exact same memory address:

```python
# params.py
from collections import Counter
from load import model

def group(name):
    if "embed_tokens" in name: return "embedding table"
    if ".conv." in name: return "conv mixers"
    if "self_attn" in name and "layernorm" not in name:
        return "attention mixers"
    if "feed_forward" in name: return "feed-forward"
    return "norms"

sizes = Counter()
for name, p in model.named_parameters():  # shared: once
    sizes[group(name)] += p.numel()
total = sum(sizes.values())
for g, n in sizes.most_common():
    print(f"{g:17} {n:>12,}  {100 * n / total:5.1f}%")
print(f"{'total':17} {total:>12,}")
out = model.lm_head.weight
emb = model.model.embed_tokens.weight
print("output layer reuses the table:",
      out.data_ptr() == emb.data_ptr())
```

```text
$ python3 params.py
feed-forward       110,100,480   47.9%
embedding table     67,108,864   29.2%
conv mixers         33,579,008   14.6%
attention mixers    18,874,368    8.2%
norms                   30,464    0.0%
total              229,693,184
output layer reuses the table: True
```

Now trigger **silent PyTorch bug #2**. The **`state_dict`** is the dictionary from weight name to tensor that saving code writes out. A shared table appears once under each name. Summing `model.state_dict().values()` raises no warning and silently overcounts the tied table by `67,108,864` numbers:

```python
# count.py
from load import model

params = sum(p.numel() for p in model.parameters())
saved = sum(t.numel() for t in model.state_dict().values())
print(f"parameters  {params:>12,}")
print(f"state_dict  {saved:>12,}")
sd = model.state_dict()
print("lm_head.weight listed:", "lm_head.weight" in sd)
print("same storage:", sd["lm_head.weight"].data_ptr()
      == sd["model.embed_tokens.weight"].data_ptr())
```

```text
$ python3 count.py
parameters   229,693,184
state_dict   296,802,048
lm_head.weight listed: True
same storage: True
```

Use `model.parameters()` (or deduplicate tensors by `t.data_ptr()`) whenever counting unique model weights.

## Stored weights vs. temporary activations

Every running AI model deals with two very different piles of numbers: the stored weights loaded from disk, and the temporary working lists computed while your prompt moves through the stages.

An **activation** is a temporary list of numbers computed during one call, such as a block's output. Made fresh each call, then dropped.

See the contrast whole on a small example first. Imagine a fixed five-word reference table holding `15` stored numbers (`5` words, `3` numbers each). Whenever words pass through, a simple rule copies each word's row and blends it with the previous word, writing `6` temporary numbers per word onto a blank scratchpad:

| Input length | Scratchpad numbers created | Stored table size | Stored table changed? |
|---|---:|---:|---|
| `5` words (`The capital of France is`) | `30` | `15` | No (identical) |
| `50` words (repeated 10 times) | `300` | `15` | No (identical) |

Send ten times as many words, and the temporary scratchpad grows tenfold (`30` to `300`). The stored table stays fixed at `15` numbers and comes out untouched. (This small example shows storage ownership and how temporary numbers scale with input length, rather than the real model's learned math.)

Now watch the exact same split on LFM2.5-230M on a laptop CPU, counting every output number handed from one weight-holding stage to the next across all 125 weight-holding stages:

| Prompt length sent to LFM2.5-230M | Temporary activations produced | Stored weights | Ratio of activations per token |
|---|---:|---:|---:|
| `6` token IDs (`The capital of France is`) | `1,456,128` (~1.5M) | `229,693,184` | `242,688` |
| `352` token IDs (`The capital of France is Paris. ` repeated 50 times) | `85,426,176` (~85M) | `229,693,184` | `242,688` |

Every single token adds `242,688` activation numbers across those 125 stages (`1,024` at the entry table, `8 x 12,288` across the 8 conv blocks, `6 x 12,800` across the 6 attention blocks, `1,024` at the final norm, and `65,536` at the output layer). Going from 6 tokens to 352 tokens scales temporary activations nearly 60-fold, from about 1.5 million to about 85 million, while the 229,693,184 stored weights do not budge by a single number.

Be careful with one distinction here: `85,426,176` is the running total of activation numbers handed from stage to stage across the entire pass, not peak memory held all at once. As soon as block 3 finishes reading block 2's output, block 2's temporary scratchpad is cleared, so only a small slice sits in memory at any instant.

What about the stored weights themselves? Does chatting with the model nudge even a single weight? We ran two direct checks on LFM2.5-230M on our laptop:

| Verification run on LFM2.5-230M | Stored numbers compared before & after | Numbers changed |
|---|---|---:|
| One full pass on `The capital of France is` | All `229,693,184` parameters | `0` (`True`, bit-identical) |
| Three full generated coffee-shop slogan replies | All `132` stored weight pieces | `0` (`132 of 132` unchanged) |

Zero weights changed after a single call, and zero weights changed after generating three complete replies.

That raises the single most common misconception about AI chats: *"Wait. When I chat with an AI, it remembers my name from three messages ago. So it has to be changing its weights while we talk."*

It does not. Running the model only reads the weights; it writes none of them. A chat assistant remembers your earlier messages because the **chat app** keeps your conversation transcript and sends your earlier messages right back into the model along with your newest question. On every turn, the model reads your conversation thread fresh using the exact same frozen 229.7 million weights, building a fresh temporary scratchpad of activations for that turn and dropping it when the turn finishes. Open a brand-new chat window and the model knows nothing about you, because not one stored weight was modified. Because the weights stay frozen, one single file of stored numbers can safely serve every prompt and every user at once. (If an AI company later uses saved chats to train a future release, that happens offline in a separate training job, never during your chat.)

**Check.** You paste a 352-token document into LFM2.5-230M instead of a 6-token sentence. Which pile of numbers grows nearly 60-fold, and which stays fixed at 229,693,184? The temporary activations grow nearly 60-fold (from 1,456,128 to 85,426,176 numbers passed between stages), while the stored weights stay fixed at 229,693,184 and remain bit-identical after the call.

### In code: measuring activations, verifying frozen weights, and silent PyTorch bug #3

First, `scratchpad.py` runs the small 5-word versus 50-word comparison in plain Python:

```python
# scratchpad.py
stored = {
    "The": [1, 0, 2], "capital": [0, 3, 1], "of": [2, 2, 0],
    "France": [1, 4, 1], "is": [0, 1, 1],
}
weight_count = sum(len(row) for row in stored.values())


def run_call(words):
    """Read stored rows and create temporary per-word lists."""
    scratch, prev = [], [0, 0, 0]
    for word in words:
        row = list(stored[word])
        blended = [a + b for a, b in zip(row, prev)]
        scratch.extend([row, blended])
        prev = row
    return scratch


snapshot = {k: list(v) for k, v in stored.items()}
short_words = "The capital of France is".split()
long_words = short_words * 10

for words in (short_words, long_words):
    made = sum(len(vec) for vec in run_call(words))
    print(f"{len(words):>2} words -> scratchpad {made:>3}"
          f"  stored {weight_count}")
print("stored table unchanged:", stored == snapshot)
```

```text
$ python3 -B scratchpad.py
 5 words -> scratchpad  30  stored 15
50 words -> scratchpad 300  stored 15
stored table unchanged: True
```

Next, `stored.py` and `readonly.py` clone every stored parameter tensor on `LFM2.5-230M` before running inference (`model(...)` once, and `model.generate(...)` across three seeded replies) and compare every tensor with `torch.equal`:

```python
# stored.py
import torch
from load import tok, model

def snapshot():
    return [p.detach().clone() for p in model.parameters()]

before = snapshot()
print("parameters:", f"{sum(p.numel() for p in before):,}")
ids = tok("The capital of France is").input_ids
with torch.no_grad():
    model(torch.tensor([ids]))         # one full call
after = snapshot()
same = all(torch.equal(a, b) for a, b in zip(before, after))
print("after one call, every number unchanged:", same)
```

```text
$ python3 stored.py
parameters: 229,693,184
after one call, every number unchanged: True
```

```python
# readonly.py
import torch
from load import tok, model

before = {n: p.clone() for n, p in model.named_parameters()}
Q = "Write a one-line slogan for a coffee shop."
msgs = [{"role": "user", "content": Q}]
ids = tok.apply_chat_template(
    msgs, add_generation_prompt=True,
    return_tensors="pt", tokenize=True)["input_ids"]
for seed in range(3):
    torch.manual_seed(seed)
    model.generate(ids, max_new_tokens=40)
same = sum(torch.equal(before[n], p)
           for n, p in model.named_parameters())
print(same, "of", len(before), "tensors unchanged")
```

```text
$ python3 readonly.py
132 of 132 tensors unchanged
```

Finally, `activations.py` attaches forward hooks to all 125 modules that own parameters and sums `out.numel()` across a 6-token prompt and a 352-token prompt:

```python
# activations.py
import torch
from load import tok, model

made = []                    # numbers each layer hands on
def hook(module, inputs, out):
    made.append(out.numel())
for m in model.modules():    # every layer that holds weights
    if list(m.parameters(recurse=False)):
        m.register_forward_hook(hook)

params = sum(p.numel() for p in model.parameters())
for text in ("The capital of France is",
             "The capital of France is Paris. " * 50):
    ids = tok(text, return_tensors="pt").input_ids
    made.clear()
    with torch.no_grad():
        model(ids)
    print(f"{ids.shape[1]:>4} IDs  activations {sum(made):>12,}"
          f"  parameters {params:,}")
```

```text
$ python3 activations.py
   6 IDs  activations    1,456,128  parameters 229,693,184
 352 IDs  activations   85,426,176  parameters 229,693,184
```

This script illustrates **silent PyTorch bug #3**: treating `sum(made)` (`85,426,176` numbers) multiplied by bytes per element as peak simultaneous RAM for the forward pass. PyTorch raises no error if you log that number as peak memory, yet it is wrong in both directions: under `torch.no_grad()`, PyTorch releases earlier module outputs once downstream modules finish reading them (so all 85.4 million numbers are not resident together), while module hooks skip unnamed intermediates computed inside functions (such as `B * x` inside the conv mixer or attention score matrices). Treat forward-hook sums as cumulative layer-to-layer activation traffic, never as a peak-RAM measurement.

## Put it together

Inside LFM2.5-230M sits a fixed pipeline of 14 stacked blocks bookended by a shared vocabulary table. Six token IDs become six lists of 1,024 numbers, stay at that exact width through 8 local conv blocks, 6 full-reach attention blocks, and a final rescaling, and change size only at the output layer, which turns each finished list into 65,536 raw next-token scores. Every block follows one rhythm with residual add-backs: first a mixer shares context across earlier tokens, then a feed-forward stage widens each token alone from 1,024 to 2,560 and back.

Across all 229,693,184 learned numbers stored in its 132 tensors, feed-forward stages hold 47.9 percent, one shared entry/output table holds 29.2 percent (tricking naive label counts into reporting 296.8 million), conv mixers hold 14.6 percent, and attention mixers hold only 8.2 percent. Running the model reads those stored numbers without changing a single one (`132 of 132` stored pieces identical after three full replies). Instead, every call builds temporary activations that scale linearly with prompt length (`1.5M` for 6 tokens to `85M` for 352 tokens) and vanish once the call finishes, while the chat app feeds your conversation history back in on every turn.

What remains open from here is how serving software avoids redoing all earlier prompt work on every single generated token, how the arithmetic inside each grid turns numbers into meaning, and how packing each stored weight into fewer bytes trades file size against accuracy.

## Further reading

- [LiquidAI LFM2.5-230M model card](https://huggingface.co/LiquidAI/LFM2.5-230M): primary repository for the pinned hybrid model inspected throughout these runs.
- [Hugging Face Transformers: LFM2 model documentation](https://huggingface.co/docs/transformers/model_doc/lfm2): architecture overview covering interleaved `conv` and `full_attention` blocks, weight tying, and configuration fields.
- [PyTorch `torch.nn.Module` and `torch.nn.Linear` documentation](https://pytorch.org/docs/stable/generated/torch.nn.Linear.html): official reference for `(out_features, in_features)` linear weight layouts, `named_parameters()`, `state_dict()`, and forward hooks.

## Revision history

| Revision | Date | Change | Reason |
|---|---|---|---|
| 1.0.0 | 2026-11-29 | Authored standalone Topic 4 Read companion under Model A+ and Teaching Voice 0.5.0, keeping the main path free of coding prerequisites and placing all Python and PyTorch code strictly inside `In code` subsections. | Wave 2 Neon rework. |
