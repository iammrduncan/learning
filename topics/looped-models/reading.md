# Looped Models

> **Topic:** Looped Models  
> **Web page:** https://hackersintheloop.org/learn/topics/looped-models/  
> **Quick study notes:** [notes.md](notes.md)  
> **Runnable code & quickstart:** [README.md](README.md)  
> **Printable PDF:** [looped-models.pdf](looped-models.pdf)  
> **Watch full lesson:** https://www.youtube.com/watch?v=zmgOHKlOelI  
> **Watch In Code companion:** https://www.youtube.com/watch?v=IioUTjl29Sw  
> **Discord community:** https://discord.gg/3Qs2uejUf9

How can an AI model think twice as deep without storing twice as many weights, what breaks when you loop the same layers over and over, and how do teams actually build, serve, and retrofit existing models into loops?

For years, making an AI model think through more sequential steps meant bolting more unique layers onto a taller stack. Doubling the depth doubled the stored learned numbers (called parameters or weights), the download size, and the memory needed to hold the model. Across 2026, production releases turned to a different design called a **looped model**: an AI model that sends each token through the same middle block of layers more than once, reusing the same stored weights to get deeper thinking without growing its file size.

In November 2026, two headline models shipped three days apart with that layout, joining an earlier 2026 coding release. Thinking Machines Lab released open-weight **Inkling 2 Mini** on November 20, 2026 under Apache 2.0. It stores 24 physical layers (about 26.4 billion parameters packed into roughly 20 GB so it fits on a 32 GB laptop), yet every token passes through 48 logical layer visits because its 12 middle layers run three times. Three days later, Z.ai released **GLM-5.4** as a closed preview. It adapts a 78-layer base model (roughly 744 billion to 750 billion parameters) by running 28 middle layers twice to reach 106 logical visits, using about 10 percent extra training compute. Earlier, on January 1, 2026, IQuestLab shipped open-weight **IQuest-Coder-V1-40B-Loop**, which runs all 80 physical layers (about 40 billion parameters) twice to reach 160 logical visits.

Inspecting those published architectures and serving-engine changes alongside eight controlled pure-Python runs on a host CPU overturns five tempting assumptions:

| What people expect from looping | What real runs and published specs show |
|---|---|
| Fewer stored weights make the model run faster | In our local pure-Python test, a 608-weight looped model tied a 4,304-weight stacked model (`7.1x` larger) at `100.0%` accuracy. Both executed the exact same `4,528` multiply-add operations per token and finished in nearly identical CPU time (`2,051` vs. `2,046` microseconds per example). |
| Cutting stored layers in half cuts chat memory in half | In our calculated 24-effective-layer budget at 32K tokens, separate per-pass conversation memory cut stored weights `3x` (`2,395.1 MB` to `800.1 MB`). Conversation memory stayed fixed at `1,610.6 MB`, double the model's own weights. |
| Turning the loop count higher makes a model smarter for free | Disabling rescaling in our local failure run exploded activation sizes `25,669x` and crashed accuracy to `0.0%` at loop 12. Even with rescaling on, pushing a 4-loop model to 24 loops dropped accuracy from `83.3%` down to `52.5%`. |
| Looped weights drop straight into existing serving engines and cut training memory | An unmodified serving engine overwrote Pass 1's cached memory on Pass 2, corrupting a token readout from `15.00` to `89.98` in our local trace. During training, full backpropagation grew activation memory `5.2x` (`2.44 GB` to `12.70 GB` across `1` to `8` passes), while naive fixed-depth truncation starved entry weights and dropped accuracy from `100.0%` to `54.2%`. |
| You can turn any stacked model into a loop by repeating its middle layers | Naively opening a 4-pass middle loop on our pretrained 4-block stack spiked exit-entering size `3.3x` (`7.10` to `23.55`) and stalled continued training at `62.5%`. Starting with closed valves and tiny per-pass adapters (`+5.4%` weights) preserved exact step-zero skills and reached `100.0%` in `+25%` training steps. |

Seven stops open up the whole mechanism and its real-world engineering:

1. Follow one small weight grid across repeated passes to see why looping buys deeper steps without free speed or extra memorized facts.
2. Open the three-part layout of Inkling 2 Mini and GLM-5.4 (alongside IQuest-Coder-V1-40B-Loop) to see why real models separate entry, core, and exit stages.
3. Budget the two hidden bills that looping leaves behind: conversation memory and memory bandwidth.
4. Trigger three real looping failures and inspect the gates and input anchors that keep production loops stable.
5. Trace what breaks inside serving engines until physical weights decouple from logical cache slots, and why 2026 production models fix their pass counts.
6. Measure how looping multiplies training activation memory, why naive truncation starves entry layers, and how randomized depths fix both memory and over-looping.
7. Compare four published playbooks for retrofitting an existing pretrained model into a loop and verify what works and what stalls in a live continued-training run.

Every main section below uses plain language, small worked examples seen whole, and verified runs or primary specifications, with no coding or math beyond arithmetic required. Programmers who want runnable pure-Python code, serving-engine C++ index math, and verbatim terminal outputs can read the optional **In code** subsections at the end of the sections they extend; the main text does not depend on them.

## What you will be able to do

1. Distinguish physical layers from logical layers and explain why reusing weights cuts model file size without cutting arithmetic per token or automatically speeding up generation.
2. Map the Prelude, Core, and Coda structure onto Inkling 2 Mini (`24` physical to `48` logical), GLM-5.4 (`78` physical to `106` logical), and IQuest-Coder-V1-40B-Loop (`80` physical to `160` logical), separating published specifications from creator claims and undisclosed gaps.
3. Compare per-pass sliding-window caches against shared global caches with tiny local windows, and explain why a looped core that overflows on-chip memory still reads full weight traffic from main memory.
4. Diagnose activation blow-ups, naive retrofit drift, and over-looping accuracy drops, and explain how normalization, input injection, and cross-pass gates started nearly closed prevent them.
5. Explain why serving engines must decouple physical weights from logical cache slots, why production looped models pick fixed pass counts over per-token early exit, and how training caps activation memory with checkpointing or truncated backpropagation paired with randomized depths.
6. Choose and trace a safe playbook for retrofitting an existing pretrained model into a looped model, explaining why closed-start valves and tiny per-pass adapters beat naive open-loop retrofitting and from-scratch looping at equal compute.

## Same weights, deeper steps (and no free speed)

Inside a standard AI model, each word piece (token) becomes a list of numbers that passes through a stack of blocks, where every block holds its own stored weights. Counting layers in a looped model requires splitting one word into two distinct counts:

- **Physical layers**: the unique weight blocks actually stored in the model file and loaded into memory.
- **Logical layers**: the total number of layer steps a token travels through once every loop pass is counted.

In a stacked model, physical layers and logical layers match one for one. In a looped model, the middle layers form a **core**: the shared middle layers that run repeatedly in a loop, reusing the exact same stored weights on every pass.

### A 16-weight clue chain seen whole

To see how one fixed set of weights solves a multi-step problem that one pass cannot reach, picture a four-spot clue hunt: `Clue 0`, `Clue 1`, `Clue 2`, and `Vault`. Each spot points to one next spot: `Clue 0` points to `Clue 2`, `Clue 2` points to `Clue 1`, `Clue 1` points to `Vault`, and `Vault` stays at `Vault`.

Represent your current location as a four-slot list (`[Clue 0, Clue 1, Clue 2, Vault]`) with a `1` in your current spot and `0` everywhere else. Starting at `Clue 0` is `[1, 0, 0, 0]`. We pack all four arrows into a single 4-by-4 grid of 16 stored weights (`1` where an arrow lands, `0` everywhere else). On each pass, we multiply that four-slot list pair by pair against each row of the grid and add up the products (`16` multiply-add operations per pass), then feed the updated list back into the exact same 16 weights. Here is what our pure-Python script printed on this CPU:

| Pass | Four-slot list after pass | Spot reached | Multiply-adds so far | Stored weights |
|---|---|---|---:|---:|
| Start | `[1, 0, 0, 0]` | `Clue 0` | `0` | `16` |
| Loop 1 | `[0, 0, 1, 0]` | `Clue 2` (wrong) | `16` | `16` |
| Loop 2 | `[0, 1, 0, 0]` | `Clue 1` (wrong) | `32` | `16` |
| Loop 3 | `[0, 0, 0, 1]` | `Vault` (solved) | `48` | `16` |
| Loop 4 | `[0, 0, 0, 1]` | `Vault` (settled) | `64` | `16` |
| Easy start (`Clue 1`, 1 pass) | `[0, 0, 0, 1]` | `Vault` (solved) | `16` | `16` |

One pass can only jump one hop, so after Loop 1 the tracker lands on `Clue 2` and misses the vault. Loop 2 hops from `Clue 2` to `Clue 1`. Loop 3 reaches `Vault`, and Loop 4 stays settled there. Starting at `Clue 1` (only one hop from the vault) solves the problem in a single pass (`16` operations).

Notice what shrank and what stayed fixed. Stacking three separate 4-by-4 grids would store `48` weights. Looping one grid stores `16` weights (one-third the size) while still executing all `48` multiply-add operations needed for three hops. This small example isolates that weights-versus-passes trade with one fixed integer grid and omits learned attention, rescaling, and training.

### Checking the trade on trained pure-Python transformers

Does the same trade hold when real neural blocks learn their own weights from data? We trained six small Transformer models (neural networks where an attention step lets each item pull information from linked items) from scratch in pure Python on this CPU, with no GPU and no external libraries. Each model read unseen 10-node chains and predicted the exact hop distance between a marked Start node and a marked Goal node (`1` to `6` hops; random guessing scores `16.7%`).

Every attention pass lets a node read only its immediate neighbors in the chain, so a 1-pass model cannot carry a signal across 4 or 6 hops. Look at what happened on 120 unseen test chains when we kept one tiny `608`-weight model (`528` block weights, `1,216` bytes in two-byte storage) fixed and increased its loop count, then compared it against taller stacked models:

| Model | Total weights | Block weights | Two-byte weight size | Logical depth | Multiply-adds per token | CPU time per example | Unseen test accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Shallow 1x1` | `608` | `528` | `1,216 B` | `1` | `629` | `254 us` | `33.3%` |
| `Looped 1x2` | `608` | `528` | `1,216 B` | `2` | `1,186` | `508 us` | `50.0%` |
| `Looped 1x4` | `608` | `528` | `1,216 B` | `4` | `2,300` | `1,019 us` | `83.3%` |
| `Looped 1x8` | `608` | `528` | `1,216 B` | `8` | `4,528` | `2,051 us` | `100.0%` |
| `Stacked 4x1` | `2,192` | `2,112` | `4,384 B` | `4` | `2,300` | `1,030 us` | `83.3%` |
| `Stacked 8x1` | `4,304` | `4,224` | `8,608 B` | `8` | `4,528` | `2,046 us` | `100.0%` |

*(Trained and timed locally on an Intel Core Ultra 9 285H CPU in pure Python 3.13.5; local CPU microseconds illustrate arithmetic scaling and are not GPU or datacenter speeds.)*

Two results stand out:

- **Same tiny weights, triple the accuracy:** Without adding a single stored weight, sending the state through the same `608`-weight model `1`, `2`, `4`, and `8` times climbed from `33.3%` to `50.0%` to `83.3%` to `100.0%`. At 8 passes, `Looped 1x8` tied `Stacked 8x1` at `100.0%` while storing `7.1x` fewer total weights (`8.0x` fewer block weights).
- **Zero free speedup:** Compare `Looped 1x8` with `Stacked 8x1`. Both execute the exact same `4,528` multiply-add operations per token, and both finish in almost identical time on this CPU (`2,051` vs. `2,046` microseconds per example). Every loop pass still has to run the math sequentially.

### What looping buys (and what it cannot buy)

If a 24-layer looped model can match a 48-layer stacked model on reasoning puzzles, a tempting conclusion is that looping packs twice as many memorized facts into the same weights. Research on ByteDance Seed's **Ouro** looped models (1.4 billion and 2.6 billion parameters trained on 7.7 trillion tokens) tested that exact idea and established **Ouro's Law**: looping does not expand raw fact storage (*knowledge capacity*). Instead, looping expands multi-step reasoning over facts the model already holds (*knowledge manipulation*).

Picture stored weights as a bookshelf and loop passes as quiet thinking time spent cross-referencing clues across those books. Giving yourself three rounds to connect clues helps you solve a multi-step puzzle using the books already on the shelf, yet it does not put a single new encyclopedia onto the shelf. The analogy stops here because a looped model updates high-dimensional numerical states rather than reading English paragraphs out loud.

That silent internal pass is called **latent reasoning**: multi-step thinking done silently inside the model's hidden number lists across loop passes before it writes a single visible word. Standard reasoning models think out loud by writing long visible step-by-step notes (called Chain-of-Thought), squeezing their state through one word at a time and re-reading it. A looped model refines its full hidden number list (thousands of numbers wide per token) inside the core before emitting a single word.

**Check.** A team replaces an 8-block stacked model with a 1-block model looped 8 times at the exact same block width. Which quantity shrinks by roughly 8x, and which quantity stays the same per token? Stored block weights shrink by `8x` (`528` vs. `4,224` block weights in our run), while total multiply-add operations per token stay identical (`4,528` in both `Looped 1x8` and `Stacked 8x1`), so looping does not cut compute work for free.

### In code: looping one grid and comparing stacked versus looped transformers

Both scripts below run on Python 3.13.5 standard library alone (zero external packages, zero downloads) on a host CPU. First, `hop_loop.py` (complete 27 lines) runs the 3-hop clue chain through one fixed 16-weight grid:

```python
# hop_loop.py
names = ["Clue 0", "Clue 1", "Clue 2", "Vault"]
# One 4x4 grid (16 weights): 0->2, 2->1, 1->3, 3->3
W = [
    [0, 0, 0, 0],  # nothing points to Clue 0
    [0, 0, 1, 0],  # Clue 2 -> Clue 1
    [1, 0, 0, 0],  # Clue 0 -> Clue 2
    [0, 1, 0, 1],  # Clue 1 -> Vault, Vault stays
]
w = sum(len(row) for row in W)


def step(state):
    return [sum(a * b for a, b in zip(r, state)) for r in W]


state, ops = [1, 0, 0, 0], 0  # start: Clue 0 (3 hops)
print(f"stored weights: {w} (3 stacked = {w * 3})")
for k in range(1, 5):
    state = step(state)
    ops += w
    pos = names[state.index(max(state))]
    print(f"loop {k}: {state} -> {pos:<6} ops {ops:>2} w {w}")

easy = step([0, 1, 0, 0])     # Clue 1 is 1 hop away
pos = names[easy.index(max(easy))]
print(f"easy 1: {easy} -> {pos:<6} ops {w:>2} w {w}")
```

```text
$ python3 -B hop_loop.py
stored weights: 16 (3 stacked = 48)
loop 1: [0, 0, 1, 0] -> Clue 2 ops 16 w 16
loop 2: [0, 1, 0, 0] -> Clue 1 ops 32 w 16
loop 3: [0, 0, 0, 1] -> Vault  ops 48 w 16
loop 4: [0, 0, 0, 1] -> Vault  ops 64 w 16
easy 1: [0, 0, 0, 1] -> Vault  ops 16 w 16
```

Next, in `stacked_vs_looped.py` (365 lines total, with exact analytical backpropagation verified against finite differences to `4.28e-10`), `Looped 1x8` and `Stacked 8x1` differ only in `n_unique` versus `n_loops` driving one nested loop over `self.blocks`. Here is the verbatim excerpt of the alias, weight counts, MAC counts, and forward loop:

```python
# stacked_vs_looped.py (excerpt: counts, MACs, and loop structure)
SUM = sum

    def counts(self):
        io = 3 * self.d + self.d + self.n_classes * self.d
        blk = SUM(b.param_count() for b in self.blocks)
        return io + blk, blk

    def macs_per_token(self, avg_deg=2.8):
        """Exact multiply-add operations per token for one forward pass."""
        d, d_ff = self.d, self.d_ff
        eff_depth = self.n_unique * self.n_loops
        per_blk = 4 * d * d + int(round(2 * avg_deg * d)) + 2 * d * d_ff
        io_macs = 3 * d + self.n_classes * d
        return io_macs + eff_depth * per_blk

    def forward_and_loss(self, adj, start, goal, label, grads=None, loops_override=None):
        loops = self.n_loops if loops_override is None else loops_override
        ...
        for _ in range(loops):
            for b in self.blocks:
                ...
```

Running the full script trains all six models for 450 Adam steps on 300 chains and evaluates 120 unseen test chains. During backpropagation, reversing `caches` accumulates gradients onto the exact same shared block weights (`grads[id(b.Wq)]`, etc.). Note that `us/ex` reports local CPU execution on this host and does not claim GPU throughput:

```text
$ python3 -B stacked_vs_looped.py
Grad check max_err: 4.28e-10
Task: 10-node chain, hop distance 1..6 (chance 16.7%, test=120)
Model        Params  BlkP BF16 B Depth MAC/tok us/ex    Acc
-----------------------------------------------------------
Shallow 1x1     608   528  1,216     1     629   254  33.3%
Looped  1x2     608   528  1,216     2   1,186   508  50.0%
Looped  1x4     608   528  1,216     4   2,300  1019  83.3%
Looped  1x8     608   528  1,216     8   4,528  2051 100.0%
Stacked 4x1   2,192 2,112  4,384     4   2,300  1030  83.3%
Stacked 8x1   4,304 4,224  8,608     8   4,528  2046 100.0%
```

## Prelude, core, and coda: Inkling 2 Mini vs. GLM-5.4

If looping one block works on our small chain test, why not take a real 24-layer language model and loop all 24 layers from entrance to exit?

Because the first layers and the final layers do different jobs from the middle layers. Entry layers convert raw token number lists into clean contextual lists, while exit layers translate the finished working list into raw scores across the whole vocabulary (201,024 tokens in Inkling 2 Mini). Sending a refined middle state back into entry layers, or looping exit-scoring layers in the middle of a thought, mixes incompatible stages. Controlled architecture comparisons (including the Mixture-of-Recursions and Relaxed Recursive Transformers studies) confirmed that leaving the entry and exit layers unshared and cycling only the middle layers achieves lower error than tying the whole stack.

Production looped models solve that clash with three dedicated stations:

- **Prelude**: the entry layers at the front of a looped model that run once to prepare each token for the loop.
- **Core**: the shared middle layers that run repeatedly in a loop, reusing the exact same stored weights on every pass.
- **Coda**: the exit layers at the end of a looped model that run once to turn the finished state into next-word scores.

In November 2026, two major production models shipped this three-station pattern at opposite ends of the hardware spectrum: Thinking Machines Lab's local open-weight Inkling 2 Mini and Z.ai's datacenter closed-preview GLM-5.4. Both are **Mixture of Experts (MoE)** models, meaning they store specialist sub-blocks while waking up only a small slice of them for each token. A third 2026 release, IQuestLab's open-weight **IQuest-Coder-V1-40B-Loop** (January 1, 2026), took the rare whole-stack exception. It runs all `80` physical layers (about `40B` parameters) for every token rather than a Mixture of Experts, looping the full stack twice to reach `160` logical visits. On Pass 2, a learned gate blends Pass 1's global cache with a `64`-token local window. Every architectural count below comes from published specifications and explicit arithmetic derived from them.

| Dimension | Inkling 2 Mini (Thinking Machines Lab) | GLM-5.4 (Z.ai / Zhipu AI) |
|---|---|---|
| Release & access | Nov 20, 2026; open weights (Apache 2.0) | Nov 23, 2026; closed preview (API & open weights promised later, no date) |
| Target hardware | Consumer / local (32 GB+ Mac, DGX Spark, 24–32 GB GPU) | Frontier datacenter cluster |
| Physical layers | `24` decoder layers | `78` layers from GLM-5 base |
| Three-station layout | `6` prelude (`0–5`) + `12` core (`6–17`) x `3` + `6` coda (`18–23`) | `26` prelude (`1–26`) + `28` core (`27–54`) x `2` + `24` coda (`55–78`)* |
| Logical layer visits | `48` per token (`2.0x` physical depth) | `106` per token (`+35.9%` over `78`) |
| Stored parameters | ~`26.4B` (~`20 GB` in compact 4-bit and 8-bit formats) | ~`744B–750B` (GLM-5 Mixture of Experts base) |
| Active parameters / token | ~`3.1B` to `3.4B` unique single-pass; ~`5.4B` effective active across 3 passes** | `40B` in GLM-5 base; exact looped GLM-5.4 active count not publicly disclosed |
| How it was built | Looped Mixture of Experts; exact pretraining compute not publicly disclosed | Retrofitted from pre-trained GLM-5 base with ~`10%` continued training compute |

*\*Technical summaries citing Z.ai's launch post report the 26 / 28x2 / 24 split. Exact zero-indexed tensor names cannot be independently verified until a public `config.json` ships.*
*\*\*Summary pages differ slightly on Inkling 2 Mini's single-pass active count: Hugging Face and Artificial Analysis cite ~`3.1B`, Thinking Machines Lab and LM Studio summaries cite ~`3.4B`, and vLLM engineering notes cite ~`3.5B` (likely reflecting embedding, vision, and gate accounting). Every source agrees on ~`26.4B` stored and ~`5.4B` effective active evaluations across 3 passes.*

### Why 3 passes of 3.4B equals 5.4B (not 10.2B)

Check the arithmetic on Inkling 2 Mini's active weights. Because it is a Mixture of Experts model, a single pass through all 24 physical layers wakes up only about `3.1B` to `3.4B` active parameters out of `26.4B` stored. Running three passes does **not** triple that number to `9.3B` or `10.2B`, because the 6 prelude layers and 6 coda layers run only **once**. Only the 12 middle core layers loop, adding roughly `1.0B` active parameter reads on pass 2 and another `1.0B` on pass 3 to reach about `5.4B`.

### Two surprises in the production comparison

First, look at how GLM-5.4 was trained. You might expect training a looped model from step zero to beat modifying an existing stacked model. Z.ai reports the opposite: in their experiments, training a looped model from scratch lost to a standard stacked model at equal training compute. Instead, Z.ai took the already pre-trained 78-layer GLM-5 base model and adapted its 28 middle layers to loop twice using roughly `10%` extra continued training compute (testing the recipe at 1B, 4B, 30B, and 750B scale).

Second, look at monitorability and benchmark transparency. Silent latent reasoning inside loop passes is compact, yet humans cannot read a hidden list of 2,304 numbers per token the way they read a printed Chain-of-Thought transcript. Production Inkling 2 Mini runs a fixed 3 passes. Alongside it, Thinking Machines Lab released an open companion research model (`TML-d24-varloop-research`) that supports `1` to `5` variable loop passes so safety teams can study how to audit silent reasoning.

Keep creator benchmarks strictly separated from undisclosed numbers:

- **Inkling 2 Mini** shipped open weights alongside public benchmark tables. Thinking Machines Lab reports about `79.2%` on SWE-bench Verified (real software coding tasks) and `48.2%` on DeepSWE v1.1 (compared with `42.2%` for Qwen3.8-27B). Official Apple Silicon tokens-per-second figures and pretraining token totals have not been publicly disclosed.
- **GLM-5.4** launched with a clear disclosure gap. Z.ai published no official technical report and no standard 750B coding or math scorecard at launch. The concrete benchmark jumps Z.ai published (`19.17%` to `30.42%` on AIME 2025 competition math and `47.58%` to `56.26%` on GPQA-Diamond graduate science with `+10%` compute, alongside `10%` to `14%` shorter replies) come from smaller **30-billion-parameter test models**, not the 750B preview. Z.ai also reported an internal 200-task win rate (~`51.1%` over GLM-5.3) and claimed `2T` to `3T`-class reasoning equivalence (unverified externally; one third-party tracker logged `33.2/60`, or `55.3%`, on King Bench 4). Exact gate equations, looped active parameter totals, and an open-weight release date remain undisclosed.

**Check.** Suppose a looped model has `4` prelude layers, `10` core layers looped `3` times, and `4` coda layers. How many physical layers does it store, and how many logical layer visits does each token complete? It stores `18` physical layers (`4 + 10 + 4`), while every token completes `38` logical layer visits (`4 + 10 x 3 + 4`).

## The two hidden bills: KV cache and memory bandwidth

Shrinking 48 layers down to 24 physical layers fits a strong model into a 20 GB file. Yet holding the weights is only one part of running an AI model. When every token loops through the core multiple times, two hidden systems bills come due: conversation memory and memory traffic.

### Hidden bill 1: shrinking weights does not shrink a per-loop KV cache

During a chat, attention blocks save earlier tokens' summaries in a **KV cache** (short for key-value cache): the saved keys and values from earlier words in a conversation so the model does not recompute past words on every step.

In a standard stacked model, cutting layer count in half cuts the KV cache in half too. In a looped model, the core rewrites each token's numbers on every pass. Pass 1's keys and values capture first-pass states, while Pass 2's and Pass 3's keys and values capture deeper, revised states. If the runtime saves a separate KV cache slot for every loop pass, conversation memory still scales with **logical** depth, not physical layers.

We calculated exact raw two-byte budgets (excluding runtime allocator overhead) for a controlled 24-effective-layer model with 2,048 numbers per token and a shared 65,536-word vocabulary table at `4,096` and `32,768` tokens, and checked the ratios with live two-byte buffer allocations in Python:

| 24-effective-layer design | Stored weights | KV at 4K tokens | KV at 32K tokens | Total at 32K tokens | Single-token weight traffic (no SRAM fit) |
|---|---:|---:|---:|---:|---:|
| `Stacked 24x1` (24 unique blocks) | `2,395.1 MB` | `201.3 MB` | `1,610.6 MB` | `4,005.8 MB` | `2,395.1 MB/tok` |
| `Looped-A 6x4` (per-loop KV) | `800.1 MB` | `201.3 MB` | `1,610.6 MB` | `2,410.7 MB` | `2,395.1 MB/tok` |
| `Looped-B 6x4` (shared KV) | `800.1 MB` | `50.3 MB` | `402.7 MB` | `1,202.8 MB` | `2,395.1 MB/tok` |
| `Looped-C 2+4x5+2` (shared KV) | `977.3 MB` | `67.1 MB` | `536.9 MB` | `1,514.2 MB` | `2,395.1 MB/tok` |

Look closely at row 2 (`Looped-A`). Replacing 24 unique blocks with 6 blocks looped 4 times cut stored weights `3x` from `2,395.1 MB` down to `800.1 MB`. Yet at 32K tokens, per-loop KV caching stays pinned at `1,610.6 MB`, double the weight of the entire model itself. Meanwhile, the single-token working list being handed around the loop stays fixed at `4,096` bytes regardless of loop count. Switching to shared KV (`Looped-B`) cuts KV `4x` to `402.7 MB`, though overwriting Pass 1's keys with later passes trades away per-pass memory precision.

### How Inkling 2 Mini and GLM-5.4 tame 1M-token KV caches

Both Inkling 2 Mini and GLM-5.4 support 1,000,000-token contexts, yet they solve the looped KV bill in opposite ways:

- **Inkling 2 Mini uses per-pass KV caches capped by sliding windows.** Production Inkling 2 Mini allocates separate KV slots for all 48 logical layer visits. To stop 48 full caches from exploding, Thinking Machines Lab uses a 5-to-1 ratio of **sliding-window attention** (attention that only keeps saved keys and values for a fixed slice of the most recent tokens instead of the whole conversation) to full attention. Only physical layers 5, 11, 17, and 23 use full attention (`8` full-attention logical visits across the 3 core passes). The other `40` logical visits keep only the latest `1,024` tokens (`160 MiB` total fixed cap in two-byte storage).
- **GLM-5.4 reuses Pass 1's selective global cache plus a tiny local sleeve.** Z.ai documents that GLM-5.4 uses selective (sparse) global attention, reading only the most relevant earlier positions instead of every word. Pass 2 reuses Pass 1's selective global KV cache and lookup indices directly (zero extra lookup work) and adds only a `128`-token local sliding window. We calculated that `128` tokens equals `0.0128%` of a `1,000,000`-token context (`0.0122%` of binary 1M, `1,048,576` tokens).

See how much Inkling 2 Mini's 5-to-1 layout saves, calculated directly from its published attention dimensions in two-byte storage (`4 KiB` per layer visit per token):

| Context length | Inkling 2 Mini actual (8 full + 40 SWA-1024) | Without looping (4 full + 20 SWA-1024) | If all 48 logical visits kept full attention |
|---|---:|---:|---:|
| `32K` (`32,768` tok) | `1.16 GiB` | `0.58 GiB` | `6.00 GiB` |
| `128K` (`131,072` tok) | `4.16 GiB` | `2.08 GiB` | `24.00 GiB` |
| `1M` (`1,048,576` tok) | `32.16 GiB` | `16.08 GiB` | `192.00 GiB` |

Looping three times still doubled Inkling 2 Mini's full-attention KV bill (`16.08 GiB` to `32.16 GiB` at 1M tokens). Even so, the 5-to-1 sliding-window layout kept it **6x smaller** than the `192.00 GiB` that full attention on all 48 visits would demand.

One more KV trap appears when models let easy words exit early while hard words keep looping. The **Mixture-of-Recursions** study exposed a **missing-KV deadlock**: if word 5 stops after Loop 2, then when word 6 reaches Loop 4 it has no Loop-4 keys and values from word 5 to read. Runtimes either fix the loop count per batch (as production Inkling 2 Mini, GLM-5.4, and IQuest-Coder-V1-40B-Loop do) or share earlier passes' keys across later depths.

### Hidden bill 2: the on-chip SRAM versus main-memory bandwidth wall

Even after taming KV capacity, generating text one token at a time is usually limited by **memory bandwidth**: how fast a chip can move stored weights and cached numbers from main memory into the compute units on each step.

Look back at the rightmost column of our 24-effective-layer budget table. Why did `Looped-A` (`800.1 MB` total weights) still stream `2,395.1 MB` per token from main off-chip memory (high-bandwidth memory, called HBM), identical to `Stacked 24x1`?

Because of chip memory hierarchy. A modern GPU or laptop chip has only roughly `50` to `100 MB` of fast on-chip static RAM (SRAM or L2 cache) right beside its math units. In our 24-effective-layer budget, the 6-block looped core is `531.7 MB`. When Pass 1 finishes block 6, block 1's weights have already been evicted from on-chip SRAM back to main memory. Pass 2 must drag all `531.7 MB` across the main-memory bus again, and Passes 3 and 4 do the same. Only when the entire looped core stays inside on-chip SRAM does single-token weight traffic drop from `2,395.1 MB/tok` to `800.1 MB/tok`.

The same physics applies at real scale. Inkling 2 Mini's 12-layer core holds roughly `10 GB` of stored weights (touching roughly `1 GB` of active experts per pass), far larger than a GPU's on-chip SRAM. During single-user generation, the chip reads roughly `5.4B` effective active parameter evaluations per token, not `3.1B` to `3.4B`. Community RTX 5090 and RTX PRO 6000 reports of roughly `60` to `97` tokens per second reflect that `5.4B` traffic profile.

To spread those repeated weight reads across multiple words at once, Inkling 2 Mini ships with a tiny helper model called **DSpark** (a speculative drafter weighing roughly `0.4` to `0.65 GB`). DSpark guesses up to `7` next tokens ahead, letting the main model verify all `7` tokens in a single sweep through its weights. Custom inference chips with huge on-chip SRAM pools could turn weight reuse into a direct bandwidth gain. Conventional GPUs collect the storage win today and rely on batching or speculative drafting to save bandwidth.

**Check.** A chip has `64 MB` of fast on-chip SRAM, and a looped model's shared core takes `531.7 MB` in main memory and loops `4` times per token. Does looping cut off-chip weight traffic per generated token by 4x? No. Because `531.7 MB` cannot stay inside `64 MB` of on-chip SRAM, earlier core weights are evicted before the next loop pass begins, so the chip re-streams the full core on every pass (`2,395.1 MB/tok` total, matching the 24-block stacked model).

### In code: production KV math and live two-byte buffers

First, `kv_compare.py` (complete 22 lines) calculates Inkling 2 Mini's exact raw two-byte (`bfloat16`) KV payload (`8` KV heads x `128` head dimension = `4,096 B` per layer visit per token) across `32K`, `128K`, and `1M` contexts alongside GLM-5.4's `128`-token Pass-2 local window share:

```python
# kv_compare.py
# Exact BF16 KV math: Inkling 2 Mini (5:1 SWA) vs GLM-5.4.
BPV = 2                        # 2 bytes per bfloat16 number
PER_L = 2 * 8 * 128 * BPV      # K+V, 8 KV heads, 128 dim
GIB = 1024 ** 3

# Inkling 2 Mini: 24 phys -> 6 + 12*3 + 6 = 48 logical
# Full attn at layers 5, 11, 17, 23 -> 8 full + 40 SWA-1024
swa_cap = 40 * 1024 * PER_L    # 160 MiB fixed SWA cap

for tag, ctx in (("32K", 32_768), ("128K", 131_072),
                 ("1M", 1_048_576)):
    act = (8 * ctx * PER_L + swa_cap) / GIB
    nol = (4 * ctx * PER_L + 20 * 1024 * PER_L) / GIB
    all48 = (48 * ctx * PER_L) / GIB
    print(f"Inkling @{tag:<4}: {act:5.2f} GiB"
          f" (no-loop {nol:5.2f}, all-48 {all48:6.2f})")

# GLM-5.4: 78 phys -> 26 + 28*2 + 24 = 106 logical passes
# Pass 2 reuses Pass-1 sparse KV + 128-tok local window
pct = 100.0 * 128 / 1_000_000
print(f"GLM-5.4: 78 -> 106 layers; pass-2 = {pct:.4f}% of 1M")
```

```text
$ python3 -B kv_compare.py
Inkling @32K :  1.16 GiB (no-loop  0.58, all-48   6.00)
Inkling @128K:  4.16 GiB (no-loop  2.08, all-48  24.00)
Inkling @1M  : 32.16 GiB (no-loop 16.08, all-48 192.00)
GLM-5.4: 78 -> 106 layers; pass-2 = 0.0128% of 1M
```

Next, `kv_cache_tradeoff.py` allocates real dense 2-byte `array("H")` buffers (matching `bfloat16`/`float16` raw payload width without claiming PyTorch GPU allocator overhead) and computes the 24-effective-layer LLM budget (`d=2048`, `8` KV heads of `64`, SwiGLU `5504`, tied `65,536` vocab) and HBM-per-token traffic:

```python
# kv_cache_tradeoff.py (excerpt: dense 2-byte buffer allocation)
from array import array

BPV = 2  # 2 bytes per value (bfloat16 / float16 storage width)


def alloc_2byte(shape):
    """Allocate a real dense 2-byte numeric buffer and measure exact bytes."""
    n = 1
    for dim in shape:
        n *= dim
    buf = array("H", [0]) * n
    return shape, len(buf) * buf.itemsize
```

```text
$ python3 -B kv_cache_tradeoff.py
=== PART 1: LIVE ALLOCATED 2-BYTE BUFFERS (24 eff layers) ===
activation stream (1, 128, 64): 16,384 B (reused across loops)
Stacked 24x1             | W (24, 43136) 2,070,528 B | KV (24, 2, 2, 128, 16)  393,216 B
Looped 6x4 (per-loop)    | W (6, 43136)    517,632 B | KV (24, 2, 2, 128, 16)  393,216 B
Looped 6x4 (shared KV)   | W (6, 43136)    517,632 B | KV (6, 2, 2, 128, 16)   98,304 B
Hybrid 2+4x5+2 (shared)  | W (8, 43136)    690,176 B | KV (8, 2, 2, 128, 16)  131,072 B

=== PART 2: 24-EFF-LAYER LLM BUDGET (d=2048, BF16, 32K ctx) ===
Design                      Weights    KV@4K   KV@32K  Tot@32K  HBM/tok
-----------------------------------------------------------------------
Stacked 24x1 (24 uniq)     2395.1MB  201.3MB 1610.6MB 4005.8MB 2395.1MB
Looped-A 6x4 (per-loop)     800.1MB  201.3MB 1610.6MB 2410.7MB 2395.1MB
Looped-B 6x4 (shared KV)    800.1MB   50.3MB  402.7MB 1202.8MB 2395.1MB
Looped-C 2+4x5+2 (shared)   977.3MB   67.1MB  536.9MB 1514.2MB 2395.1MB
1 unique block = 44,306,432 params (88.61 MB BF16)
6-block core = 531.7 MB -> SRAM-resident HBM/tok = 800.1 MB
1-token decode residual vector = 4,096 B (constant across loops)

=== PART 3: INKLING 2 MINI vs GLM-5.4 KV-CACHE ARITHMETIC ===
Inkling 2 Mini: 8 full + 40 SWA-1024 = 48 logical visits
  growth = 32 KiB/tok | SWA cap = 160 MiB
  @32K  (   32,768 tok): actual  1.16 GiB | no-loop  0.58 GiB | all-48-full   6.00 GiB
  @128K (  131,072 tok): actual  4.16 GiB | no-loop  2.08 GiB | all-48-full  24.00 GiB
  @1M   (1,048,576 tok): actual 32.16 GiB | no-loop 16.08 GiB | all-48-full 192.00 GiB
GLM-5.4: 78 phys -> 106 logical (+35.9% depth)
  Pass-2 extra KV window: 128 tokens = 0.0128% of 1,000,000 (0.0122% of 1M binary)
```

## What breaks when you loop, and how real models stop it

Every standard Transformer block uses a **residual connection**: it adds each layer's update back onto the incoming list of numbers instead of discarding the incoming list. Across a fixed stack of distinct layers, training tunes each layer for its exact slot. Running the same weights in a loop breaks that balance in three distinct ways.

We reproduced all three failures directly on our trained pure-Python transformers (`608`-weight `Looped 1x4` and `2,192`-weight `Stacked 4x1`) on this CPU, tracking unseen test accuracy alongside each token's average activation size (its overall magnitude before the final scorer):

| Real local failure test (120 unseen chains) | What we changed | Measured activation size | Unseen test accuracy | Real-world counterpart & fix |
|---|---|---:|---:|---|
| 1. Un-normalized residual loop (`Looped 1x4`) | Turned off per-block rescaling; looped `k = 1` to `20` | `1.34` (`k=1`) -> `366.12` (`k=12`) -> `34,396.59` (`k=20`, `25,669x` blow-up) | `16.7%` -> `0.0%` (`k=12`, 0 of 120) | Per-block normalization keeps inputs bounded on every pass |
| 2. Naive zero-shot retrofit (`Stacked 4x1`, `83.3%` baseline) | Looped middle blocks `1–2` `2x`, `3x`, `4x` with no gate | Exit-in size `8.06` -> `13.26` -> `18.01` -> `22.47` (`2.8x` jump) | `83.3%` locally (deep 78-layer GLM-5 broke under this spike) | Cross-pass gate started nearly closed (`0.05` pins size to `8.78`); Inkling & GLM-5.4 gates |
| 3. Over-looping past trained horizon (`Looped 1x4`, rescaling ON) | Ran `k = 4`-trained model out to `k = 8, 12, 16, 20, 24` | `7.33` (`k=4`) -> `23.66` (`k=12`) -> `30.98` (`k=16`) -> `45.57` (`k=24`, `6.2x` drift) | `83.3%` (`k=4..12`) -> `69.2%` (`k=16`) -> `52.5%` (`k=24`) | Train across varied depths (Huginn-3.5B, `TML-d24-varloop-research`) and add input injection |

### Failure 1: repeating additions without rescaling explodes the numbers

Take our trained `608`-weight `Looped 1x4` model and turn off its per-block rescaling (normalization) so every loop adds raw block outputs back onto the running list. At loop 1, mean activation size sits at `1.34`. By loop 8 it reaches `33.32`. By loop 10 it jumps past `108.97` and accuracy collapses to `10.8%`. At loop 12 (`366.12`), accuracy hits `0.0%` (zero correct answers out of 120 unseen chains). By loop 20, activation size hits `34,396.59`, a `25,669x` explosion heading toward two-byte numerical overflow (`65,504` in `float16`).

Normalization before every sub-block stops that multiplicative feedback by rescaling the list entering the weights back to a steady range on every pass.

### Failure 2: naively looping a stacked model blinds its exit layers

Suppose you already have a trained stacked model and try Z.ai's retrofit trick by running its middle blocks extra times with no new control. In our local check, our trained `Stacked 4x1` model enters its final block (its coda) at an activation size of `8.06`. Looping its middle two blocks 2, 3, and 4 times pushed that coda-entering size up `2.8x` to `13.26`, `18.01`, and `22.47`.

Our tiny 4-block stack survived that `2.8x` spike locally, still scoring `83.3%` on 120 unseen chains. At 750B scale, Z.ai documented that naively looping GLM-5's middle layers caused activation magnitudes to blow up and broke downstream coda layers. The fix is a **cross-pass gate**: a learned valve that controls how much each new loop pass writes into the running state, preventing numbers from drifting or blowing up.

Starting that valve nearly closed lets the retrofitted model behave like the working stacked baseline on step one and open the extra passes gradually during continued training. When we added a `5%` (`0.05`) valve on extra passes in our `Stacked 4x1` check, exit-entering activation size barely moved (`8.06` -> `8.30` -> `8.54` -> `8.78`) while holding `83.3%` accuracy. Both November 2026 production models rely on learned cross-pass valves:

- **Inkling 2 Mini** restarts every core pass from the prelude output and blends cross-pass attention-residual messages on passes 2 and 3 through compact learned valves (four rank-64 gated controllers per core layer) started closed.
- **GLM-5.4** uses Gated Progressive Updates: per-token learned gates where Pass 1 writes lightly to build global context and Pass 2 opens wider when harder logic demands deeper refinement.

Alongside gates, several looped designs use **input injection**: feeding a copy of the original starting input back into the loop on each pass so repeated passes stay anchored to the prompt. **Huginn-3.5B** (`2` prelude + `4` core + `2` coda = `8` unique layers) injects the prelude state at every recurrent step, allowing it to unroll up to `32` passes (`132` effective layers) without forgetting what the prompt originally said.

### Failure 3: turning the loop dial past training degrades answers

A tempting belief is that once normalization is on, you can crank any looped model from 4 passes up to 16 or 24 passes at test time and get deeper reasoning for free. Our third local run refutes that cleanly.

With normalization turned ON, our `k = 4`-trained `Looped 1x4` model climbed smoothly from `33.3%` (`k=1`) to `50.0%` (`k=2`) to `66.7%` (`k=3`) to `83.3%` (`k=4`, activation size `7.33`). When we pushed it past its trained horizon to `k = 8` and `k = 12`, unseen 5-hop and 6-hop accuracy stayed at zero while the running state kept accumulating updates (`16.03`, then `23.66`). By `k = 16` (`30.98`), accuracy fell to `69.2%` as 17 of 20 easy 1-hop chains broke. By `k = 24` (`45.57`, a `6.2x` drift), accuracy crashed to `52.5%` and every single 2-hop chain failed.

Pre-block rescaling did not stop this drift because it bounds only the list of numbers *entering* the block, while the un-gated residual connection still adds another update onto the running state on every extra pass. After 24 un-trained passes, the running state drifted far outside the range of values the output scorer ever saw during training. True test-time depth scaling requires training the model across varied loop counts (as in Huginn-3.5B and `TML-d24-varloop-research`), not turning up the pass counter on a fixed-depth checkpoint.

**Check.** Why do both Inkling 2 Mini and GLM-5.4 start cross-pass gates closed or nearly closed instead of fully open at `1.0`? Starting closed prevents extra loop passes from suddenly multiplying the activation magnitude entering the coda layers (`8.06` to `22.47` in our naive retrofit test), letting training open each gate gradually only where an extra pass reduces error.

### In code: reproducing all three looping failures

This script introduces one measurement for code diagnostics: the **activation norm**, a single number measuring the overall size of a token's list of temporary activations. If it grows unchecked across loops, downstream layers break. In Python, it is the Euclidean length `math.sqrt(sum(v * v for v in h))`.

`loop_failure.py` imports `train_model` directly from `stacked_vs_looped.py` and runs a shared `run_seq` helper that toggles `norm_on` and scales each pass's residual write by `g_scale` (using a `0.05` closed-init gate in Part 2). Here is the verbatim excerpt of the three failure loops and the full captured output:

```python
# loop_failure.py (excerpt: the three failure sweeps)
    for k in (1, 4, 8, 10, 12, 16, 20):
        acc, nrm, hist = run_seq(m_loop4, [(m_loop4.blocks[0], 1.0)] * k, te, norm_on=False)
        flag = "  > FP16 max!" if nrm > 65504 else ""
        print(f"  k={k:>2}: acc={acc:5.1f}% | ||h||={nrm:10.2f}{flag}", flush=True)

    for r in (1, 2, 3, 4):
        seq_n = [(m_stk4.blocks[0], 1.0)] + [(b, 1.0) for _ in range(r) for b in (m_stk4.blocks[1], m_stk4.blocks[2])] + [(m_stk4.blocks[3], 1.0)]
        seq_g = [(m_stk4.blocks[0], 1.0)] + [(b, 1.0 if p == 0 else 0.05) for p in range(r) for b in (m_stk4.blocks[1], m_stk4.blocks[2])] + [(m_stk4.blocks[3], 1.0)]
        an, nn, _ = run_seq(m_stk4, seq_n, te, norm_on=True, measure_coda_in=True)
        ag, ng, _ = run_seq(m_stk4, seq_g, te, norm_on=True, measure_coda_in=True)
        print(f"  mid={r}x ({2+2*r:>2}L) | naive ||h||={nn:5.2f} ({an:5.1f}%) | gate=0.05 ||h||={ng:5.2f} ({ag:5.1f}%)", flush=True)

    for k in (1, 2, 3, 4, 8, 12, 16, 20, 24):
        acc, nrm, hist = run_seq(m_loop4, [(m_loop4.blocks[0], 1.0)] * k, te, norm_on=True)
        print(f"  k={k:>2}: acc={acc:5.1f}% | ||h||={nrm:5.2f} | preds={hist}", flush=True)
```

```text
$ python3 -B loop_failure.py
=== 1. NAIVE UN-NORMALIZED RESIDUAL LOOP (no RMSNorm, no gate) ===
  k= 1: acc= 16.7% | ||h||=      1.34
  k= 4: acc= 50.0% | ||h||=      1.74
  k= 8: acc= 66.7% | ||h||=     33.32
  k=10: acc= 10.8% | ||h||=    108.97
  k=12: acc=  0.0% | ||h||=    366.12
  k=16: acc= 15.0% | ||h||=   2231.71
  k=20: acc= 25.0% | ||h||=  34396.59

=== 2. NAIVE ZERO-SHOT RETROFIT OF STACKED 4x1 (looping blocks 1-2) ===
  mid=1x ( 4L) | naive ||h||= 8.06 ( 83.3%) | gate=0.05 ||h||= 8.06 ( 83.3%)
  mid=2x ( 6L) | naive ||h||=13.26 ( 83.3%) | gate=0.05 ||h||= 8.30 ( 83.3%)
  mid=3x ( 8L) | naive ||h||=18.01 ( 83.3%) | gate=0.05 ||h||= 8.54 ( 83.3%)
  mid=4x (10L) | naive ||h||=22.47 ( 83.3%) | gate=0.05 ||h||= 8.78 ( 83.3%)

=== 3. OVER-LOOPING TRAINED k=4 MODEL PAST ITS HORIZON (RMSNorm ON) ===
  k= 1: acc= 33.3% | ||h||= 3.91 | preds=[20, 0, 100, 0, 0, 0]
  k= 2: acc= 50.0% | ||h||= 3.57 | preds=[20, 20, 0, 80, 0, 0]
  k= 3: acc= 66.7% | ||h||= 4.02 | preds=[20, 20, 20, 60, 0, 0]
  k= 4: acc= 83.3% | ||h||= 7.33 | preds=[20, 20, 20, 20, 40, 0]
  k= 8: acc= 83.3% | ||h||=16.03 | preds=[20, 20, 20, 20, 40, 0]
  k=12: acc= 83.3% | ||h||=23.66 | preds=[20, 20, 20, 20, 40, 0]
  k=16: acc= 69.2% | ||h||=30.98 | preds=[3, 20, 37, 20, 40, 0]
  k=20: acc= 69.2% | ||h||=38.30 | preds=[23, 20, 37, 20, 20, 0]
  k=24: acc= 52.5% | ||h||=45.57 | preds=[23, 0, 37, 40, 20, 0]
```

Watch the `preds` histogram in Part 3 (`20` test chains exist for each true hop distance `1..6`). At `k = 4`, the model solves distances `1..4` cleanly (`20, 20, 20, 20`) and collapses distances `5` and `6` into `40` predictions on class 5. Pushing to `k = 16` corrupts 17 of the 20 distance-1 chains (`preds[0]` drops from `20` to `3`). By `k = 24`, every distance-2 chain disappears (`preds[1]` hits `0`) as residual norm climbs `6.2x` to `45.57`.

## How looped models are wired and served in real engines

On disk, a looped model file looks almost ordinary. It stores each physical layer's weights once, with zero copies of the middle core. A few small configuration lines record where the core begins, where it ends, how many passes to run, and where the compact cross-pass valves sit. Yet dropping that file into an unmodified serving engine breaks its replies right away.

### The serving-engine overwrite bug and logical cache slots

Standard serving engines such as `llama.cpp`, `vLLM`, and `SGLang` were built on a one-to-one assumption: layer number `6` names both weight block `6` and conversation-memory shelf `6`. When a looped model sends word `0` through physical layer `6` on Pass 1, the engine saves word `0`'s Pass-1 key and value on shelf `6`. Moments later, word `0` loops back through physical layer `6` on Pass 2. An unmodified engine writes Pass 2's deeper key and value straight over shelf `6`, wiping out Pass 1's notes.

When word `1` arrives and runs Pass 1 at layer `6`, it tries to read word `0`'s Pass-1 notes and gets word `0`'s Pass-2 notes instead. We traced a concrete two-token, two-pass attention read on this CPU (`engine_kv_remap.py`). Word `0` saves a Pass-1 key of `1` and value of `10`, while word `1` holds a matching Pass-1 key of `1` and value of `20`, so their true equal blend is `15.00`. When Pass 2 overwrites shelf `6` with word `0`'s deeper key (`9`) and value (`90`), that much larger key pulls almost all attention weight onto `90`. Word `1`'s readout jumps to `89.98` instead of `55` or `15.00`:

| Serving-engine memory rule | Weight copies stored | Logical KV shelves for Inkling 2 Mini | Word 1 Pass-1 attention readout | Error vs. true `15.00` |
|---|---:|---:|---:|---:|
| Unmodified engine (one shelf per physical layer) | `1x` (`24` blocks) | `24` (Pass 2 overwrites Pass 1) | `89.98` | `+74.98` (corrupted) |
| Decoupled engine (`llama.cpp`, `vLLM`, `SGLang` patches) | `1x` (`24` blocks) | `48` (isolated shelf per pass) | `15.00` | `0.00` (exact) |
| Hybrid mode (GLM-5.4 style: Pass-1 global + 128-slot ring) | `1x` (`78` blocks) | Pass-1 global + `128`-token local ring | `15.00` | `0.00` (`0` extra global slots) |

That overwrite bug is the exact cause behind early `llama.cpp` builds printing gibberish on Inkling 2 Mini before dedicated loop patches landed. A second bug strikes before the first token even runs. A standard memory estimator counts `24` physical layers, reserves only half the conversation memory needed for `48` logical visits, and crashes out of memory on long chats.

Every production runtime fixed both bugs by separating physical weight lookup from a **logical cache slot**: a separate shelf in the model's conversation memory reserved for one specific pass through a shared block, so pass two does not overwrite pass one's notes.

On Inkling 2 Mini, updated serving engines load the `24` physical weight blocks once in memory with zero extra copies. Physical layer `6` maps to logical cache slots `6`, `18`, and `30` across its three passes. Physical layer `17` maps to slots `17`, `29`, and `41`, while coda layer `23` lands at slot `47`.

### Why 2026 production looped models fix their pass counts

Once an engine separates physical weights from logical cache slots, a follow-up question appears. Why do all three 2026 production looped models lock every word to a fixed number of passes (`3` core passes in Inkling 2 Mini, `2` core passes in GLM-5.4, and `2` full-stack passes in IQuest-Coder-V1-40B-Loop) instead of letting easy words stop early?

Two hardware and serving realities drive that choice:

1. **Pre-recorded GPU blueprints and lockstep batches.** Modern serving engines hit peak speed by recording a full forward pass ahead of time as one fixed GPU blueprint, then running mixed batches of users' tokens in lockstep. Fixed pass counts let `vLLM` and `SGLang` execute that blueprint across every pass without pausing for the CPU. They also let Inkling 2 Mini run its `DSpark` helper drafter (`7` guessed tokens verified at once).
2. **Mid-batch stalls and missing cache shelves.** If some tokens inside a batch halt at Pass 2 while neighboring tokens keep running to Pass 4, that fixed GPU blueprint breaks. Active batches split into uneven pieces, and later tokens hit the missing-KV deadlock from Section 3. Research teams have explored three workarounds. Mixture-of-Recursions separates cache masks by pass depth so deeper tokens read only tokens that reached that pass (`up to 2x` reported throughput). Ouro reuses each token's final-pass cache across later steps for a `4x` memory cut, after finding that reusing first-pass caches alone crashed math accuracy to `8%–18%`. Continuous Depth-wise Batching packs tokens at different loop depths together, showing `2.66x` to `2.76x` higher throughput in modeled simulation, though live GPU production numbers remain unverified. In practice, dynamic early-exit cache lifecycles proved tricky enough that native Ouro support was merged into `vLLM` and later removed.

A 2026 wave of serving research shrinks looped conversation memory without throwing passes away by compressing the small changes between passes. MELT combines a gated shared cache with a tiny local window (`~4x` KV cut reported). ResidualQuant keeps the final pass at full precision and stores earlier passes' small differences using two bits per number, reporting an `80.7%` theoretical KV cut and `2.73x` to `3.66x` faster single-batch decoding on an RTX 5090. LoopVQ compresses cross-loop cache differences down to a quarter-bit or half-bit per number inside `SGLang`, reporting `4.3x` to `6.1x` higher peak Ouro throughput without retraining.

**Check.** A serving team loads a 24-physical-layer model whose 12 middle layers loop 3 times into an engine that still allocates 24 KV-cache tables. Name both bugs that happen. First, Pass 2 overwrites Pass 1's keys and values in the middle layers, corrupting attention for later tokens (`15.00` to `89.98` in our trace). Second, the engine budgets only half the KV memory needed for `48` logical layer visits and risks crashing out of memory on long prompts.

### In code: remapping physical weights to logical KV slots and CUDA graphs

In production serving code, the fixed pre-recorded GPU blueprint above is a **CUDA graph**: a pre-recorded fixed blueprint of GPU operations that runs a whole forward pass at full speed without waiting on the CPU, which works smoothly when every token runs the same number of passes. Fixed pass counts let `vLLM` (PR `#69028`) and `SGLang` (PR `#51926`) unroll all logical visits into one static CUDA graph while allocating `48` logical PagedAttention and RadixCache slots against `24` physical weight modules.

In `llama.cpp` (PR `#32694` and `#32704`, `src/models/inkling2-loop.cpp`), the model file stores five GGUF loop metadata keys (`LLM_KV_LOOP_{START,END,COUNT,GATE_RANK,VARYING}`) alongside `1x` physical weights. Virtual KV and convolution slots `il >= n_phys` then map back to their physical weights through one modulo index helper:

```cpp
// src/models/inkling2-loop.cpp (documented llama.cpp PR #32694 / #32704)
int llama_model_inkling2_loop::layer_phys(int il) const {
    return il < n_phys ? il : core_start + (il - n_phys) % (core_end - core_start);
}
// n_slot = n_phys + (n_passes - 1) * (core_end - core_start)  // 24 -> 48
hparams.n_layer_all = n_slot;
for (int il = n_phys; il < (int) n_slot; ++il) {
    const int p = layer_phys(il);
    hparams.n_head_kv_arr[il] = hparams.n_head_kv_arr[p];
    hparams.is_swa_impl[il]   = hparams.is_swa_impl[p];
    hparams.is_recr_impl[il]  = hparams.is_recr_impl[p];
}
```

Our standalone pure-Python script `engine_kv_remap.py` (complete 53 lines) implements the exact Inkling 2 Mini slot remap (`24 -> 48`) and reproduces the two-token overwrite corruption (`89.98` vs. `15.00`) plus the GLM-5.4 hybrid read-only global + `128`-slot ring mode:

```python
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
```

```text
$ python3 -B engine_kv_remap.py
24 phys weights -> 48 KV slots (23->47)
phys  6 -> slots [6, 18, 30] (W[6] reused 3x)
phys 17 -> slots [17, 29, 41] (W[17] reused 3x)
buggy  kv[6]  : 89.98 (err +74.98)
fixed  kv[6]  : 15.00 (err   0.00)
hybrid g+ring : 15.00 (extra=0, ring=128)
```

## How looped models are trained within memory limits

Sharing middle weights shrinks the stored model file and shrinks the training optimizer tables that track how each weight changes. A tempting assumption is that training memory shrinks by the same factor. It does not.

### Why weight sharing does not shrink training activation memory

During training, a model runs forward to predict the next word, measures how wrong it was, and sends correction signals backward through every layer visit to nudge each weight in a better direction (called **backpropagation**). To compute those backward corrections, the GPU has to hold onto the temporary working numbers (activations) produced inside every block along the forward pass.

Even though a looped core reuses one set of weights `R` times, every pass writes brand-new temporary activations. Full backpropagation through time saves all `R` copies in GPU memory. We calculated exact two-byte activation memory for a `2` prelude + `6` core x `R` + `2` coda model (`2,048` numbers wide, `4,096`-token training sequence, `244.3 MB` per saved layer visit):

| Core passes `R` | Logical layers | Full backpropagation | Truncated (last 2 passes) | Truncated (last 1 pass) | Boundary checkpointing |
|---|---:|---:|---:|---:|---:|
| `R = 1` | `10` | `2.44 GB` | `2.44 GB` | `2.44 GB` | `0.41 GB` |
| `R = 2` | `16` | `3.91 GB` | `3.91 GB` | `1.95 GB` | `0.51 GB` |
| `R = 3` | `22` | `5.38 GB` | `3.42 GB` | `1.95 GB` | `0.61 GB` |
| `R = 4` | `28` | `6.84 GB` | `3.42 GB` | `1.95 GB` | `0.71 GB` |
| `R = 8` | `52` | `12.70 GB` | `3.42 GB` | `1.95 GB` | `1.12 GB` |

Across `1` to `8` core passes, full backpropagation multiplies activation memory **`5.2x`** from `2.44 GB` to `12.70 GB` for a single sequence. Teams cap that growth with two techniques:

1. **Boundary checkpointing:** Save only the small `16.8 MB` handoff state entering each layer (`0.41 GB` to `1.12 GB` at `R = 8`, `11.3x` smaller than full saving). During the backward pass, the GPU recomputes the inner block math on the fly, trading roughly one extra forward pass of compute for exact learning updates.
2. **Truncated backpropagation**: during training, saving memory by sending learning updates back through only the last few loop passes instead of every pass from the start. In our table above, sending updates back through only the final `2` core passes plus the coda caps activation memory flat at `3.42 GB` (`3.7x` smaller at `R = 8`), no matter how many earlier passes run.

### The truncation trap: starving the prelude (and how randomized depths cure it)

Truncated backpropagation looks like an easy win, yet using it naively on a fixed loop count breaks learning. We tested five training rules on our `608`-weight `Looped 1x6` pure-Python Transformer on this CPU (`120` unseen 10-node chains, hops `1` to `6`, `450` steps). In this one-block model, a single entry layer plays the prelude's role of lifting inputs into the core, just as a multi-layer prelude does in full models. The fourth column tracks that entry layer's average learning signal during training:

| Training rule (`Looped 1x6`, `608` weights) | Saved pass frames | Peak activation bytes | Entry learning signal | Unseen accuracy at `k = 6` | Test loss |
|---|---:|---:|---:|---:|---:|
| Full backpropagation (fixed `k = 6`) | `6` | `12,096 B` | `0.826` | `100.0%` | `0.003` |
| Truncated (fixed `k = 6`, last `2` passes) | `2` | `4,032 B` (`3x` less) | `0.000` (starved) | `54.2%` | `0.897` |
| Truncated (fixed `k = 6`, last `1` pass) | `1` | `2,016 B` (`6x` less) | `0.000` (starved) | `29.2%` | `1.313` |
| Randomized depth (`k` in `2..6`, full) | `6` | `12,096 B` | `1.943` | `100.0%` | `0.018` |
| Randomized depth (`k` in `2..6`, truncated `2`) | `2` | `4,032 B` (`3x` less) | `0.469` | `100.0%` | `0.074` |

Look at rows 2 and 3. When every training example runs `6` passes and updates stop after the last `2` passes, the backward signal halts at pass `4` and does not reach the entry layer (`0.000` learning signal). The entry weights stay frozen at their random starting values, dropping accuracy from `100.0%` down to `54.2%` (and `29.2%` when keeping only the final pass).

Now look at row 5, modeled on **Huginn-3.5B**'s training recipe. Instead of running every training step at `k = 6`, we randomly draw a loop count between `2` and `6` on each step while keeping truncated backpropagation capped at the final `2` passes. Whenever the coin flip picks `k = 2`, the `2`-pass backward window reaches all the way back to the entry weights (`0.469` average learning signal). Peak activation memory stays capped `3x` smaller (`4,032 B`), and accuracy recovers all the way to **`100.0%`** at `k = 6`.

Even better, randomized depth directly cures the over-looping horizon cliff we triggered in Section 4. We tested that exact randomized-depth model out to `k = 24` on unseen chains (`bptt_tradeoff.py` Part 3). A fresh fixed-4 control run trained in the same script gives the baseline (`68.3%` at `k = 16` and `51.7%` at `k = 24`, closely matching Section 4's drift):

| Test loop count `k` | Fresh fixed `k = 4` control | Randomized `2..6` (full) | Randomized `2..6` (truncated `2`) |
|---|---:|---:|---:|
| `k = 4` | `83.3%` | `80.0%` | `83.3%` |
| `k = 6` | `83.3%` | `100.0%` | `100.0%` |
| `k = 12` | `83.3%` | `83.3%` | `83.3%` |
| `k = 16` | `68.3%` | `54.2%` | `83.3%` |
| `k = 24` | `51.7%` | `54.2%` | `66.7%` |

Training across varied loop counts teaches the core to stay calm across changing pass counts, holding `83.3%` out to `k = 16` and `66.7%` at `k = 24` where the fixed-depth control fell to `51.7%`.

### Real-world training recipes and undisclosed boundaries

Published looped-model teams pair memory capping with tight stability controls because shared core weights receive `R` stacked updates on every step:

- **Huginn-3.5B** picks a random pass count on every training step from a skewed curve centered at `32` passes, sending updates back through only the final `8` passes with per-pass checkpointing. It wraps each sub-block in double normalization (both before and after each addition, called Sandwich RMSNorm), adds a learned input-injection connector, and lowered its top step size (peak learning rate) so tokens stopped collapsing toward one identical state.
- **Ouro-1.4B and 2.6B** cap total update size at `1.0` and stepped down from `8` passes to `4` passes across `7.7` trillion tokens to avoid deep-loop spikes. They trained their early-exit decision head in two stages: first guiding it away from defaulting to maximum depth, then freezing the main model and tuning the exit trigger on its own.
- **`TML-d24-varloop-research`** ran a middle-stage training pass across `1`, `2`, `3`, `4`, and `5` loops in a `1 : 2 : 6 : 2 : 1` mix centered on `3` passes.
- **Undisclosed production details:** As of December 2026, neither Thinking Machines Lab (for Inkling 2 Mini) nor Z.ai (for GLM-5.4) has publicly disclosed whether their flagship training runs used full or truncated backpropagation or what update-clipping limits they set.

**Check.** A team trains a 6-pass looped model with truncated backpropagation over the last 2 passes at a fixed depth of 6, and accuracy stalls at 54%. Why did it stall, and how do they fix it without tripling activation memory? At fixed depth `6`, a 2-pass backward cutoff stops at pass `4`, leaving the entry weights with `0.000` learning updates. Randomly sampling shorter depths (such as `2` to `6` passes per step) lets short draws reach and train the entry weights while keeping peak activation memory capped at `2` saved passes.

### In code: measuring BPTT activation memory and prelude starvation

In `bptt_tradeoff.py` (369 lines, pure Python 3.13.5 stdlib), analytical gradients verify against numerical finite differences (`eps = 1e-6`) to `2.91e-10` for Full BPTT (`k_grad = 4`) and `2.39e-10` for Truncated BPTT (`k_grad = 2`, asserting `grad(W_in) == 0.0`). Here is the exact cutoff logic that saves activations only for the final `k_grad` passes and skips `W_in` whenever `start_grad_pass > 0`:

```python
# bptt_tradeoff.py (excerpt: truncated-BPTT activation gate & prelude gradient guard)
    start_grad_pass = max(0, loops - k_grad)
    for p in range(loops):
        keep = (grads is not None) and (p >= start_grad_pass)
        ...
            if keep:
                caches.append((b, H, N1, inv1, Q, K, V, A, Ctx, H1, N2, inv2, Pre, Act))
            H = H2
    ...
    if start_grad_pass == 0:
        gWin = grads[id(m.W_in)]
        for t in range(T):
            rt = raw[t]
            for i in range(d):
                g = dH[t][i]
                if g == 0.0:
                    continue
                for j in range(3):
                    gWin[i][j] += g * rt[j]
```

Running the script prints the 10-to-52-layer BF16 memory table, the 5-way `Looped 1x6` training comparison, and the `k = 1..24` extrapolation sweep:

```text
$ python3 -B bptt_tradeoff.py
Grad check max_err: full=2.91e-10 | trunc(k_grad=2)=2.39e-10

=== PART 1: TRAINING ACTIVATION MEMORY (2 pre + 6 core x R + 2 coda, d=2048, seq=4K, BF16) ===
1 full saved layer = 29,824 vals/tok (244.3 MB @ 4K); 1 boundary ckpt = 16.8 MB
Passes R LogL      Full BPTT      Trunc k=2      Trunc k=1  Boundary Ckpt
-------------------------------------------------------------------------
R = 1      10   2.44 GB (10L)   2.44 GB (10L)   2.44 GB (10L)      0.41 GB
R = 2      16   3.91 GB (16L)   3.91 GB (16L)   1.95 GB ( 8L)      0.51 GB
R = 3      22   5.38 GB (22L)   3.42 GB (14L)   1.95 GB ( 8L)      0.61 GB
R = 4      28   6.84 GB (28L)   3.42 GB (14L)   1.95 GB ( 8L)      0.71 GB
R = 8      52  12.70 GB (52L)   3.42 GB (14L)   1.95 GB ( 8L)      1.12 GB

=== PART 2: FULL vs TRUNCATED BPTT ON LOOPED 1x6 (608 params, 450 steps) ===
Training Rule                MaxF  Act BF16 g(Win) g(Blk)  Acc@6   Loss
-----------------------------------------------------------------------
Full BPTT (fixed k=6)           6  12,096 B  0.826  0.662 100.0%  0.003
Trunc BPTT (fixed k=6, g=2)     2   4,032 B  0.000  1.326  54.2%  0.897
Trunc BPTT (fixed k=6, g=1)     1   2,016 B  0.000  0.468  29.2%  1.313
Rand depth (2..6, full)         6  12,096 B  1.943  1.823 100.0%  0.018
Rand depth (2..6, trunc=2)      2   4,032 B  0.469  0.666 100.0%  0.074

=== PART 3: TEST-TIME DEPTH EXTRAPOLATION (k=1..24) ===
Test k   Fixed k=4  Rand full  Rand trunc=2
-------------------------------------------
k = 1        33.3%      33.3%         33.3%
k = 2        50.0%      50.8%         50.0%
k = 4        83.3%      80.0%         83.3%
k = 6        83.3%     100.0%        100.0%
k = 8        83.3%     100.0%         83.3%
k = 12       83.3%      83.3%         83.3%
k = 16       68.3%      54.2%         83.3%
k = 20       53.3%      54.2%         66.7%
k = 24       51.7%      54.2%         66.7%
```

## Retrofitting an existing pretrained model into a looped model

Most AI teams do not have the budget to pretrain a frontier looped model from random weights. Remember Z.ai's surprise from Section 2: training looped from scratch lost at equal compute, while converting an already-trained stacked checkpoint won. That strategy is called **uptraining**: starting from an already-trained standard model, wiring its middle layers to loop with closed-start valves, and running a short extra training phase instead of training from scratch.

### Two goals and four published playbooks

Retrofitting splits cleanly by what you want to gain:

- **Depth-expansion retrofitting** keeps every stored physical layer and loops the middle core so the same file size thinks deeper (`GLM-5.4`, Shapiro's Qwen2.5 retrofit, and Training-Free sub-steps).
- **Parameter-compression retrofitting** folds a tall stack down into fewer shared physical layers plus small per-pass adapters so the file shrinks while keeping the same logical depth (`Relaxed Recursive Transformers`).

In all four playbooks, the structural surgery follows one rule: protect the pretrained model's step-zero behavior before opening any loop. Keep the entry prelude and exit coda untouched, and wire a feedback path around the middle core. Start cross-pass valves at zero (or initialize compression adapters from the leftover weight differences). Optionally clip on tiny narrow per-pass adjustment tables (called **Low-Rank Adaptation**, or **LoRA**, whose narrow inner width is its **rank**) so pass 2 and pass 3 can specialize slightly without copying the whole block.

| Playbook | Goal & base model | How it protects step zero & breaks symmetry | Extra compute or trainable weights | Reported outcome & honest limits |
|---|---|---|---|---|
| **A. GLM-5.4** (`z.ai/blog/glm-5.4`) | Depth expansion: `78 -> 106` layers (`26 + 28x2 + 24`, GLM-5 ~750B) | Per-token Gated Progressive Updates + Pass-1 sparse KV reuse and `128`-token local window | `~10%` extra continued training compute (+ 200K instruction tuning) | Beat from-scratch looping at equal compute; `30B` test models gained `+11.25` points on AIME 2025 (`19.17% -> 30.42%`) and `+8.68` on GPQA-Diamond (`47.58% -> 56.26%`) with `10%–14%` shorter replies. Official 750B scorecard & gate formula undisclosed. |
| **B. Relaxed Recursive Transformers** (`arXiv:2410.20672`) | Parameter compression: Gemma 2B folded `18 -> 9x2` (unshared ends, looped middle) | Per-loop LoRA adapters initialized from the largest weight differences (using Singular Value Decomposition, or SVD, `+6.5` points over zero-start) + matching the original model's outputs (teacher distillation) | `60B` tokens (`2%` of Gemma 2B's `3T` pretraining corpus) | Recovers **`58.4%`** average accuracy across language benchmarks vs. full Gemma 2B's **`58.6%`** (rank `512`), beating 1B scratch baselines by up to `+13.5` points. Separate tighter `0.44B–0.70B` compressed sweep scores `50.0%–52.0%` (keep distinct from `58.4%`). |
| **C. Shapiro Recurrent-Depth** (`arXiv:2608.11233`) | Depth expansion: Qwen2.5-0.5B (`6 + 12xT + 6`) | **Loop-1 identity bypass** (`0.0` drift on base checks) + a `1.61M`-weight connector feeding entry state back on passes `2+` + frozen base weights | **`6.01M`** trainable params (rank `16` LoRA + connector) vs. `180.6M` full-core tuning | On multi-step reasoning tasks, frozen-base LoRA (**`83.8%`**) ties full-core tuning (**`84.0%`**), holds `70.3%` at depth `18`, and beats fine-tuning the model to write out step-by-step words (**`53%` vs. `2.5%`** past depth `10`) at `7.6x` speed. |
| **D. Training-Free sub-steps** (`arXiv:2605.23872`) | Zero-training depth expansion on frozen `Qwen3`, `Llama-3.2`, `Moonlight` | Splits one 4-layer mid-block update into smaller fractional sub-steps so repeated passes do not overshoot, while locking each token to the same Mixture of Experts specialists across sub-steps | **`0%`** training compute, `0` extra weights (`15%–30%` slower inference) | Non-negative on `87%` of `45` benchmark tests (`+2.64` points MMLU-Pro on `Qwen3-4B`, `+2.30` ARC-C on `Qwen1.5-MoE`), yet caps at **`+1` to `+3` points** and can hurt small models compressed from larger teachers (sub-3B distilled models). |

Notice the clear boundary on Playbook D: zero-training damped sub-stepping is a modest inference-time polish (`+1` to `+3` percentage points), not a substitute for uptraining. (Also note that Mixture-of-Recursions trained strictly from scratch and left pretrained uptraining for future work.)

### Uptraining the retrofit: what works and what stalls on this CPU

To watch every step of a retrofit live, we ran a controlled pure-Python uptraining experiment (`retrofit_existing.py`) on this CPU. First, we pretrained a standard 4-block stacked Transformer (`1` prelude, `2` middle blocks, and `1` coda = `2,208` weights) for `400` steps. The task uses harder `12`-node chains with hop distances `1` to `8`, where random guessing scores `12.5%` across `160` unseen test chains.

The 4-block baseline mastered `1` to `4` hops at `100.0%`, then hit its 4-layer depth wall on `5` to `8` hops at `25.0%`. Overall accuracy landed at `62.5%` (exit-entering activation size `7.10`, loss `0.7014`). Stacking 6 brand-new blocks to reach 10 layers would add `3,168` new weights (`+143.5%`, totaling `5,376` weights). Instead, we wired its `2` middle blocks to loop `4` times (`10` logical layers, zero new core blocks) and ran `+100` uptraining steps (`+25%` extra compute) across four recipes head to head:

| Recipe (`+100` steps = `+25%` compute, `10` logical layers) | Extra weights vs. base `2,208` | Step-0 exit size | Unseen `1..4` hops | Unseen `5..8` hops | Overall accuracy | Final loss |
|---|---:|---:|---:|---:|---:|---:|
| Base `Stacked 4x1` (before retrofit, `4` logical layers) | `0` (`0.0%`) | `7.10` | `100.0%` | `25.0%` | `62.5%` | `0.7014` |
| 1. Naive Open Loop (`gate = 1.0`, no adapter) | `+24` (`+1.1%`) | `23.55` (`3.3x` shock) | `100.0%` | `25.0%` | `62.5%` (stalled) | `0.6941` |
| 2. Closed-Start Gate (`gate = 0.0`, no adapter) | `+24` (`+1.1%`) | `7.10` (exact `0%` drift) | `100.0%` | `75.0%` | `87.5%` | `0.5019` |
| 3. Closed Gate + Rank-2 Pass Adapter (`gate = 0.0`, zero-start) | `+120` (`+5.4%`) | `7.10` (exact `0%` drift) | `100.0%` | `100.0%` | **`100.0%`** (`160/160`) | `0.1805` |
| 4. Looped From Scratch (random init, same `2,328` weights) | `+120` (`+5.4%`) | `3.41` | `75.0%` | `25.0%` | `50.0%` | `1.1214` |

Three lessons jump straight off the table:

1. **Opening the loop naively stalls uptraining.** Setting the loop valve to `1.0` slammed the exit layer with a **`3.3x` step-zero size shock** (`7.10` to `23.55`). Even after 100 continued steps, `5` to `8` hop accuracy stayed frozen at `25.0%` (`62.5%` overall, loss `0.6941`).
2. **Starting the valve closed preserves base skills and breaks through the depth wall.** Setting the loop valve to `0.0` (`+24` weights, `+1.1%`) kept exact **`0.0%` step-zero forgetting** (`7.10` exit size, `100.0%` on `1..4` hops). During `+25%` continued training, the valves opened gently and lifted deep `5..8`-hop accuracy from `25.0%` to `75.0%` (`87.5%` overall).
3. **Tiny per-pass adapters break symmetry and reach `100.0%` while beating from-scratch looping 2-to-1.** Identical repeated passes hit a ceiling when pass 2 and pass 3 need slightly different adjustments. Adding tiny zero-initialized narrow pass adapters (width `2`, called rank-2) adds `+120` total extra weights (`+5.4%`), which is `26.4x` fewer extra weights than stacking 6 new blocks. All three valves started at zero with exact step-zero identity. Accuracy jumped to `87.5%` in `40` steps (`+10%`), then reached `100.0%` (`160` of `160` unseen chains, loss `0.1805`) by step `100` as the valves opened smoothly to `0.226`, `0.218`, and `0.201`. Starting the exact same `2,328`-weight architecture from scratch for `100` steps lagged far behind at `50.0%`.

### Seven-step practitioner retrofitting checklist

When converting an existing stacked checkpoint into a looped model, work through these seven steps in order:

1. Choose your objective up front: depth expansion at fixed physical weights (`GLM-5.4`, `Shapiro`) or parameter compression at fixed logical depth (`Relaxed Recursive Transformers`).
2. Keep the ends unshared: leave roughly the first `20%–33%` (prelude) and last `20%–33%` (coda) unshared, and loop the middle `35%–50%` core.
3. Protect step-zero identity: start cross-pass valves at `0.0` (or bypass Loop 1) for depth expansion, initialize folding adapters from the largest layer differences (SVD), or divide updates into smaller fractional sub-steps for zero-training inference.
4. Anchor deep loops against drift by re-injecting the prelude state on passes `2+` and checking that normalization stays bounded.
5. Decouple physical weights from logical KV cache slots inside serving code before running a single forward pass (and wire any cross-pass KV reuse cleanly inside training code), then scale KV-memory budgets by the logical slot ratio to avoid out-of-memory crashes.
6. Guard training memory and test-time horizons with boundary checkpointing or truncated backpropagation paired with randomized depths, plus tight update clipping (capping total update size at `1.0`).
7. Add tiny zero-start per-pass adapters if pure weight sharing stalls below your target accuracy, and lock each token to the same Mixture of Experts specialists if testing zero-training sub-steps.

**Check.** In our local retrofit run, both `Naive Open` (`+24` weights) and `Closed Gate` (`+24` weights) had the exact same parameter count and trained for the exact same `100` steps. Why did `Closed Gate` reach `87.5%` while `Naive Open` stalled at `62.5%`? Starting at `gate = 1.0` blasted the pretrained exit layer with a `3.3x` activation shock (`23.55` vs. `7.10`) on step zero, so continued training spent its budget fighting out-of-range states instead of learning deeper hops. Starting at `gate = 0.0` preserved the working baseline (`7.10`) and opened the extra passes smoothly.

### In code: closed-start gates, rank-2 pass adapters, and uptraining

In `retrofit_existing.py` (435 lines, pure Python 3.13.5 stdlib), analytical gradients across the pretrained backbone, cross-pass boundary gates, and rank-2 adapters match numerical finite differences to `2.69e-10`. On forward pass `p >= 1`, the model computes `H_start + g * delta + B(A(H_core))`, so `g = 0` and `B = 0` return exact `H_start`. During backpropagation, `gg_p[j] += dh * delta[t][j]` stays non-zero on step 1 whenever `delta` lowers loss, while `1.0 - g[j] = 1.0` passes `100%` of the unmodified residual gradient back into the pretrained blocks:

```python
# retrofit_existing.py (excerpt: closed-start forward & gate backward)
        for p in range(self.core_passes):
            H_start = H
            H_mid, c1 = block_fwd(self.blocks[1], H_start, adj, d, inv_s)
            H_core, c2 = block_fwd(self.blocks[2], H_mid, adj, d, inv_s)
            if p == 0:
                H = H_core
                pass_caches.append((p, H_start, c1, c2, None, None, None))
            else:
                g = self.pass_gates[p - 1]
                delta = [[H_core[t][j] - H_start[t][j] for j in range(d)] for t in range(T)]
                if self.rank > 0:
                    A, B = self.adapters[p - 1]
                    Z = [matvec(A, H_core[t]) for t in range(T)]
                    Ad = [matvec(B, Z[t]) for t in range(T)]
                    H = [[H_start[t][j] + g[j] * delta[t][j] + Ad[t][j] for j in range(d)] for t in range(T)]
                    pass_caches.append((p, H_start, c1, c2, delta, H_core, Z))
                else:
                    H = [[H_start[t][j] + g[j] * delta[t][j] for j in range(d)] for t in range(T)]
                    pass_caches.append((p, H_start, c1, c2, delta, None, None))
```

Here is the full captured output from running `retrofit_existing.py` on this CPU, showing the 4-way recipe benchmark and the smooth step-by-step gate opening from `[0.0, 0.0, 0.0]` to `[0.226, 0.218, 0.201]`:

```text
$ python3 -B retrofit_existing.py
Grad check max_err: 2.69e-10
Task: 12-node chain, hop distance 1..8 (chance 12.5%, test=160)
Base Stacked 4x1 (400 steps): 2,208 params (4,416 B) | Stacked 10x1 equiv = 5,376 params (+3,168)
  Base eval -> 1..4=100.0% | 5..8= 25.0% | all= 62.5% | loss=0.7014 | coda_in=7.10

=== RETROFIT TO 10 LOGICAL LAYERS (1 pre + 2 core x 4 + 1 coda, 0 new core blocks) ===
Recipe (+100 steps = +25%)          Extra St0 Nrm   1..4   5..8    All   Loss EndNrm
------------------------------------------------------------------------------------
Naive Open   (g=1.0, r=0)    + 24 ( 1.1%)   23.55 100.0%  25.0%  62.5% 0.6941  26.55
Closed Gate  (g=0.0, r=0)    + 24 ( 1.1%)    7.10 100.0%  75.0%  87.5% 0.5019  13.74
Closed+LoRA  (g=0.0, r=2)    +120 ( 5.4%)    7.10 100.0% 100.0% 100.0% 0.1805  15.38
Looped Scratch (100 steps)   +120 ( 5.4%)    3.41  75.0%  25.0%  50.0% 1.1214  39.94

=== GATE-OPENING TRAJECTORY: Closed+LoRA (g=0.0, r=2) ===
  step  0: 1..4=100.0% | 5..8= 25.0% | all= 62.5% | loss=0.7014 | coda_in= 7.10 | |g|=[0.0, 0.0, 0.0]
  step 20: 1..4=100.0% | 5..8= 25.0% | all= 62.5% | loss=0.7366 | coda_in=15.19 | |g|=[0.133, 0.167, 0.184]
  step 40: 1..4=100.0% | 5..8= 75.0% | all= 87.5% | loss=0.3634 | coda_in=14.80 | |g|=[0.221, 0.191, 0.181]
  step 60: 1..4=100.0% | 5..8= 75.0% | all= 87.5% | loss=0.2267 | coda_in=16.47 | |g|=[0.235, 0.215, 0.187]
  step 80: 1..4=100.0% | 5..8= 75.0% | all= 87.5% | loss=0.2083 | coda_in=15.89 | |g|=[0.229, 0.218, 0.201]
  step100: 1..4=100.0% | 5..8=100.0% | all=100.0% | loss=0.1805 | coda_in=15.38 | |g|=[0.226, 0.218, 0.201]
```

## Put it together

An AI model thinks twice as deep without storing twice as many weights by separating physical layers from logical layers. Real looped models bracket a shared core between a one-pass prelude and a one-pass coda. Inkling 2 Mini runs `24` physical layers as `48` logical visits in about `20 GB`. GLM-5.4 adapts `78` layers into `106` visits using roughly `10%` extra compute, and IQuest-Coder-V1-40B-Loop runs `80` layers twice for `160` visits. Reusing weights shrinks model files (`7.1x` fewer weights at `100.0%` accuracy in our pure-Python run) and adds extra rounds of reasoning over facts the weights already hold. It does not cut arithmetic per token, and it does not save off-chip memory bandwidth on GPUs whose on-chip SRAM cannot hold the core.

Looping breaks in predictable places unless engineered across the whole stack. Per-loop conversation memory still scales with logical depth (`1,610.6 MB` of KV against `800.1 MB` of weights at 32K in our budget). Production models tame that bill with heavy sliding-window caps (Inkling 2 Mini at `32.16 GiB` instead of `192.00 GiB` at 1M) or by reusing Pass 1's selective global cache plus a `128`-token local window (GLM-5.4). Without normalization, repeated additions explode activation sizes (`34,396.59` and `0.0%` accuracy at loop 12). Without gates, input anchors, and variable-depth training, states drift past trained depth (`83.3%` down to `52.5%` at 24 passes).

Building, serving, and retrofitting a loop each require one matching fix. Serving engines (`llama.cpp`, `vLLM`, `SGLang`) decouple `1x` physical weights on disk from logical cache slots so Pass 2 does not overwrite Pass 1 (`15.00` exact vs. `89.98` corrupted). Production releases fix pass counts to preserve pre-recorded GPU blueprints and lockstep batches. Training caps `R`-times activation memory (`2.44` to `12.70 GB`) through boundary checkpointing (`1.12 GB`) or truncated backpropagation paired with randomized depths. In our local run, random-depth truncation stopped entry-layer starvation, reached `100.0%` at `3x` less memory, and held `83.3%` out to `16` passes. Retrofitting an existing pretrained checkpoint beats looping from scratch when cross-pass valves start closed (`0.0%` step-zero forgetting) and tiny per-pass adapters break pass symmetry. In our local `+25%` uptraining test, that recipe hit `100.0%` with `+5.4%` extra weights, compared with `62.5%` naive open-start and `50.0%` from scratch.

Four open questions remain as of December 2026. First, independent evaluation of GLM-5.4 awaits its open weights, exact gate equations, and standardized 750B benchmark scorecard. Second, neither Thinking Machines Lab nor Z.ai has disclosed whether Inkling 2 Mini or GLM-5.4 trained with full or truncated backpropagation or what update-clipping limits they used. Third, Continuous Depth-wise Batching's `2.66x–2.76x` throughput gain remains modeled in simulation rather than measured in live production GPU serving. Fourth, future SRAM-rich inference silicon could keep looped cores resident on chip so weight reuse cuts memory traffic as well as file size.

## Further reading

- Thinking Machines Lab, *Inkling 2 Mini* announcement and open-weight model card (`thinkingmachines.ai/news/inkling-2-mini/`, `huggingface.co/thinkingmachines/Inkling-2-Mini`, Nov 20, 2026) and companion variable-loop research checkpoint (`huggingface.co/thinkingmachines/TML-d24-varloop-research`).
- vLLM Engineering Blog & Engine PRs: *Inkling 2 Mini on vLLM: Day-0 Support for a Looped Model* (`vllm.ai/blog/inkling-2-mini-on-vllm-day-0-support-for-a-looped-model`, `github.com/vllm-project/vllm/pull/69028`), `SGLang` PR `#51926` (`github.com/sgl-project/sglang/pull/51926`), and `llama.cpp` PR `#32694` / `#32704` (`github.com/ggml-org/llama.cpp/pull/32694`, Nov 2026).
- Z.ai (Zhipu AI), *GLM-5.4: Toward Generalized Coding with Our First Loop Transformer* (`z.ai/blog/glm-5.4`, Nov 23, 2026) and GLM-5 technical report (`arxiv.org/abs/2602.15763`, Feb 2026).
- IQuestLab, *IQuest-Coder-V1-40B-Loop-Instruct* (`huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct`, Jan 1, 2026).
- Bae et al., *Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA* (`arxiv.org/abs/2410.20672`, ICLR 2025) and *Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation* (`arxiv.org/abs/2507.10524`, July 2025).
- Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* (Huginn-3.5B, `arxiv.org/abs/2502.05171`, Feb 2025).
- Zhu et al. (ByteDance Seed), *Scaling Latent Reasoning via Looped Language Models* (Ouro / LoopLM, `arxiv.org/abs/2510.25741`, Oct 2025).
- Retrofitting & 2026 KV-Compression Papers: Chen et al., *Training-Free Looped Transformers* (`arxiv.org/abs/2605.23872`, May 2026); Shapiro, *Recurrent-Depth Retrofitting on Qwen2.5-0.5B* (`arxiv.org/abs/2608.11233`, Aug 2026); *MELT* (`arxiv.org/abs/2605.07721`, May 2026); *ResidualQuant* (`arxiv.org/abs/2610.10381`, Oct 2026); *LoopVQ* (`arxiv.org/abs/2611.05304`, Nov 2026).

## Revision history

| Revision | Date | Change | Reason |
|---|---|---|---|
| 1.0.0 | 2026-12-02 | Authored standalone Voice 0.5.0 Read lane for `T-looped-models` covering physical vs. logical depth, Prelude-Core-Coda on Inkling 2 Mini and GLM-5.4, KV cache and SRAM bandwidth tradeoffs, three real failure modes, and a dedicated `In code` section. | Phase 2 topic authoring (#9). |
| 1.1.0 | 2026-12-02 | Moved code blocks into `### In code:` subsections at the end of Sections 1, 3, and 4 (`M4`); removed main-path `4.28e-10` / `` (`documented`) `` / `vector`/`h`/`distribution` jargon and added plain glosses for MoE, `3.1B–3.4B -> 5.4B` arithmetic, `[1, 0, 0, 0]` slots, sparse attention, DSpark, and benchmarks (`H2`); clarified Failure 2's local `83.3%` accuracy vs. deep GLM-5 (`M1`); split stacked sentences and tightened prose (`M3`); added `SUM = sum` to excerpt (`L1`). | Cold review `iteration-01.md` (#12). |
| 2.0.0 | 2026-12-02 | Expanded Read lane to cover end-to-end serving/engine implementation (`engine_kv_remap.py`, `llama.cpp` `layer_phys(il)`, `vLLM`/`SGLang` decoupling, fixed-pass CUDA graphs vs. early exit, IQuest-Coder-V1-40B-Loop, 2026 KV compression), training within memory limits (`bptt_tradeoff.py`, Full vs. Truncated BPTT + randomized depth curing prelude starvation and the horizon cliff), and retrofitting existing pretrained models (all 4 published playbooks, controlled `retrofit_existing.py` uptraining run, and 7-step checklist). Added the 4 new shared definitions (`logical cache slot`, `CUDA graph`, `truncated backpropagation`, `uptraining`) and polished Section 2 opener (`L6`). | Owner scope expansion (#29). |
| 2.1.0 | 2026-12-02 | Resolved all `iteration-03.md` findings (`H2`, `M1`, `M3`): synced IQuest-Coder's `64`-token Pass-2 local window in plain words (`215`); added key-overwrite (`1 -> 9`) explanation behind `89.98` (`492`); trimmed Section 5 triads (`504`) and unpacked early-exit & KV-compression paragraphs (`513–515`); labeled `g(Win)` as `"Entry learning signal"` with 1-block prelude note and clarified `bptt_tradeoff.py`'s fresh `Fixed k=4` control (`631–655`); removed inline `arXiv:` IDs and glossed Huginn/Ouro/`TML-d24-varloop-research` in plain sentences (`663–665`); expanded `LoRA` and `SVD`, removed calculus term `ODE`, named Shapiro's multi-step reasoning tasks, and glossed distillation/bridge/routing (`746–755`, `783`, `787`); fixed Checklist Step 5 serving vs. training KV (`785`); unpacked stacked sentences in `775` and `"Put it together"` (`846–852`). | Cold review `iteration-03.md` (#32). |
