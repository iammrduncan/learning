# Looped Models

- **Canonical URL:** https://hackersintheloop.org/learn/topics/looped-models/
- **Collections:** architectures, model-internals, inference-and-systems
- **YouTube Playlist:** https://www.youtube.com/playlist?list=PLaJM4ftb9CXs
- **Full Reading Guide:** [reading.md](reading.md)
- **Printable PDF:** [looped-models.pdf](looped-models.pdf)
- **Runnable Code:** [README.md](README.md)
- **Full Lesson Video:** https://www.youtube.com/watch?v=zmgOHKlOelI
- **In Code Video:** https://www.youtube.com/watch?v=IioUTjl29Sw
- **Discord Community:** https://discord.gg/3Qs2uejUf9

## Core Question

How can an AI model think twice as deep without storing twice as many weights, what breaks when you loop the same layers over and over, and how do teams actually build, serve, and retrofit existing models into loops?

## Direct Answer

A looped model brackets a shared middle core with a one-pass prelude and coda, reusing the same stored weights across multiple passes to deepen multi-step reasoning without growing the model file. Making loops work in practice requires decoupling physical weights from logical cache slots inside serving engines, capping training activation memory with checkpointing or truncated backpropagation paired with randomized depths, and retrofitting existing pretrained checkpoints through closed-start valves and tiny per-pass adapters.

## Key Takeaways

- Looping multiplies logical layers without multiplying stored physical layers: in our local pure-Python Transformer run on unseen 10-node chains, one fixed 608-parameter block climbed from 33.3% accuracy at 1 pass to 100.0% at 8 loops, matching an 8-block stacked model (4,304 parameters, 7.1x larger) at identical 4,528 multiply-adds per token and virtually identical local CPU time (2,051 vs. 2,046 us/ex).
- Looping buys more sequential reasoning steps over facts already stored (knowledge manipulation), not extra memorized fact storage (knowledge capacity), and it does not cut off-chip memory traffic unless the looped core stays resident in on-chip SRAM or reads are amortized by batching or speculative drafting.
- Production looped models use a Prelude-Core-Coda layout (or whole-stack 2x loops) with fixed pass counts: Thinking Machines Lab's open-weight Inkling 2 Mini runs 24 physical layers (~20 GB) as 48 logical visits (6 + 12x3 + 6), Z.ai's closed-preview GLM-5.4 adapts a 78-layer (~750B) base into 106 logical passes (26 + 28x2 + 24) using about 10% extra training compute, and IQuest-Coder-V1-40B-Loop runs 80 layers twice for 160 visits.
- Shrinking stored weights does not shrink a per-loop KV cache: in our 24-effective-layer budget at 32K context, a 6-block core holds 800.1 MB of weights alongside 1,610.6 MB of per-loop KV cache. Inkling 2 Mini caps per-pass KV with 5:1 sliding-window attention (32.16 GiB at 1M vs. 192.00 GiB with full attention on all 48 visits), whereas GLM-5.4 reuses Pass 1's sparse global KV and indices plus a 128-token local window (0.0128% of 1M).
- Naive looping destabilizes activations: disabling normalization exploded mean activation norm from 1.34 to 34,396.59 and hit 0.0% accuracy at loop 12; naively retrofitting a 4-block stack jumped exit-entering norm 2.8x (8.06 to 22.47, holding 83.3% locally while deep 78-layer GLM-5 broke), pinned to 8.78 by a 0.05 valve started nearly closed; and over-looping a 4-pass model to 24 passes drifted scale 6.2x and dropped accuracy from 83.3% to 52.5%.
- Serving and training require explicit loop support: unmodified engines indexing KV by physical layer overwrite Pass 1 on Pass 2 (corrupting attention readout from 15.00 to 89.98 in our local trace), fixed by decoupling physical weights from logical cache slots in llama.cpp, vLLM, and SGLang; during training, Full BPTT multiplies activation VRAM 5.2x (2.44 to 12.70 GB across 1 to 8 passes), while fixed-depth truncated backpropagation starves the prelude (0.000 gradient, 54.2% accuracy) until paired with randomized depths (100.0% at 3x less memory and 83.3% out to 16 loops).
- Retrofitting an existing pretrained checkpoint beats looping from scratch when valves start closed: on 12-node 1..8-hop chains, a pretrained 4-block stack (62.5% overall) looped to 10 logical layers stalled at 62.5% under a naive open gate (3.3x step-0 norm shock, 7.10 to 23.55), climbed to 87.5% with a closed-start gate (+1.1% params, exact step-0 identity), and reached 100.0% (160/160 unseen chains) in +25% uptraining steps with tiny rank-2 pass adapters (+5.4% params, 26.4x fewer than stacking 6 new blocks), beating looped-from-scratch (50.0%) at equal compute.

## Chapters

- `00:00` **Why everyone is talking about looped models**: New AI models like Inkling 2 Mini and GLM-5.4 add thinking depth without growing their file size by sending each message through the same middle layers more than once.
- `01:28` **How the same rules solve harder steps**: Reusing one small set of rules solves multi-step problems one pass cannot reach, tested on a clue hunt and verified on a real trained Python model on our CPU, while saving file size rather than compute time.
- `04:10` **Inside Inkling 2 Mini and GLM-5.4**: Real looped models keep unlooped layers at the front and back so only the thinking middle repeats, shown step by step on open-weight Inkling 2 Mini and closed-preview GLM-5.4.
- `06:31` **What happens to conversation memory in a loop?**: Reusing layers shrinks the weight file, but long-chat memory still grows with every loop pass unless a model trims old history or reuses Pass 1's notes.
- `09:12` **Why a smaller core does not bring free speed**: When a looped middle core overflows a GPU's tiny on-chip memory, the chip reloads those weights from main memory on every pass, so speed takes guessing ahead or custom chips.
- `11:25` **What breaks when you loop too naively (or too far)**: Uncontrolled loops blow up working numbers to 0% accuracy, un-gated retrofits shock the exit layers, and running more passes than trained drags accuracy down from 83% to 53%.
- `14:30` **Wiring and serving a looped model in real engines**: Standard serving engines overwrite Pass 1's chat memory during Pass 2 until engines separate one stored layer from multiple memory shelves, and shipping models fix pass counts to keep GPUs fast.
- `17:22` **Training a looped model without running out of memory**: Sharing weights does not shrink training memory; cutting backward updates short saves memory but starves the front layers unless you randomize the loop count each step.
- `19:48` **Retrofitting an existing model: architecture and four playbooks**: Instead of training from scratch, teams wire loops into a finished model with closed-start valves across four published playbooks, either adding thinking depth or shrinking file size.
- `22:32` **Uptraining the retrofit: what works and what stalls**: In our controlled CPU uptraining test, an open loop stalls at 62.5%, a closed valve hits 87.5%, and adding tiny rank-2 adapters reaches 100%, doubling from-scratch looping.

## Lesson Notes

### Intro: Why everyone is talking about looped models

New AI models like Inkling 2 Mini and GLM-5.4 add thinking depth without growing their file size by sending each message through the same middle layers more than once.

> Inkling 2 Mini packs 48 thinking steps into 24 stored layers (~20 GB on a 32 GB laptop), and GLM-5.4 stretches 78 layers to 106, by sending messages through the same middle layers more than once.

### Lesson 1: How the same rules solve harder steps

Reusing one small set of rules solves multi-step problems one pass cannot reach, tested on a clue hunt and verified on a real trained Python model on our CPU, while saving file size rather than compute time.

> Our tiny 608-weight Python model climbed from 33% to 100% accuracy across 8 loop passes, tying an 8-layer stack 7 times larger at the same speed on our CPU.

### Lesson 2: Inside Inkling 2 Mini and GLM-5.4

Real looped models keep unlooped layers at the front and back so only the thinking middle repeats, shown step by step on open-weight Inkling 2 Mini and closed-preview GLM-5.4.

> Inkling 2 Mini loops 12 middle layers 3 times for 48 steps in ~20 GB, while GLM-5.4 updated a 78-layer model into 106 steps using about 10% extra training.

### Lesson 3: What happens to conversation memory in a loop?

Reusing layers shrinks the weight file, but long-chat memory still grows with every loop pass unless a model trims old history or reuses Pass 1's notes.

> Cutting weights 3x left per-loop KV cache at 1,611 MB (double the weights); Inkling's 5:1 sliding windows save 6x at 1M tokens, while GLM-5.4 adds just 128 local tokens.

### Lesson 4: Why a smaller core does not bring free speed

When a looped middle core overflows a GPU's tiny on-chip memory, the chip reloads those weights from main memory on every pass, so speed takes guessing ahead or custom chips.

> A 531.7 MB core overflows a GPU's on-chip SRAM, forcing 2,395 MB/tok of off-chip traffic (identical to a stacked model) unless kept on chip or batched.

### Lesson 5: What breaks when you loop too naively (or too far)

Uncontrolled loops blow up working numbers to 0% accuracy, un-gated retrofits shock the exit layers, and running more passes than trained drags accuracy down from 83% to 53%.

> Turning off normalization drove activation size from 1.3 to 34,397 and hit 0% accuracy at loop 12; even with normalization on, pushing a 4-loop model to 24 loops dropped accuracy from 83% to 53%.

### Lesson 6: Wiring and serving a looped model in real engines

Standard serving engines overwrite Pass 1's chat memory during Pass 2 until engines separate one stored layer from multiple memory shelves, and shipping models fix pass counts to keep GPUs fast.

> Unmodified serving engines overwrite Pass-1 KV with Pass-2 notes (corrupting a `15.00` readout to `89.98`) until they decouple 24 physical weights from 48 logical cache slots.

### Lesson 7: Training a looped model without running out of memory

Sharing weights does not shrink training memory; cutting backward updates short saves memory but starves the front layers unless you randomize the loop count each step.

> Full training across 8 loop passes grows activation memory `5.2x` (`2.44` to `12.70 GB`); naive fixed-depth truncation starves the prelude (`54.2%`), while randomized depths hit `100.0%` at `3x` less memory.

### Lesson 8: Retrofitting an existing model: architecture and four playbooks

Instead of training from scratch, teams wire loops into a finished model with closed-start valves across four published playbooks, either adding thinking depth or shrinking file size.

> Four published playbooks show how to retrofit a finished checkpoint into a looped model, from `+10%` uptraining on GLM-5.4 to `2%` token compression on Gemma 2B and `6M`-weight frozen-base LoRA.

### Lesson 9: Uptraining the retrofit: what works and what stalls

In our controlled CPU uptraining test, an open loop stalls at 62.5%, a closed valve hits 87.5%, and adding tiny rank-2 adapters reaches 100%, doubling from-scratch looping.

> On 160 unseen 1-to-8-hop chains, a naive open retrofit stalled at `62.5%`, a closed-start valve reached `87.5%`, and adding tiny rank-2 pass adapters (`+5.4%` weights) hit `100.0%` in `+25%` steps, doubling from-scratch (`50.0%`).

### Lesson 10: In code: Looping a layer, budgeting KV bytes, and tripping failures [In code]

Part one in code: walk through the pure-Python clue loop (`hop_loop.py`), verified 608-vs-4,304 Transformer (`stacked_vs_looped.py`), live 2-byte KV budgets (`kv_compare.py`, `kv_cache_tradeoff.py`), and all three failure runs (`loop_failure.py`).

> Five pure-Python scripts with zero dependencies show weight reuse (608 vs. 4,304 params), live 2-byte KV buffers, and all three activation failures to 4.28e-10 gradient accuracy.

### Lesson 11: In code: Remapping KV slots, truncating training, and retrofitting a model [In code]

Part two in code: walk through physical-to-logical KV remapping and CUDA graphs (`engine_kv_remap.py`), truncated BPTT with random depths (`bptt_tradeoff.py`), and closed-start checkpoint retrofitting (`retrofit_existing.py`).

> Three pure-Python scripts verify KV slot decoupling (`89.98` vs. `15.00`), truncated BPTT gradients (`2.39e-10`, prelude `0.000` -> `100.0%` random depth), and closed-start checkpoint retrofitting (`2.69e-10`, `100.0%` in `+25%` steps).

## Key Terms

- **looped model**: An AI model that sends each token through the same middle layers more than once, thinking deeper without growing its file.
- **physical layers**: The unique weight blocks actually stored in the model file and loaded into memory.
- **logical layers**: The total number of layer steps a token travels through once every loop pass is counted.
- **prelude**: The entry layers at the front of a looped model that run once to prepare each token for the loop.
- **core**: The shared middle layers that run repeatedly in a loop, reusing the exact same stored weights on every pass.
- **coda**: The exit layers at the end of a looped model that run once to turn the finished state into next-word scores.
- **cross-pass gate**: A learned valve that controls how much each extra loop pass adds, keeping numbers from drifting or blowing up.
- **input injection**: Feeding a copy of the original starting input back into the loop on each pass so repeated passes stay anchored to the prompt.
- **latent reasoning**: Multi-step thinking done silently inside hidden number lists across loop passes before writing a single visible word.
- **kv cache**: The saved keys and values from earlier words in a conversation so the model does not recompute past words on every step.
- **sliding-window attention**: Attention that only keeps saved keys and values for a fixed slice of the most recent tokens instead of the whole conversation.
- **memory bandwidth**: How fast a chip can move stored weights and cached numbers from main memory into the compute units on each step.
- **activation norm**: One number showing the size of a token's working activations. If it grows too large, later layers break.
- **logical cache slot**: A separate shelf in conversation memory for one pass through a shared layer, so pass two cannot overwrite pass one.
- **uptraining**: Wiring an already-trained model to loop with closed valves and running a short extra training phase.
- **truncated backpropagation**: Saving training memory by sending learning updates back through only the last few loop passes.
- **cuda graph**: A pre-recorded blueprint of GPU steps that runs a fixed forward pass at full speed without waiting on the CPU.
