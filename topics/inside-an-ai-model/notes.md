# Inside an AI Model

- **Canonical URL:** https://hackersintheloop.org/learn/topics/inside-an-ai-model/
- **Collections:** how-ai-works, model-internals
- **YouTube Playlist:** https://www.youtube.com/playlist?list=PLbgTCU16_eWg
- **Full Reading Guide:** [reading.md](reading.md)
- **Printable PDF:** [inside-an-ai-model.pdf](inside-an-ai-model.pdf)
- **Runnable Code:** [README.md](README.md)
- **Full Lesson Video:** https://www.youtube.com/watch?v=fZnxfQnZ7Fg
- **In Code Video:** https://www.youtube.com/watch?v=WSoI1D377yQ
- **Discord Community:** https://discord.gg/3Qs2uejUf9

## Core Question

What is an AI model actually made of, where do its 230 million numbers live, and does chatting with it change them?

## Direct Answer

An AI model is a 14-block pipeline powered by 229.7 million frozen stored numbers. Nearly half sit in per-token feed-forward stages, nearly a third sit in one shared table used at both ends, attention takes only 8 percent, and chatting never changes a single weight: every call makes temporary activations that grow with your prompt and vanish when it finishes.

## Key Takeaways

- Inside LFM2.5-230M, six token lists of 1,024 numbers stay the exact same size through 14 stacked blocks and a final rescaling; only the output layer changes each list to 65,536 next-token scores.
- Every block repeats two jobs with residual add-backs: a mixer shares context across earlier tokens (8 local conv blocks blending 2 prior tokens and 6 attention blocks reaching every earlier token), then a feed-forward part widens each token alone from 1,024 to 2,560 and back.
- Of the 229,693,184 learned numbers, 47.9 percent sit in feed-forward parts, 29.2 percent in one shared entry/output table (weight tying), 14.6 percent in conv mixers, and only 8.2 percent in attention mixers.
- Summing saved labels overcounts the shared 67.1M-number table twice, inflating the total to 296,802,048 instead of the real 229,693,184 stored parameters.
- Chatting changes zero weights (132 of 132 stored pieces stayed bit-identical across three full replies); instead, each call builds fresh temporary activations (1.5M numbers for 6 tokens, 85M for 352 tokens) and drops them once the call ends.

## Chapters

- `00:00` **Two myths about what's inside**: On a real AI model, attention holds only 8 percent of its 229.7 million numbers and chatting changes zero of them; four stops show what is actually inside.
- `01:16` **Following one prompt through 14 blocks**: Six token lists of 1,024 numbers stay the exact same size through 14 stacked blocks and a final rescaling, changing width only at the output layer's 65,536 scores.
- `02:47` **Share between tokens, then think alone**: Every block runs a mixer where tokens share context (8 local conv blocks or 6 full-reach attention blocks), then a per-token feed-forward pass, adding each update back onto the incoming list.
- `04:59` **Attention is only 8% (and one table does double duty)**: Nearly half of all 229.7 million learned numbers live in feed-forward stages, nearly a third in one table shared at both ends, and summing by label double-counts that table to 296.8 million.
- `07:03` **Stored weights vs. temporary activations**: The 229.7 million stored weights stay frozen across chats (132 of 132 pieces unchanged), while every call creates temporary activations that grow with prompt length and vanish afterward.

## Lesson Notes

### Intro: Two myths about what's inside (1:16)

On a real AI model, attention holds only 8 percent of its 229.7 million numbers and chatting changes zero of them; four stops show what is actually inside.

> Attention holds only 8 percent of this model's 229.7 million learned numbers, and chatting with it changed zero of them.

### Lesson 1: Following one prompt through 14 blocks (1:30)

Six token lists of 1,024 numbers stay the exact same size through 14 stacked blocks and a final rescaling, changing width only at the output layer's 65,536 scores.

> Six lists of 1,024 numbers travel through 14 blocks without changing size once, then expand into 65,536 scores at the final step.

### Lesson 2: Share between tokens, then think alone (2:10)

Every block runs a mixer where tokens share context (8 local conv blocks or 6 full-reach attention blocks), then a per-token feed-forward pass, adding each update back onto the incoming list.

> Every block follows one rhythm: tokens share context through a conv or attention mixer, then each token widens to 2,560 numbers and thinks alone.

### Lesson 3: Attention is only 8% (and one table does double duty) (2:03)

Nearly half of all 229.7 million learned numbers live in feed-forward stages, nearly a third in one table shared at both ends, and summing by label double-counts that table to 296.8 million.

> Attention takes only 8.2 percent of this model's weights, feed-forward takes 47.9 percent, and one 67-million-number table does double duty at both ends.

### Lesson 4: Stored weights vs. temporary activations (2:07)

The 229.7 million stored weights stay frozen across chats (132 of 132 pieces unchanged), while every call creates temporary activations that grow with prompt length and vanish afterward.

> Across three full replies, 132 of 132 stored weight pieces came out unchanged; a 352-token prompt instead creates 85 million temporary scratchpad numbers and drops them.

### Lesson 5: In code: Reading tensors, weight paths, and three silent PyTorch bugs [In code] (3:37)

Naming every tensor axis, reading dotted weight paths and `(out, in)` grid shapes, and avoiding three zero-error PyTorch traps: wrong-axis slicing, `state_dict()` aliasing, and hook-sum memory myths.

> Three silent PyTorch bugs raise zero errors on LFM2.5-230M: `logits[-1]` prints `' France'` for Spain, `state_dict()` overcounts by 67.1 million weights, and hook sums overstate live RAM.

## Key Terms

- **pipeline**: A chain of stages where each stage hands its output directly to the next stage.
- **embedding**: The list of 1,024 numbers looked up for a token ID from a shared learned table.
- **block**: One repeated stage that reworks every token's list of numbers. This model stacks 14 of them.
- **mixer**: The first part of a block, where tokens share context with earlier tokens.
- **conv**: A local mixer that blends each token with the two tokens right before it (short for convolution).
- **attention**: A mixer that lets each token draw from every earlier token, weighted by what those tokens are.
- **feed-forward**: The second part of a block, which reworks each token's list on its own by widening it and narrowing it back.
- **residual connection**: Adding a stage's new output back onto the incoming list, number by number, so earlier details survive.
- **final norm**: A last rescaling of each token's list after the last block so all lists sit at a steady overall size before scoring.
- **output layer**: The last stage, which turns each token's finished list into one raw score for every token in the vocabulary.
- **parameters**: The model's learned numbers, also called weights. Training sets them. Running the model only reads them.
- **weights**: Another name for parameters: the model's learned numbers.
- **weight tying**: Reusing the same learned table in two places, here as both the entry embedding table and the final output layer.
- **activation**: A temporary list of numbers computed during one call, such as a block's output. Made fresh each call, then dropped.
- **tensor**: What libraries such as PyTorch call a nested array of numbers, like a list of lists of lists.
- **shape**: The sizes of a tensor listed from the outermost level in, where each size counts one thing.
- **axis**: One nesting level of a tensor. The first index picks along the first axis, the next along the second.
- **batch**: Several independent prompts stacked into one tensor so a single call processes all of them.
- **position**: Where a token sits in a prompt, counting from 0 for the first token.
- **layer**: A word with two meanings: in this model's code a layer is a full block, while engineers also use it for one learned grid inside a block.
- **state_dict**: The dictionary from weight name to tensor that saving code writes out. A shared table appears once under each name.
