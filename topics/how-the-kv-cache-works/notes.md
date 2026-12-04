# How the KV Cache Works

- **Canonical URL:** https://hackersintheloop.org/learn/topics/how-the-kv-cache-works/
- **Collections:** how-ai-works, model-internals
- **YouTube Playlist:** https://www.youtube.com/playlist?list=PLbgTCU16_eWg
- **Full Reading Guide:** [reading.md](reading.md)
- **Printable PDF:** [how-the-kv-cache-works.pdf](how-the-kv-cache-works.pdf)
- **Runnable Code:** [README.md](README.md)
- **Full Lesson Video:** https://www.youtube.com/watch?v=O4H1uAj3kAM
- **In Code Video:** https://www.youtube.com/watch?v=EttVD2AXgPc
- **Discord Community:** https://discord.gg/3Qs2uejUf9

## Core Question

Why doesn't an AI re-read your entire chat for every word it types, and what happens when its saved memory gets mixed up?

## Direct Answer

Because each token only looks backward, earlier work never changes as a reply grows. Saving that work in a cache cuts a 64-token reply from 3,360 tokens processed down to 84 without changing a single word, yet attention memory grows with every token and mixing two chats' caches makes Spain answer Paris.

## Key Takeaways

- In a causal language model, each token only looks at itself and earlier tokens, never forward, so appending a new word leaves all earlier work valid.
- Saving earlier work in a cache lets the model process 1 new token per step instead of re-reading the whole prompt: over 64 steps on LFM2.5-230M, the cache cuts tokens processed from 3,360 down to 84 (40x fewer tokens) for the exact same 64-token reply.
- What a block saves depends on how far back it looks: attention blocks keep keys and values for every token seen so far (growing 21 to 28 over an 8-token reply, and surpassing 61 million numbers at 10,000 tokens), while conv blocks keep a fixed 3-position window (24,576 numbers regardless of length).
- Once cached, the model never re-reads earlier words; the cache stands in for the entire earlier conversation. Passing Spain's last token with France's cache returns 'Paris' at 95.22 percent with France's exact probabilities.
- Every number in a running AI model falls into one of three lifetimes: frozen weights (shared across all chats), temporary activations (one call, then dropped), and cache (one conversation, always started empty).

## Chapters

- `00:00` **Spain to Paris, and the forty-times shortcut**: Mixing up saved conversation memory made a real model answer Paris (95%) when asked about Spain, exposing the KV cache shortcut that cuts a 64-token reply from 3,360 tokens processed down to 84.
- `01:14` **Why earlier work never changes**: Because each token in a causal language model only looks backward at itself and earlier tokens, appending a new word never changes earlier work, letting a cached reply send 84 tokens instead of 3,360 for the exact same 64-token reply.
- `03:10` **Why attention memory grows (and conv stays at three)**: What a block must save depends on how far back it looks: attention blocks look back at every earlier token and grow their keys and values every step (21 to 28, surpassing 61 million numbers at 10,000 tokens), while conv blocks only look back two tokens and keep a fixed window of 3.
- `05:25` **Why every chat needs its own cache**: Because the cache stands in for every earlier word in the conversation, handing Spain's last token to France's cache answers Paris (95%) with France's exact probabilities, uniting the three lifetimes inside a running model: weights (shared), activations (one call), and cache (one conversation).

## Lesson Notes

### Intro: Spain to Paris, and the forty-times shortcut

Mixing up saved conversation memory made a real model answer Paris (95%) when asked about Spain, exposing the KV cache shortcut that cuts a 64-token reply from 3,360 tokens processed down to 84.

> We asked a real AI model about Spain and it answered Paris at 95 percent, because of the shortcut that trims a 64-token reply from 3,360 tokens processed down to 84.

### Lesson 1: Why earlier work never changes

Because each token in a causal language model only looks backward at itself and earlier tokens, appending a new word never changes earlier work, letting a cached reply send 84 tokens instead of 3,360 for the exact same 64-token reply.

> Re-reading everything pushed 3,360 tokens through a real model; saving the cache pushed 84 tokens and wrote the exact same 64 tokens.

### Lesson 2: Why attention memory grows (and conv stays at three)

What a block must save depends on how far back it looks: attention blocks look back at every earlier token and grow their keys and values every step (21 to 28, surpassing 61 million numbers at 10,000 tokens), while conv blocks only look back two tokens and keep a fixed window of 3.

> Over one 8-token reply, attention memory grew from 21 tokens to 28 while conv memory stayed locked at 3; at 10,000 tokens, attention alone tops 61 million numbers.

### Lesson 3: Why every chat needs its own cache

Because the cache stands in for every earlier word in the conversation, handing Spain's last token to France's cache answers Paris (95%) with France's exact probabilities, uniting the three lifetimes inside a running model: weights (shared), activations (one call), and cache (one conversation).

> Hand Spain's final word "is" to a cache built from France's first five tokens, and the model answers Paris at 95 percent with France's exact probabilities.

### Lesson 4: In code: Passing past_key_values and reproducing the stale-cache bug [In code]

In Python and PyTorch, passing `past_key_values` with one new token per step drops 64-step token volume from 3,360 to 84, exposes growing attention key shapes against fixed conv states, and reproduces the Spain-to-Paris stale-cache bug in five lines.

> Pass `past_key_values` back with a single token to drop 3,360 processed tokens to 84, or hand France's cache to Spain's last token to reproduce Paris in five lines.

## Key Terms

- **parameters**: The model's learned numbers, also called weights. Training sets them. Running the model only reads them.
- **token**: A small piece of text, often a word or part of one, that the model reads and writes one at a time.
- **loop**: Call the model, pick one token, add it to the end of the input, and call again, until a stop token appears.
- **state**: Data a running model carries from one call to the next, such as its saved conversation memory.
- **cache**: Saved earlier work a model keeps between steps of one reply, so earlier tokens are not recomputed. It belongs to one conversation.
- **kv cache**: The key-value cache kept by attention blocks for every token seen so far, growing by one token at every step.
- **attention**: A mixer that lets each token pull information from every earlier token, weighted by content.
- **conv**: A mixer that blends each token with the two tokens just before it (short for convolution).
- **keys and values**: The two summaries an attention block saves for every token so far, so each new token can look back at them.
- **conv state**: The fixed three-position window a conv block keeps between calls, holding the numbers it blends next.
- **activation**: Temporary scratchpad numbers the model computes during one call, such as a block's output. Made fresh each call, then dropped.
